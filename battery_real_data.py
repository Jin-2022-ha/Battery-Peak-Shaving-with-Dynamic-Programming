"""
Battery control for a real office building: rule-based vs stochastic DP with a Bayesian TOWT model,
re-planned every hour with a forecast updated on the latest measurement.
Data: Building Data Genome Project, 'Office_Shawnette' (UK), hourly meter data Dec 2014 - Nov 2015.
Prices: real hourly Belgian EPEX day-ahead prices 2015 (epftoolbox benchmark, github.com/jeslago/epftoolbox).
Usage: python3 battery_real_data.py <path to the-building-data-genome-project> <epftoolbox BE csv>

Energy basics used throughout:
  - kW is POWER (a rate), kWh is ENERGY (an amount). 1 kW for 1 hour = 1 kWh.
  - With hourly steps, "X kWh in this hour" equals "X kW on average during this hour", so the code
    uses the same numbers for both. Real meters often bill peaks on 15-minute averages instead.
  - "Import" = electricity taken from the grid through the building's connection.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

DATA, PRICES = sys.argv[1], sys.argv[2]

# ---------------- 1. Tariff and battery (illustrative numbers) ----------------
# A business electricity bill has several parts. We model four of them:
#   (a) an energy charge per kWh, (b) a peak (capacity) charge per kW,
#   (c) a penalty for exceeding the contracted connection capacity, (d) battery wear.

ADDER = 0.09
# EUR/kWh added on top of the wholesale day-ahead price. A business does not pay the raw market
# price: its supplier adds a margin, and there are energy taxes and per-kWh grid fees.
# (VAT is left out: businesses can usually reclaim it.)

PEAK_PRICE = 7.0
# EUR per kW of the month's highest import ("capacity tariff" / "kW max").
# Grid operators size cables and transformers for the highest load, not the average,
# so many tariffs for business customers (e.g. in the Netherlands and Flanders) charge
# for the monthly peak. One bad hour sets the price for the whole month.
# Calibrated so peak charges are about 12% of the no-battery bill.

CONTRACT, OVERRUN = 120, 1.0
# CONTRACT: the connection capacity (kW) agreed with the grid operator ("contracted transport
# capacity"). OVERRUN: EUR per kWh imported above it. Exceeding the contract can bring
# extra charges or a forced, more expensive contract; in congested grids (common in the
# Netherlands now) a larger contract may not even be available.

WEAR = 0.025
# EUR per kWh going in or out of the battery. Lithium-ion batteries lose capacity with each
# charge/discharge cycle. Rough estimate: pack ~300 EUR/kWh, ~6000 full cycles (typical for LFP,
# the chemistry used in most stationary batteries) -> 300 / (2 * 6000) = 0.025 EUR per kWh
# throughput. Not modelled: ageing over time even when idle ("calendar ageing"), and extra
# wear from very deep or very fast cycles.

CARBON = 0.0005
# EUR per kWh of throughput for the CO2 emitted when the battery was MADE ("embodied carbon",
# ~62 kg CO2 per kWh of LFP capacity, spread over its cycles: ~5 g per kWh, at EUR 100 per tonne).

CAP, PMAX, STEP = 100, 50, 5
# CAP:  energy capacity in kWh = how much the battery can store (here: usable capacity, 0-100%).
# PMAX: power rating in kW = how fast it can charge or discharge, limited by the inverter.
#       CAP/PMAX = 2 hours to go from empty to full (a "2-hour battery", or 0.5C).
#       A 100 kWh / 50 kW battery for an office with a ~130 kW winter peak can shave ~50 kW
#       for up to 2 hours.
# STEP: discretisation in kWh / kW, needed for the DP grid (not a physical property).
# Not modelled: round-trip losses (real batteries return ~85-95% of the energy put in).

S = np.arange(0, CAP + 1, STEP)       # battery state of charge (kWh stored)
U = np.arange(-PMAX, PMAX + 1, STEP)  # action: + charge (extra import), - discharge (covers load)
W = np.arange(0, 181, STEP)           # building load (kW): what the office consumes, the disturbance
P = np.arange(0, 231, STEP)           # highest import so far this month (kW), drives the peak charge

# ---------------- 2. Data ----------------
# Hourly whole-building electricity use of a real UK office (metered energy per hour).
load = pd.read_csv(f"{DATA}/data/processed/temp_open_utc_complete.csv", index_col=0,
                   parse_dates=True, usecols=["timestamp", "Office_Shawnette"]).iloc[:, 0]
# Meters log in UTC; office behaviour follows local time (people arrive at 08:00 local,
# including summer time), so convert to local time.
load = load.dropna().tz_convert("Europe/London").tz_localize(None)
load = load[~load.index.duplicated()].asfreq("h").interpolate()

# Outdoor temperature: offices use more electricity for heating when cold (heat pumps, electric
# heaters, pumps and fans) and for cooling when warm (air conditioning).
w = pd.read_csv(f"{DATA}/data/external/weather/weather6.csv", usecols=["timestamp", "TemperatureC"])
w = w[w.TemperatureC.between(-40, 50)]                                    # drop sensor errors
temp = w.set_index(pd.to_datetime(w.timestamp)).TemperatureC.resample("h").mean()
temp = temp.reindex(load.index).interpolate().bfill().ffill()

# Public holidays: the office is mostly empty, so the load looks like a Sunday.
HOLIDAYS = pd.to_datetime(["2014-12-25", "2014-12-26", "2015-01-01", "2015-04-03",
                           "2015-04-06", "2015-05-04", "2015-05-25", "2015-08-31"])
df = pd.DataFrame({"y": load, "temp": temp})
df["date"], df["hour"] = df.index.normalize(), df.index.hour
weekday = np.where(df.date.isin(HOLIDAYS), 6, df.index.dayofweek)        # holiday = Sunday
df["how"] = weekday * 24 + df.hour                                        # hour of week 0..167

# Day-ahead prices: in the EPEX day-ahead auction, buyers and sellers bid around noon for each
# hour of the NEXT day; the clearing price per hour is published right after. So when we plan,
# all of today's prices are already known (no forecast needed). Prices are high when demand is
# high or wind/solar are low, and can even go negative when there is a surplus of renewables.
# (Since 2025 the EU day-ahead market trades 15-minute products; in 2015 it was hourly.)
da = pd.read_csv(PRICES, index_col=0, parse_dates=True)["Real price"]      # EUR/MWh (1 MWh = 1000 kWh)
da = da[~da.index.duplicated()].reindex(df.index)
df["price"] = da.values / 1000 + ADDER                                     # EUR/kWh the building pays

# ---------------- 3. Demand model: Bayesian TOWT regression ----------------
# TOWT (Time-Of-Week-and-Temperature) is a standard model for commercial building load:
# a typical level for every hour of the week, plus a temperature effect.
def features(d):
    X = np.zeros((len(d), 170))
    X[np.arange(len(d)), d.how] = 1                 # one baseline per hour of the week (occupancy,
                                                    # opening hours, scheduled equipment)
    X[:, 168] = np.maximum(0, 12 - d.temp)          # heating: below ~12 C ("balance point") the
                                                    # building needs heat, more the colder it gets
    X[:, 169] = np.maximum(0, d.temp - 18)          # cooling: above ~18 C, air conditioning starts
    return X                                        # (between 12 and 18 C: little of either)

def forecast(train, day):
    """Day-ahead forecast made at midnight: mean and variance per hour, plus how strongly
    forecast errors persist from one hour to the next (phi)."""
    X, y = features(train), train.y.values
    noise = np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0])
    prior = np.diag(np.r_[np.full(168, 1e-4), [1e-2, 1e-2]])   # prior precision on coefficients
    Sigma = np.linalg.inv(X.T @ X / noise + prior)             # posterior covariance
    beta = Sigma @ X.T @ y / noise                             # posterior mean
    err = y - X @ beta
    phi = np.corrcoef(err[:-1], err[1:])[0, 1]                 # AR(1): error persistence per hour.
    # Physically: if the building uses more than expected now (extra people, a machine left on,
    # a colder morning), it usually keeps doing so for a few hours.
    Xd = features(day)
    param_var = np.einsum("ij,jk,ik->i", Xd, Sigma, Xd)
    return Xd @ beta, param_var, noise, phi

def update(mean, param_var, noise, phi, t, last_err):
    """Intraday update at hour t, after seeing the last error (measured - forecast).
    The smart meter gives the actual load every hour (or every 15 min); we use it to
    correct the rest of the day. Conditioning the AR(1) error model on it:
    hour t+k shifts by phi^k * last_err, and its noise variance shrinks to noise * (1 - phi^(2k))."""
    k = np.arange(1, 25 - t)
    m = mean[t:] + phi**k * last_err
    var = param_var[t:] + noise * (1 - phi**(2 * k))
    return m, np.sqrt(var)

def to_bins(mean, sd):
    """Gaussian predictive -> probabilities over the load levels W."""
    edges = np.r_[-np.inf, W[:-1] + STEP / 2, np.inf]
    return np.diff(norm.cdf((edges - mean[:, None]) / sd[:, None]), axis=1)

# ---------------- 4. Stochastic DP for one day ----------------
# Battery physics: the stored energy can't go below empty (0) or above full (CAP).
# An action that would overfill or overdrain is cut off, so "moved" is what really happened.
s_next = np.clip(S[:, None] + U, 0, CAP)          # (S,U) next state of charge
moved = s_next - S[:, None]                       # energy actually moved (+ in, - out)

def solve_day(D, price, credit):
    """Backward induction over the remaining hours (rows of D). Returns policy[hour, s, p]."""
    # Terminal cost at midnight:
    #  - PEAK_PRICE * P: the monthly peak charge for the peak level reached.
    #  - credit * S: energy still in the battery is worth something tomorrow (it saves buying
    #    that energy later), valued here at today's cheapest price.
    J = PEAK_PRICE * P[None, :] - credit * S[:, None]
    policy = np.zeros((len(D), len(S), len(P)), dtype=int)
    for t in reversed(range(len(D))):
        k = D[t] > 1e-5
        prob, w = D[t, k] / D[t, k].sum(), W[k]
        # Energy balance at the connection point: grid import = building load + battery charging
        # (or minus discharging). If the battery discharges more than the building uses, the
        # surplus would flow back to the grid; here we assume it earns nothing (max(0, ...)).
        imp = np.maximum(0, w + moved[:, :, None])                              # grid import (S,U,W)
        cost = (price[t] * imp                                  # energy charge for this hour
                + OVERRUN * np.maximum(0, imp - CONTRACT)       # penalty above contracted capacity
                + (WEAR + CARBON) * np.abs(moved)[:, :, None])  # battery wear + embodied CO2
        # Peak charge: the month's peak can only go up. p_next = max(p, import now).
        peak = np.maximum(P[:, None, None, None], imp[None]) // STEP            # next peak (P,S,U,W)
        future = J[(s_next // STEP)[:, None, :, None], peak.swapaxes(0, 1)]       # (S,P,U,W)
        Q = ((cost[:, None] + future) * prob).sum(-1)                           # expected cost (S,P,U)
        policy[t], J = Q.argmin(-1), Q.min(-1)
    return policy

# ---------------- 5. Roll through the year, hour by hour, on the real load ----------------
TRAIN_DAYS = 56                                   # learn from the last 8 weeks: long enough for
                                                  # weekly patterns, short enough to follow seasons
CTRLS = ["No battery", "Rule-based", "Stochastic DP (hourly)"]
days = [d for d in df.date.unique()[TRAIN_DAYS:]
        if (df.date == d).sum() == 24 and df.price[df.date == d].notna().all()]
# The bill, split into its parts (all in EUR):
bill = {c: dict(energy=0, peak=0, overrun=0, wear=0, carbon=0) for c in CTRLS}
state = {c: dict(s=50, p=0, month=None) for c in CTRLS}   # start half full (50 kWh), no peak yet
last_err = 0.0                                    # latest observed forecast error (kW)

for d in days:
    day = df[df.date == d]
    y, price = day.y.values, day.price.values
    train = df[(df.date < d) & (df.date >= d - pd.Timedelta(days=TRAIN_DAYS))]
    mean, param_var, noise, phi = forecast(train, day)
    thr = np.percentile(train.y, 90)              # rule: shave load above the 90th percentile

    for c in CTRLS:
        st = state[c]
        if st["month"] != d.month:                # billing is monthly: charge last month's peak,
            bill[c]["peak"] += PEAK_PRICE * st["p"]   # then the peak starts from 0 again
            st["month"], st["p"] = d.month, 0

    for t in range(24):
        for c in CTRLS:
            st, b = state[c], bill[c]
            s, p = st["s"], st["p"]
            if c == "No battery":
                u = 0
            elif c == "Rule-based":
                # Classic peak-shaving rule used in practice: discharge when the (forecast) load is
                # above a threshold, recharge at night when load and prices are usually low.
                u = (-min(PMAX, STEP * round((mean[t] - thr) / STEP)) if mean[t] > thr
                     else PMAX if t < 7 else 0)
            else:                                 # update the forecast with what we just saw, re-solve
                m, sd = update(mean, param_var, noise, phi, t, last_err)
                u = U[solve_day(to_bins(m, sd), price[t:], price.min())[0, s // STEP, int(p) // STEP]]
            s2 = int(np.clip(s + u, 0, CAP))      # battery limits: can't go below empty or above full
            imp = max(0.0, y[t] + s2 - s)         # what the meter at the grid connection sees
            b["energy"] += price[t] * imp
            b["overrun"] += OVERRUN * max(0, imp - CONTRACT)
            b["wear"] += WEAR * abs(s2 - s)
            b["carbon"] += CARBON * abs(s2 - s)
            st["s"], st["p"] = s2, max(p, imp)    # monthly peak can only rise
        last_err = y[t] - mean[t]                 # meter reading now; used from the next hour on

for c in CTRLS:
    bill[c]["peak"] += PEAK_PRICE * state[c]["p"]  # bill the last month's peak

# ---------------- 6. Report ----------------
print(f"{len(days)} days, {days[0].date()} to {days[-1].date()}; error persistence phi ~ {phi:.2f}\n")
print(f"{'EUR':<24}{'energy':>9}{'peak':>8}{'overrun':>9}{'wear':>7}{'carbon':>8}{'total':>9}"
      f"{'saving':>8}{'peak share':>12}")
base = sum(bill["No battery"].values())
for c, b in bill.items():
    tot = sum(b.values())
    print(f"{c:<24}{b['energy']:9.0f}{b['peak']:8.0f}{b['overrun']:9.0f}{b['wear']:7.0f}"
          f"{b['carbon']:8.1f}{tot:9.0f}{base - tot:8.0f}{b['peak'] / tot:11.1%}")

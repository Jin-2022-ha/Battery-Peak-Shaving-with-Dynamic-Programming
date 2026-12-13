"""
Tests the stochastic optimal control framework, solved by dynamic programming (backward induction),
against an adaptive peak-shaving threshold rule (same information), plus two reference controllers
(the rule with live meter, and a DP with perfect foresight), for a battery at a real office building.
The building's electricity demand is uncertain and is modelled probabilistically (Bayesian TOWT
regression, updated every hour); the day-ahead electricity prices are known in advance.

Data: Building Data Genome Project, 'Office_Shawnette' (UK), hourly meter data Dec 2014 - Nov 2015.
Prices: hourly Belgian EPEX day-ahead prices 2015 (epftoolbox benchmark, github.com/jeslago/epftoolbox).
Usage: python3 battery_real_data.py <path to the-building-data-genome-project> <epftoolbox BE csv>
"""
import sys
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

DATA, PRICES = sys.argv[1], sys.argv[2]

# ---------------- 1. Tariff and battery ----------------
# The building pays per kWh (day-ahead price + ADDER), per kW of the month's peak import, and an
# overrun penalty for every kWh above its contracted capacity.
# Battery wear: ~300 EUR/kWh pack over ~6000 full cycles -> 0.025 EUR per kWh charged or discharged.
ADDER = 0.09
PEAK_PRICE = 7.0
CONTRACT, OVERRUN = 120, 1.0
WEAR = 0.025
CAP, PMAX, STEP = 100, 50, 5

S = np.arange(0, CAP + 1, STEP)
U = np.arange(-PMAX, PMAX + 1, STEP)
W = np.arange(0, 181, STEP)
P = np.arange(0, 231, STEP)

# ---------------- 2. Data ----------------
load = pd.read_csv(f"{DATA}/data/processed/temp_open_utc_complete.csv", index_col=0,
                   parse_dates=True, usecols=["timestamp", "Office_Shawnette"]).iloc[:, 0]
load = load.dropna().tz_convert("Europe/London").tz_localize(None)
load = load[~load.index.duplicated()].asfreq("h").interpolate()

w = pd.read_csv(f"{DATA}/data/external/weather/weather6.csv", usecols=["timestamp", "TemperatureC"])
w = w[w.TemperatureC.between(-30, 45)]                                    # drop sensor errors
temp = w.set_index(pd.to_datetime(w.timestamp)).TemperatureC.resample("h").mean()
temp = temp.reindex(load.index).interpolate().bfill().ffill()

HOLIDAYS = pd.to_datetime(["2014-12-25", "2014-12-26", "2015-01-01", "2015-04-03",
                           "2015-04-06", "2015-05-04", "2015-05-25", "2015-08-31"])
df = pd.DataFrame({"y": load, "temp": temp})
df["date"], df["hour"] = df.index.normalize(), df.index.hour
weekday = np.where(df.date.isin(HOLIDAYS), 6, df.index.dayofweek)        # holiday = Sunday
df["how"] = weekday * 24 + df.hour                                        # hour of week 0..167

# Day-ahead prices: a different price for every hour, all published the day before,
# so they are known (deterministic) over the whole planning horizon.
da = pd.read_csv(PRICES, index_col=0, parse_dates=True)["Real price"]      # EUR/MWh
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
    """Backward induction over the remaining hours (rows of D), see "Dynamic programming
    algorithm" in the README: J_T = G, then J_t(x) = min_u E[ g(x,u,W) + J_{t+1}(f(x,u,W)) ].
    Returns the optimal policy[hour, s, p]."""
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
                + WEAR * np.abs(moved)[:, :, None])             # battery wear
        # Peak charge: the month's peak can only go up. p_next = max(p, import now).
        peak = np.maximum(P[:, None, None, None], imp[None]) // STEP            # next peak (P,S,U,W)
        future = J[(s_next // STEP)[:, None, :, None], peak.swapaxes(0, 1)]       # (S,P,U,W)
        Q = ((cost[:, None] + future) * prob).sum(-1)                           # expected cost (S,P,U)
        policy[t], J = Q.argmin(-1), Q.min(-1)
    return policy

# ---------------- 5. Baseline: adaptive peak-shaving threshold rule ----------------
MARGIN = 0.9                                      # plan with at most 90% of the battery energy

def daily_threshold(fc):
    """Lowest grid-import threshold the battery can hold for today's forecast fc (kW per hour):
    (a) fc - threshold never exceeds the discharge power PMAX, and
    (b) the energy above the threshold fits in the battery (with a safety margin)."""
    for thr in np.arange(0, fc.max() + STEP, 1.0):
        above = np.maximum(0, fc - thr)
        if above.max() <= PMAX and above.sum() <= MARGIN * CAP:
            return thr
    return fc.max()

def rule_action(load_now, s, p, thr_day, t, price):
    """Hold the grid import at the threshold, using the live meter reading load_now.
    Never shave below the month's peak so far (already paid for), never allow more than the
    contracted capacity. Recharge when the load is below the threshold, without creating a new
    peak, at night or when the price is below today's median."""
    thr = min(max(thr_day, p), CONTRACT)
    if load_now > thr:
        u = -min(PMAX, load_now - thr, s)
    elif t < 7 or price[t] <= np.median(price):
        u = min(PMAX, thr - load_now, CAP - s)
    else:
        u = 0
    return STEP * np.floor(u / STEP)

# ---------------- 6. Roll through the year, hour by hour, on the real load ----------------
TRAIN_DAYS = 56                                   # learn from the last 8 weeks: long enough for
                                                  # weekly patterns, short enough to follow seasons
# Four controllers, from least to most information:
#   Rule (forecast)        : threshold rule, decides at the start of each hour from the forecast
#   Stochastic DP          : same information, decides with the stochastic DP
#   Rule (live meter)      : threshold rule that also sees the actual load of the current hour
#   DP (perfect foresight) : knows the whole day's actual load in advance (unreachable benchmark)
CTRLS = ["Rule (forecast)", "Stochastic DP", "Rule (live meter)", "DP (perfect foresight)"]
PLOT = ["Rule (forecast)", "Stochastic DP"]       # the main, same-information comparison
days = [d for d in df.date.unique()[TRAIN_DAYS:]
        if (df.date == d).sum() == 24 and df.price[df.date == d].notna().all()]
# The bill, split into its parts (all in EUR):
bill = {c: dict(energy=0, peak=0, overrun=0, wear=0) for c in CTRLS}
state = {c: dict(s=50, p=0, month=None) for c in CTRLS}   # start half full (50 kWh), no peak yet
last_err = 0.0                                    # latest observed forecast error (kW)
log = {c: dict(time=[], load=[], imp=[], soc=[]) for c in CTRLS}   # hourly record, for the plots

for d in days:
    day = df[df.date == d]
    y, price = day.y.values, day.price.values
    train = df[(df.date < d) & (df.date >= d - pd.Timedelta(days=TRAIN_DAYS))]
    mean, param_var, noise, phi = forecast(train, day)
    thr_day = daily_threshold(mean)               # rule: today's threshold from the forecast mean
    true_load = np.eye(len(W))[np.clip(np.round(y / STEP).astype(int), 0, len(W) - 1)]
    foresight_policy = solve_day(true_load, price, price.min())   # knows today's real load

    for c in CTRLS:
        st = state[c]
        if st["month"] != d.month:                # billing is monthly: charge last month's peak,
            bill[c]["peak"] += PEAK_PRICE * st["p"]   # then the peak starts from 0 again
            st["month"], st["p"] = d.month, 0

    for t in range(24):
        for c in CTRLS:
            st, b = state[c], bill[c]
            s, p = st["s"], st["p"]
            if c == "Rule (forecast)":            # this hour's updated forecast
                m, _ = update(mean, param_var, noise, phi, t, last_err)
                u = rule_action(m[0], s, p, thr_day, t, price)
            elif c == "Rule (live meter)":        # the actual load of this hour
                u = rule_action(y[t], s, p, thr_day, t, price)
            elif c == "Stochastic DP":            # update the forecast with what we just saw, re-solve
                m, sd = update(mean, param_var, noise, phi, t, last_err)
                u = U[solve_day(to_bins(m, sd), price[t:], price.min())[0, s // STEP, int(p) // STEP]]
            else:                                 # perfect foresight
                u = U[foresight_policy[t, s // STEP, int(p) // STEP]]
            s2 = int(np.clip(s + u, 0, CAP))      # battery limits: can't go below empty or above full
            imp = max(0.0, y[t] + s2 - s)         # what the meter at the grid connection sees
            b["energy"] += price[t] * imp
            b["overrun"] += OVERRUN * max(0, imp - CONTRACT)
            b["wear"] += WEAR * abs(s2 - s)
            st["s"], st["p"] = s2, max(p, imp)    # monthly peak can only rise
            for key, val in [("time", day.index[t]), ("load", y[t]), ("imp", imp), ("soc", s2)]:
                log[c][key].append(val)
        last_err = y[t] - mean[t]                 # meter reading now; used from the next hour on

for c in CTRLS:
    bill[c]["peak"] += PEAK_PRICE * state[c]["p"]  # bill the last month's peak

# ---------------- 7. Report ----------------
print(f"{len(days)} days, {days[0].date()} to {days[-1].date()}; error persistence phi ~ {phi:.2f}\n")
print(f"{'EUR':<24}{'energy':>9}{'peak':>8}{'overrun':>9}{'wear':>7}{'total':>9}{'peak share':>12}")
total = {c: sum(b.values()) for c, b in bill.items()}
for c, b in bill.items():
    print(f"{c:<24}{b['energy']:9.0f}{b['peak']:8.0f}{b['overrun']:9.0f}{b['wear']:7.0f}"
          f"{total[c]:9.0f}{b['peak'] / total[c]:11.1%}")
print(f"\nSmarter decisions, same information (rule - DP):        EUR {total['Rule (forecast)'] - total['Stochastic DP']:.0f}")
print(f"Information about the current hour (forecast - live):  EUR {total['Rule (forecast)'] - total['Rule (live meter)']:.0f}")
print(f"Perfect knowledge of the day (live rule - foresight):  EUR {total['Rule (live meter)'] - total['DP (perfect foresight)']:.0f}")

# ---------------- 8. Plots (saved to figures/) ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
COLORS = {"Rule (forecast)": "#f47230", "Stochastic DP": "#257de0"}
LOAD_GRAY, INK, INK2, GRID = "#9c9c9c", "#1f1f1f", "#6b6b6b", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6})
series = {c: pd.DataFrame(log[c]).set_index("time") for c in PLOT}
building = series["Stochastic DP"].load

# Figure 1: power over time in the week with the highest building load
t_max = building.idxmax()
start = t_max.normalize() - pd.Timedelta(days=t_max.dayofweek)          # Monday of that week
week = slice(start, start + pd.Timedelta(days=7) - pd.Timedelta(hours=1))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                               gridspec_kw=dict(height_ratios=[3, 2], hspace=0.12))
ax1.step(building.loc[week].index, building.loc[week], where="post", color=LOAD_GRAY, lw=1.4,
         label=f"Building load  (peak {building.loc[week].max():.0f} kW)")
for c in PLOT:
    d = series[c].loc[week]
    ax1.step(d.index, d.imp, where="post", color=COLORS[c], lw=2,
             label=f"Grid import, {c}  (peak {d.imp.max():.0f} kW)")
ax1.axhline(CONTRACT, color=INK2, lw=1, ls="--")
ax1.text(start + pd.Timedelta(days=5, hours=2), CONTRACT + 2, f"contracted capacity {CONTRACT} kW",
         color=INK2, fontsize=9, va="bottom")
ax1.set_ylabel("Power (kW)")
ax1.set_ylim(40, 185)
ax1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncol=2)
ax1.set_title(f"Power over time, week of {start:%d %b %Y}", loc="left", color=INK)
for c in PLOT:
    d = series[c].loc[week]
    ax2.step(d.index, d.soc, where="post", color=COLORS[c], lw=2, label=c)
ax2.set_ylabel("Battery charge (kWh)")
ax2.set_ylim(-5, CAP + 5)
ax2.legend(loc="center right", frameon=False, fontsize=9, labelcolor=INK, ncol=2)
ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d"))
fig.savefig("figures/week_profile.png", dpi=150, bbox_inches="tight")

# Figure 2 + table: monthly peak import (what the peak charge is billed on)
peaks = pd.DataFrame({"Building load": building.resample("MS").max(),
                      **{c: series[c].imp.resample("MS").max() for c in PLOT}})
fig, ax = plt.subplots(figsize=(10, 3.8))
x, wdt = np.arange(len(peaks)), 0.36
for i, c in enumerate(PLOT):
    ax.bar(x + (i - 0.5) * (wdt + 0.03), peaks[c], wdt, color=COLORS[c], label=c)
ax.scatter(x, peaks["Building load"], marker="_", s=420, color=INK, lw=2, zorder=3,
           label="Building load peak")
ax.set_xticks(x, [f"{m:%b}" for m in peaks.index])
ax.set_ylabel("Monthly peak import (kW)")
ax.set_title(f"Monthly peak import (billed at EUR {PEAK_PRICE:.0f} per kW)", loc="left", color=INK)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1),
          labelcolor=INK)
ax.grid(axis="x", visible=False)
fig.savefig("figures/monthly_peaks.png", dpi=150, bbox_inches="tight")
peaks.index = peaks.index.strftime("%b %Y")
peaks.round(0).astype(int).to_csv("figures/monthly_peaks.csv")
print("\nMonthly peak import (kW):\n" + peaks.round(0).astype(int).to_string())
print("\nPlots saved to figures/week_profile.png and figures/monthly_peaks.png")

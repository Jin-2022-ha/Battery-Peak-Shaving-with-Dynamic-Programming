# Battery peak shaving for an office building with stochastic dynamic programming

A behind-the-meter battery for a commercial building, controlled by **stochastic dynamic
programming (DP)** with a **Bayesian demand forecast** that is updated every hour.
It's tested on one year of real metered building data and real day-ahead electricity prices,
against a rule-based peak-shaving controller.

## The problem

A business electricity bill is not only "price × kWh". This project models:

| Cost component | What drives it |
|---|---|
| Energy charge | hourly day-ahead price + supplier margin, taxes and grid energy fees, per kWh imported |
| Peak (capacity) charge | the highest hourly import of the month, per kW |
| Overrun penalty | every kWh imported above the contracted connection capacity |
| Battery wear + embodied CO₂ | every kWh charged or discharged |

The battery (100 kWh, 50 kW) has to decide each hour whether to charge or discharge,
while the building's load in the coming hours is uncertain.

## Method

**Stochastic optimal control.** The problem is formulated as a Markov decision process:

- **State:** battery state of charge *s*, and the highest import so far this month *p*.
  Adding *p* to the state (state augmentation) turns the non-additive monthly peak charge
  into a terminal cost, so the problem fits the standard additive DP framework.
- **Action:** charge or discharge, −50…+50 kW.
- **Disturbance:** the building load, with a probability distribution from the forecast model.
- **Dynamics:** s' = clip(s + u, 0, capacity), p' = max(p, import).
- **Solution:** backward induction (Bellman recursion) over the remaining hours of the day,
  re-solved every hour with the newest forecast (receding horizon).

**Bayesian demand model.** A Time-Of-Week-and-Temperature (TOWT) regression, a standard model
for commercial building load: one baseline for each of the 168 hours of the week plus heating
and cooling terms, with a holiday calendar. It's fitted by Bayesian linear regression on a
rolling 8-week window, so the forecast is a full predictive distribution, not just a point.

**Hourly updating.** Forecast errors persist from hour to hour (AR(1), φ ≈ 0.87 for this
building). After each meter reading, the forecast for the rest of the day is conditioned on the
observed error. The forecast shifts by φᵏ × error, and the uncertainty for the next hours shrinks.

## Results

309 days (26 Jan – 30 Nov 2015), office building with ~130 kW winter peak, real hourly
Belgian day-ahead prices. All costs in EUR; tariff parameters are illustrative.

| EUR over 309 days | Rule-based peak shaving | Stochastic DP (hourly) |
|---|---|---|
| Energy | 63,009 | 62,513 |
| Peak charge | 8,645 | 7,938 |
| Overrun | 850 | 21 |
| Wear | 41 | 844 |
| Carbon | 0.8 | 16.9 |
| **Total** | **72,547** | **71,333** |
| **Saving vs. no battery** | **104** | **1,317** |

Most of the DP's gain comes from a lower monthly peak and almost no overrun penalties.
Because it reasons about the probability of a peak, it keeps energy in reserve for the
hours that matter. The rule only reacts to a fixed threshold.

## How to run

```bash
pip install -r requirements.txt
bash get_data.sh            # downloads the two open datasets (~60 MB) into ./data
python3 battery_real_data.py data/building-data-genome \
    data/epftoolbox/forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv
```

The run takes about 4 minutes on a laptop (the DP is re-solved every hour of the year).

`toy_examples/` has two small, self-contained scripts that build up the method step by step:
basic DP for a battery, then peak charges with a Bayesian (Dirichlet) demand model.

## Limitations and next steps

- Battery round-trip losses and calendar ageing aren't modelled yet.
- Hourly data only; real capacity tariffs often use 15-minute peaks.
- Measured temperature is used as if it were a perfect weather forecast.
- The DP horizon ends at midnight; a rolling 24-hour horizon would plan better in the evening.
- One building and an illustrative tariff; results shouldn't be read as a business case.
- Possible extensions: a two-sided carbon objective using the grid's hourly carbon
  intensity, PV generation, and hierarchical models across several buildings.

## Data sources

- Building load and weather: Miller, C. & Meggers, F. *The Building Data Genome Project*,
  [github.com/buds-lab/the-building-data-genome-project](https://github.com/buds-lab/the-building-data-genome-project)
  (building `Office_Shawnette`, UK).
- Day-ahead prices: Lago, J., Marcjasz, G., De Schutter, B. & Weron, R. (2021).
  *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best
  practices and an open-access benchmark.* Applied Energy 293.
  [github.com/jeslago/epftoolbox](https://github.com/jeslago/epftoolbox)

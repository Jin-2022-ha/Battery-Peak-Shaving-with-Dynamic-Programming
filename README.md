# Battery peak shaving for an office building with Bayesian demand forecasting and stochastic dynamic programming

## Problem

A 100 kWh / 50 kW battery sits behind the meter of a real office building. Every hour it
chooses an **action**: charge or discharge between −50 and +50 kW, limited by how full the
battery is.

The building's electricity cost has these parts:
- **energy charge:** hourly day-ahead price + a fixed surcharge, per kWh imported
- **peak charge:** per kW of the month's highest hourly import
- **overrun penalty:** per kWh imported above the contracted capacity (120 kW)
- **battery wear:** per kWh charged or discharged

The hourly **day-ahead prices are published the day before, so they are known values**
when the battery plans. The **building's demand is uncertain**. We model that uncertainty with
**Bayesian regression**, and solve the resulting optimisation problem with **stochastic
dynamic programming (DP)**.

## Theory: stochastic optimal control and dynamic programming

The formulation and notation below follow the TU Delft course notes on dynamic programming and stochastic control [2], which are based on Bertsekas [1]. The backward induction rests on Bellman's principle of optimality [3].

**Stochastic optimal control problem.** A Markov decision process with planning horizon
$T \in \mathbb{N}$, state space $\mathbb{X}$, action space $\mathbb{U}$, and dynamics

$$X_{t+1} = f(X_t, U_t, W_{t+1}), \qquad t = 0, 1, \dots, T-1,$$

where $X_t \in \mathbb{X}$ is the state, $U_t \in \mathbb{U}$ the control, and
$W_{t+1} \in \mathbb{W}$ a disturbance, conditionally independent given $X_t$ and $U_t$, with
distribution $p_{W_{t+1} \mid X_t, U_t}$. There is a running cost
$g : \mathbb{X} \times \mathbb{U} \to \mathbb{R}$ and a terminal cost
$G : \mathbb{X} \to \mathbb{R}$.

A deterministic Markov policy $\mu = (\mu_t : \mathbb{X} \to \mathbb{U})_{t=0}^{T-1}$ has
expected cost from initial state $x$

$$J_0^{\mu}(x) = \mathbb{E}\left[\sum_{t=0}^{T-1} g\big(X_t, \mu_t(X_t)\big) + G(X_T) \,\middle|\, X_0 = x\right],$$

and an optimal policy $\mu^\star$ minimises it:

$$J_0^\star(x) = J_0^{\mu^\star}(x) = \min_{\mu} J_0^{\mu}(x), \qquad \forall x \in \mathbb{X}.$$

**Solution: the dynamic programming algorithm.** Minimising directly over policies means
optimising over a space of functions. Instead, define the *tail problem* $\mathcal{P}_t$: the
optimal cost-to-go from state $X_t = x$ at time $t$ to the end of the horizon,

$$J_t^\star(x) = \min_{(\mu_k)_{k=t}^{T-1}} \mathbb{E}\left[\sum_{k=t}^{T-1} g\big(X_k, \mu_k(X_k)\big) + G(X_T) \,\middle|\, X_t = x\right].$$

$\mathcal{P}_0$ is the original problem, and $\mathcal{P}_T$ is simply $J_T^\star(x) = G(x)$.
The tail problems are solved by **backward induction**, from $t = T-1$ down to $0$:

$$J_T^\star(x) = G(x), \qquad
J_t^\star(x) = \min_{u \in \mathbb{U}} \mathbb{E}\Big[ g(x, u, W_{t+1}) + J_{t+1}^\star\big(f(x, u, W_{t+1})\big) \Big],$$

and the minimising $u$ gives the optimal action $\mu_t^\star(x)$. This is what `solve_day()`
in the code computes.

**The battery problem in this framework:**

| Framework | This project |
|---|---|
| Time step, horizon $T$ | 1 hour; from the current hour to midnight |
| State $X_t$ | $(s_t, p_t)$: battery charge $s_t$ (kWh) and highest grid import so far this month $p_t$ (kW) |
| Action $U_t$ | charge (+) or discharge (−), between −50 and +50 kW |
| Disturbance $W_{t+1}$ | the building's load in the coming hour, from the Bayesian model |
| Dynamics $f$ | $s_{t+1} = \mathrm{clip}(s_t + u_t,\, 0,\, 100)$, $\quad p_{t+1} = \max(p_t,\, \text{import}_t)$ |
| Running cost $g$ | price$_t$ × import$_t$ + overrun penalty × max(0, import$_t$ − 120) + wear × \|energy moved\| |
| Terminal cost $G$ | peak price × $p_T$ − value of the energy left in the battery |

Here import$_t$ = max(0, load$_t$ + energy moved into the battery). The peak charge depends on
the *maximum* import over the month, which is not a sum of hourly costs. Adding the running
peak $p_t$ to the state (**state augmentation**) turns it into a terminal cost, so the
problem fits the additive framework. The DP is solved again every hour with the newest
forecast, and only the first action is applied (receding horizon).

## Bayesian demand model

The DP needs the probability distribution of the building's load in each coming hour. It
comes from a **Time-Of-Week-and-Temperature (TOWT) regression**, a standard model for
commercial building load:

$$y_t = \beta_{\text{how}(t)} + \beta_h \max(0,\, 12 - T_t) + \beta_c \max(0,\, T_t - 18) + \varepsilon_t,$$

with one baseline $\beta_{\text{how}}$ for each of the 168 hours of the week (public holidays
count as Sundays), a heating term below 12 °C and a cooling term above 18 °C.

- **Bayesian fit.** With a Gaussian prior on the coefficients and Gaussian noise, the
  posterior is Gaussian too. It's refitted every day on the last 8 weeks of data. The
  forecast for each hour is a full predictive distribution: its variance combines the noise
  and the remaining uncertainty about the coefficients.
- **Hourly update.** Forecast errors persist from hour to hour (AR(1), $\phi \approx 0.87$ for
  this building). After each meter reading, the forecast for hour $t+k$ is conditioned on the
  latest error $e_t$:

$$\hat{y}_{t+k} \leftarrow \hat{y}_{t+k} + \phi^k e_t, \qquad
\sigma^2_{t+k} = \sigma^2_\text{param} + \sigma^2_\text{noise}\,(1 - \phi^{2k}).$$

  If the building is unexpectedly busy this morning, the next hours are expected to be
  busier too, and the battery plan adapts.

## Results

### Baseline: adaptive peak-shaving threshold rule

The comparison is against a rule commonly used for battery peak shaving:
1. **Every morning**, compute the lowest grid-import threshold the battery can hold for
   today's forecast. The load above the threshold must never exceed the 50 kW discharge power,
   and the energy above it must fit in 90% of the battery.
2. **Effective threshold** = min(max(daily threshold, month's peak so far), 120 kW). There's no
   point shaving below a peak that's already paid for, and the import shouldn't exceed the
   contract.
3. **Discharge** whenever the load is above the threshold, just enough to hold the import at
   the threshold.
4. **Recharge** at night or when the price is below today's median, but never so much that the
   charging pushes the import above the threshold.

### Cost comparison

Cost over 309 days (26 Jan – 30 Nov 2015, illustrative tariff). In the main comparison, the
threshold rule and the stochastic DP have **the same information**: they decide at the start of
each hour, using the same Bayesian forecast (updated with the latest meter reading). Only the
decision method differs. Two reference controllers show the value of more information: the
same rule reacting to the **live meter** (it sees the actual load of the current hour), and a
DP with **perfect foresight** (it knows the whole day's actual load in advance, which no real
controller can).

| EUR | Rule (forecast) | Stochastic DP | Rule (live meter) | DP (perfect foresight) |
|---|---|---|---|---|
| Energy | 63,003 | 62,504 | 62,955 | 62,623 |
| Peak charge | 8,477 | 7,938 | 7,854 | 7,469 |
| Overrun | 250 | 21 | 66 | 59 |
| Wear | 138 | 855 | 350 | 539 |
| **Total** | **71,868** | **71,318** | **71,225** | **70,691** |

With the same information, the stochastic DP is **€550 cheaper** than the rule. The rule holds
the import at a threshold based on the forecast *mean*, so when the actual load comes in
higher than forecast, the import goes above the threshold. That's where its extra peak and
overrun costs come from. The DP plans with the full forecast distribution: it keeps charge in
reserve for a possible higher load, and it weighs prices, the risk of a new peak, and battery
wear together. It cycles the battery more, but the lower peak and overrun costs more than pay
for the extra wear.

So the ranking tells a clear story:
- **Information about the current hour** (live meter) is worth about €640.
- **A smarter decision method** with the same information (stochastic DP vs rule) is worth about €550.
- **Perfect knowledge of the rest of the day** would be worth about €530 more.

### Power over time

![Power over time](figures/week_profile.png)

The week with the highest building load (peak 135 kW), for the two controllers of the main
comparison. The rule refills the battery in the evening and at night, while the stochastic DP
charges in the early morning, just ahead of the working day. The DP's highest import that week
was 124 kW, against 132 kW for the rule.

## Follow-up problem

The DP plans only until midnight, while the peak charge is billed on the month's highest import; a coarse monthly DP that provides the terminal cost for the hourly DP is the next step.

## How to run

```bash
pip install -r requirements.txt
bash get_data.sh            # downloads the two open datasets (~60 MB) into ./data
python3 battery_real_data.py data/building-data-genome \
    data/epftoolbox/forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv
```

It runs in about 4 minutes and writes the plots and a table of monthly peaks to `figures/`.
`toy_examples/` has two small scripts that build up the method step by step.

## Data sources

- Building load and weather: *The Building Data Genome Project*,
  [github.com/buds-lab/the-building-data-genome-project](https://github.com/buds-lab/the-building-data-genome-project)
  (building `Office_Shawnette`, UK, hourly, Dec 2014 – Nov 2015).
- Day-ahead prices: hourly Belgian EPEX day-ahead prices 2015, from the open-access benchmark of
  Lago, J., Marcjasz, G., De Schutter, B. & Weron, R. (2021), *Forecasting day-ahead electricity
  prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark*,
  Applied Energy 293. [github.com/jeslago/epftoolbox](https://github.com/jeslago/epftoolbox)
  (Apache-2.0). `get_data.sh` downloads the file from the original repository.

## References

1. D. P. Bertsekas, *Dynamic Programming and Optimal Control*, Vol. I, 4th ed. Athena Scientific, 2017 (Chapters 1 and 4).
2. A. Sharifi Kolarijani and P. Mohajerin Esfahani, *Dynamic Programming and Stochastic Control (SC42110)*, lecture notes, Delft Center for Systems and Control, TU Delft, version 2024.05.23.
3. R. Bellman, *Dynamic Programming*. Princeton University Press, 1957.

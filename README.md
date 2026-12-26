# ngkan

[![tests](https://github.com/anirbanchakraborti/ngkan/actions/workflows/tests.yml/badge.svg)](https://github.com/anirbanchakraborti/ngkan/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Next-generation reservoir computing (NGRC), Kolmogorov–Arnold reservoir computing (KARC), echo state networks and
Kolmogorov–Arnold networks (KANs) for forecasting dynamical systems, under one interface, with a constraint that
prescribes the transverse Lyapunov exponent of any model that is linear in its weights.

This is the code of the article *Next-generation reservoir computing and Kolmogorov–Arnold networks for forecasting
dynamical systems: A review with new numerical comparisons*. It reproduces its numbers and data figures.

Only NumPy, SciPy and Numba are needed. No GPU.

![Forecasts of the Lorenz system and of a Hindmarsh-Rose neuron from one observed variable](docs/forecasts.png)

*Free-running forecasts (colour) and truth (grey) from one observed variable. Dotted lines: end of the valid forecast.*

## Install

```bash
git clone https://github.com/anirbanchakraborti/ngkan.git
cd ngkan
pip install -e ".[experiments,dev]"
pytest
```

## First forecast

```python
from ngkan import systems
from ngkan.features import KARC
from ngkan.models import Regression, Scaler
from ngkan.metrics import valid_time

x = systems.sample("lorenz_x", 40000)              # Lorenz-63, only x is observed, step h = 0.01
u = Scaler(x[:30000], odd=True)(x)                 # training range -> [-0.98, 0.98]

f = KARC(6, 2, 8, "fourier", 3.0, odd=True)        # 6 delays, products of 2 out of 8 Fourier functions per delay
R = Regression(f, u[:30000], k=6, s=15, h=0.01)    # delays 0, 15, ..., 75 samples
model = R.model(beta=1e-6, lam=-13)                # ridge regression; lam=None leaves the exponent free

pred, escape = model.rollout(u[None, :30000], 1000)
print(valid_time(pred, u[None, 30000:31000], 0.01))
```

Start with [`quickstart.ipynb`](quickstart.ipynb). Newcomers may prefer the tutorial in Appendix D of the article,
whose figures are made by [`tutorial/`](tutorial).

## What is where

| Path | Content |
|---|---|
| `ngkan/features.py` | feature maps: `TotalDegree` (NGRC, NGRC-Ch), `KARC` (Fourier, Chebyshev, B-spline; any interaction order) |
| `ngkan/models.py` | `Regression` with and without the constraint, closed-loop and driven forecasts, exact driven exponent, closed-loop Lyapunov spectrum |
| `ngkan/reservoir.py` | echo state network with a linear or a spline (KAN-layer) readout, optional constraint |
| `ngkan/kan.py` | multi-layer KAN, Levenberg–Marquardt or Adam; `LastLayer` re-solves its last layer by ridge regression |
| `ngkan/metrics.py` | valid time, bootstrap intervals, climate distances |
| `ngkan/systems.py` | Lorenz-63, double scroll, Hindmarsh–Rose neurons, logistic and Ikeda maps |
| `experiments/` | one script per experiment of the article (table below) |
| `results/` | the numbers behind every table and figure, as JSON |
| `make_figures.py` | draws all data figures of the main text from `results/` |
| `tutorial/` | eight methods on five models, twelve methods on stock prices: figures of the tutorial appendix |
| `notebooks/` | the notebooks on which the tutorial is based (without outputs) |
| `data/` | place for the stock prices (not included, see below) |
| `tests/` | ten tests: derivatives, closed loop against direct evaluation, cost formula, Lyapunov exponents |

## Reproduce the article

| Script | Article | Time (2 cores) |
|---|---|---|
| `01_benchmark_scalar.py [system]` | main benchmark, climate, thresholds | 25–60 min per system |
| `02_benchmark_full_state.py` | Lorenz and double scroll, full state | 15 min |
| `03_stability.py scan conditioning` | scan of the prescribed exponent, conditioning | 20 min |
| `04_ikeda_representation.py` | Ikeda map | 15 min |
| `05_financial_indices.py` | stock indices | 10 min |
| `06_test_systems.py` | bifurcation diagrams, sensitivity to parameters | 15 min |
| `07_logistic_precision.py` | logistic map | 1 min |
| `08_transverse_exponent.py` | exponents over 12 training segments, delays, interaction order | 60 min |
| `09_spatiotemporal.py` | Lorenz-96, Kuramoto–Sivashinsky, number of sites | 20 min |
| `10_noise.py` | types and levels of noise | 40 min |
| `11_neuron_parameters.py` | convergence of exponents, ten neuron parameter sets | 40 min |
| `12_cost.py` | training and forecast time (run it on an idle machine) | 5 min |

```bash
python experiments/01_benchmark_scalar.py lorenz_x
python make_figures.py figures                    # all figures; add names to draw some of them
python tutorial/run.py && python tutorial/figures.py
python tutorial/stock_prices.py                   # stock prices with all methods, 5 min; needs the two price files
```

Two hints on speed. Several scripts at once run fastest with one thread each
(`export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). The first call of a function takes some seconds, because Numba
compiles it.

Forecasts of chaotic systems amplify rounding errors. On another processor single trajectories differ after the valid
time, and medians may change in the last digit shown.

## Conventions

- `x(t+h) = x(t) + h W O(x(t), x(t-tau), ...)`: the models learn increments.
- `beta` multiplies an unnormalised Gram matrix. Equal values are not comparable between feature maps.
- Names in the article and in the notebooks: ESP-NGRC-Ch = Hybrid NGRC-Ch, ESP-KARC = Hybrid KARC,
  RC + KAN layer = RCKAN (closed-form training).
- An escape means |u| > 2 in scaled units.

## Data

The stock-index scripts need two files that are not included, because we cannot redistribute the prices. Supply your own, both with
the columns `index,date,close` (dates as YYYY-MM-DD):

- `data/index_prices.csv`: daily closes from the end of 2009 to the end of 2018, index names `S&P500`, `NYSE`, `DJI`, `NASDAQ`,
  `FTSE`, `N225`, `SSE`. Used by `experiments/05_financial_indices.py`, `tutorial/stock_prices.py` and
  `notebooks/NGRC_stock_80_20_prediction.ipynb`.
- `data/sp500_2000_2017.csv`: daily closes from January 2000 to July 2017, index name `S&P500`. Used by `tutorial/stock_prices.py`.

Our prices were obtained from Yahoo Finance (https://finance.yahoo.com).

The errors computed from our files are in `results/finance.json`, `results/persistence.json` and `results/stock_prices.json`.
The figures of the main text can be drawn from them. The price figures of the tutorial need the price files. Nothing here is
investment advice.

## Cite

See [`CITATION.cff`](CITATION.cff). The methods come from

- NGRC: Gauthier, Bollt, Griffith and Barbosa, *Nat. Commun.* **12**, 5564 (2021)
- Chebyshev features: Ratas and Pyragas, *Phys. Rev. E* **109**, 064215 (2024)
- prescribed transverse exponent: Pyragas and Pyragas, *Phys. Lett. A* **592**, 131939 (2026)
- KAN: Liu et al., arXiv:2404.19756; KARC: Huang, Kurths and Tang, arXiv:2606.19984; RCKAN: Li et al. (2025)

## Authors

Himanshu Shekhar, Ram Pravesh Yadav, Sharukh, Hirdesh K. Pharasi, R. K. Brojen Singh, Anirban Chakraborti.

We thank Priyanshu Raj and Parul Shukla for help in preparing the codes for this repository.

## Licence

MIT, see [`LICENSE`](LICENSE).

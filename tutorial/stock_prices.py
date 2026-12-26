"""Stock prices with every method of the article: learn the first part of a series, predict the rest (tutorial appendix, figures fig_t11 to fig_t15).

usage: python stock_prices.py [output folder] [--redraw]         about 5 minutes on two cores

Design, grids of settings and the four NGRC models are those of notebooks/NGRC_stock_80_20_prediction.ipynb; KARC,
reservoir and KAN models are added here.  Prices are not part of the repository: put data/index_prices.csv and
data/sp500_2000_2017.csv (columns index, date, close) in place first, see the main README.  Errors are written to
results/stock_prices.json.  For study only; not investment advice."""
import itertools, json, math, os, pickle, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); DATA = os.path.join(ROOT, "data"); sys.path.insert(0, ROOT)
from ngkan.features import TotalDegree, KARC
from ngkan.models import Regression, delay_matrix
from ngkan.reservoir import Reservoir, _drive
from ngkan.kan import KAN, LastLayer
ORDER = ["S&P500", "NYSE", "DJI", "NASDAQ", "FTSE", "N225", "SSE"]
GROUPS = [["NGRC", "NGRC-Ch", "AS-NGRC-Ch", "ESP-NGRC-Ch"], ["KARC, order 1", "KARC, order 2", "ESP-KARC", "RC"], ["RC + KAN layer", "ESP-RC + KAN layer", "KAN, trained", "ESP-KAN, trained"]]
MODELS = sum(GROUPS, []); DAILY = [m for m in MODELS if m != "AS-NGRC-Ch"]    # ESP-NGRC-Ch is called "Hybrid NGRC-Ch" in the notebook
KS, DEGS = [2, 3, 5, 10], [1, 2, 3, 4]                                      # days in the input window; polynomial degree
BETAS = [1e-6, 1e-4, 1e-2, 1e-1, 1, 10, 100, 1000]                          # ridge parameter
LAMS = [-0.02, -0.05, -0.1, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5]          # transverse exponent per day
MAXF, BOUND, WASH = 600, 50.0, 100                                          # largest dictionary; stop for runaway forecasts; discarded reservoir days

# Other designs of Wang et al. (2021), their Tables 6 and 7: file, index, first day, first test day, last day
DESIGNS = {"S&P 500, 2008-2017": ("sp500_2000_2017.csv", "S&P500", "2000-01-01", "2008-01-02", "2017-07-27"),
           "S&P 500, 2011": ("sp500_2000_2017.csv", "S&P500", "2007-01-03", "2011-01-03", "2011-12-30"),
           "NASDAQ, 2016": ("index_prices.csv", "NASDAQ", "2012-01-01", "2016-01-04", "2016-12-30"),
           "SSE, 2016": ("index_prices.csv", "SSE", "2012-01-01", "2016-01-05", "2016-12-30")}



# ---------------------------------------------------------------- input, models, forecasts
def prepare(price, kind, n_fit):
    """Scaled input and its inverse, from the fitting days only.  kind: "price" or "return" (daily logarithmic return)."""
    if kind == "price":
        lo, hi = price[:n_fit].min(), price[:n_fit].max(); return 2 * (price - lo) / (hi - lo) - 1, (lambda u: (u + 1) / 2 * (hi - lo) + lo)
    r = np.r_[0.0, np.diff(np.log(price))]; sc = np.abs(r[:n_fit]).max(); return r / sc, (lambda u: u * sc)


def settings():
    """(names without and with constraint, configuration) of every dictionary, reservoir or network that is tried."""
    out = []
    for k, d in itertools.product(KS, DEGS):
        if math.comb(k + d, d) <= MAXF: out += [("NGRC", None, dict(type="poly", k=k, degree=d, basis="monomial")), ("NGRC-Ch", "ESP-NGRC-Ch", dict(type="poly", k=k, degree=d, basis="chebyshev"))]
    for k, (basis, m) in itertools.product(KS, (("fourier", 4), ("fourier", 8), ("bspline", 5), ("bspline", 8))):
        out.append(("KARC, order 1", None, dict(type="karc", k=k, order=1, m=m, basis=basis)))
        if math.comb(k * m + 2, 2) <= MAXF: out.append(("KARC, order 2", "ESP-KARC", dict(type="karc", k=k, order=2, m=m, basis=basis)))
    g = np.random.default_rng(1)
    for q in range(16):                                                     # random reservoirs, 10-300 nodes; with a KAN layer 25-100 nodes
        p = dict(type="rc", rho=float(g.uniform(0.2, 1.2)), leak=float(10 ** g.uniform(-1, 0)), sigma=float(10 ** g.uniform(-0.7, 0.6)), bias=0.5, seed=q)
        out += [("RC", None, dict(p, N=(10, 50, 100, 300)[q % 4], G=0)), ("RC + KAN layer", "ESP-RC + KAN layer", dict(p, N=(25, 50, 100)[q % 3], G=5))]
    for k, hidden, seed in itertools.product((2, 5, 10), ([4], [8], [4, 4]), (0, 1)): out.append(("KAN, trained", "ESP-KAN, trained", dict(type="kan", k=k, hidden=hidden, G=5, seed=seed)))
    return out


class Learner:
    """One dictionary, reservoir or network fitted to u[:n]; forecasts for any ridge parameter and exponent."""

    def __init__(self, c, u, n):
        self.c, self.u = c, u[:, None]; U = self.u[:n]; self.rc = c["type"] == "rc"
        if self.rc:
            r = self.R = Reservoir(1, N=c["N"], G=c["G"], rho=c["rho"], leak=c["leak"], sigma=c["sigma"], bias=c["bias"], degree=min(6, c["N"]), seed=c["seed"]).fit(U, 1.0, WASH)
            self.F = r.features(_drive(self.u, np.zeros(r.N), r.idx, r.val, r.Win, r.b, r.leak), self.u)[0]; return      # reads true data only; row t uses days <= t
        k = c["k"]
        if c["type"] == "poly": f = TotalDegree(k, c["degree"], c["basis"])
        elif c["type"] == "karc": f = KARC(k, c["order"], c["m"], c["basis"], 4.0)
        else:
            X, Y = delay_matrix(U, k, 1, 1.0); net = KAN([k] + c["hidden"] + [1], G=c["G"], seed=c["seed"]); net.fit(X, Y / Y.std(), 30, ridge=1e-3); f = LastLayer(net)
        self.R, self.f = Regression(f, U, k, 1, 1.0), f; x = np.zeros((len(u), k))
        for j in range(k): x[j:, j] = u[:len(u) - j]
        self.F = f.matrix(x)

    def weights(self, beta, lam):
        if self.rc: self.M = self.R.solve(beta, lam); self.W = self.M.W
        else: self.M = self.R.model(beta, lam); self.W = self.M.W
        return self

    def daily(self, days):
        """Scaled forecast of each day from the true data up to the day before."""
        return np.clip(self.u[days - 1, 0] + self.F[days - 1] @ self.W[0], -BOUND, BOUND)

    def free(self, first, H):
        """Scaled forecasts of days first ... first+H-1 from the true data before `first`."""
        return self.M.rollout(self.u[None, :first], H, BOUND)[0][0, :, 0]

    def driven(self, first, last):
        """nu(t+1) = nu(t) + W O[nu(t), u(t-1), ..., u(t-k+1)]: the forecast of a day uses true data up to two days before it."""
        a = max(first - 100, self.c["k"]) - self.c["k"] + 1; return np.r_[np.zeros(a), self.M.driven(self.u[a:last + 1, 0], 1, BOUND)[0]]


def rmse(p, a): return float(np.sqrt(np.mean((p - a) ** 2)))
def alive(p, train): return bool(np.all(np.isfinite(p)) and p.min() > train.min() / 4 and p.max() < train.max() * 4)


def forecast(L, mode, days, price, inv, kind):
    """Prices of `days` (consecutive).  Modes: "free" (all days from one start), "daily" (one day ahead), "driven" (two days ahead)."""
    if mode == "daily": v = inv(L.daily(days)); return v if kind == "price" else price[days - 1] * np.exp(np.clip(v, -5, 5))
    if mode == "free": v = inv(L.free(days[0], len(days))); return v if kind == "price" else price[days[0] - 1] * np.exp(np.clip(np.cumsum(v), -5, 5))
    v = inv(L.driven(days[0], days[-1])); return v[days] if kind == "price" else price[days - 2] * np.exp(np.clip(v[days - 1] + v[days], -5, 5))


def learn_predict(price, n_tr, kind):
    """Settings from the last tenth of the training days, refit on all of them, forecast of every later day."""
    n_in = n_tr - int(round(0.1 * n_tr)); val, test = np.arange(n_in, n_tr), np.arange(n_tr, len(price)); u, inv = prepare(price, kind, n_in); best, tried = {}, {}
    with np.errstate(all="ignore"):
        for plain, constrained, c in settings():
            L = Learner(c, u, n_in)
            for beta, lam in itertools.product(BETAS, [None] + (LAMS if constrained else [])):
                L.weights(beta, lam); m = plain if lam is None else constrained
                for key in [(m, "daily"), (m, "free")] + ([("AS-NGRC-Ch", "driven")] if m == "ESP-NGRC-Ch" else []):
                    e = rmse(forecast(L, key[1], val, price, inv, kind), price[val]); tried[key] = tried.get(key, 0) + 1
                    if np.isfinite(e) and e < best.get(key, (np.inf,))[0]: best[key] = (e, c, beta, lam)
        u, inv = prepare(price, kind, n_tr); a = price[test]; rows, P = [], {}

        def add(m, mode, p, **kw): P[m, mode] = p; rows.append(dict(model=m, mode=mode, rmse=rmse(p, a), mape=float(100 * np.mean(np.abs(p - a) / a)), mae=float(np.mean(np.abs(p - a))), r2=1 - rmse(p, a) ** 2 / float(a.var()), diverged=not alive(p, price[:n_tr]), **kw))
        for (m, mode), (e, c, beta, lam) in best.items(): add(m, mode, forecast(Learner(c, u, n_tr).weights(beta, lam), mode, test, price, inv, kind), config=c, beta=beta, lam=lam, rmse_validation=e, tried=tried[m, mode])
    g = np.log(price[n_tr - 1] / price[0]) / (n_tr - 1); n = np.arange(1, len(test) + 1)                                         # references without a model
    add("flat line", "free", np.full(len(test), price[n_tr - 1])); add("training trend", "free", price[n_tr - 1] * np.exp(g * n)); add("persistence", "daily", price[test - 1]); add("persistence", "driven", price[test - 2])
    return rows, P


# ---------------------------------------------------------------- data and runs
def load(file, name, first="", last="9999"):
    import pandas as pd
    q = pd.read_csv(os.path.join(DATA, file)); q["date"] = pd.to_datetime(q["date"]).dt.strftime("%Y-%m-%d"); q = q[(q["index"] == name) & (q["date"] >= first) & (q["date"] <= last)].drop_duplicates("date").sort_values("date")
    return q["date"].to_numpy(str), q["close"].to_numpy(float)


def job(a):
    label, kind = a
    if label in DESIGNS: file, name, first, start, last = DESIGNS[label]; d, p = load(file, name, first, last); n = int(np.searchsorted(d, start))
    else: d, p = load("index_prices.csv", label); n = int(0.8 * len(p))
    rows, P = learn_predict(p, n, kind); print(label, kind, "done", flush=True)
    return a, [dict(data=label, input=kind, n_train=n, n_test=len(p) - n, **r) for r in rows], dict(P, price=p, n=n, dates=d.astype("datetime64[D]"))


def run():
    for f in ("index_prices.csv", "sp500_2000_2017.csv"):
        if not os.path.exists(os.path.join(DATA, f)): sys.exit(f"data/{f} is missing: see the section Data in README.md")
    jobs = [(n, kind) for n in ORDER + list(DESIGNS) for kind in ("price", "return")]
    with ProcessPoolExecutor() as ex: R = list(ex.map(job, jobs))
    rows = [r for _, q, _ in R for r in q]
    with open(os.path.join(ROOT, "results", "stock_prices.json"), "w") as f: json.dump(rows, f, indent=0)
    P = {a: P for a, _, P in R}
    with open(os.path.join(DATA, "stock_forecasts.pkl"), "wb") as f: pickle.dump((rows, P), f)      # local copy, ignored by git because it contains prices
    return rows, P


# ---------------------------------------------------------------- figures
def figures(rows, P, out):
    argv, sys.argv = sys.argv, sys.argv[:1]
    from make_figures import plt, BLUE, ORANGE, AQUA, VIOLET, INK
    import matplotlib.dates as md
    sys.argv = argv; TRUE, LEARN, SHADE = "#a8a8a8", "#7f9f7f", "#FFF6D6"; os.makedirs(out, exist_ok=True)
    COL = {m: (INK, BLUE, VIOLET, ORANGE)[i % 4] for g in GROUPS for i, m in enumerate(g)}
    def finish(fig, name): fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig); print(name)
    def years(x, by): x.xaxis.set_major_locator(md.YearLocator(by)); x.xaxis.set_major_formatter(md.DateFormatter("%Y")); x.tick_params(labelsize=6.5)

    def panel(x, Q, m):
        y, c, d = Q["price"], Q["n"], Q["dates"]; p = Q[m, "driven" if m.startswith("AS") else "free"]; pad = 0.1 * np.ptp(y)
        x.axvspan(d[c], d[-1], color=SHADE, lw=0); x.plot(d[:c], y[:c], color=LEARN, lw=0.6); x.plot(d[c:], y[c:], color=TRUE, lw=1.5); x.plot(d[c:], np.clip(p, y.min() - 9 * pad, y.max() + 9 * pad), color=COL[m], lw=0.9); x.set_ylim(y.min() - pad, y.max() + pad)
        if not alive(p, y[:c]): x.text(0.04, 0.95, "diverged", transform=x.transAxes, color="#B00020", fontsize=7, va="top")

    def legend(fig, y): fig.legend(handles=[plt.Line2D([], [], color=LEARN, lw=1, label="learned"), plt.Line2D([], [], color=TRUE, lw=1.8, label="true price, not shown to the model"), plt.Line2D([], [], color=INK, lw=1.1, label="forecast (coloured lines)")], loc="lower center", bbox_to_anchor=(0.5, y), ncols=3, fontsize=7.5, frameon=False)
    TITLE = {m: m + (" (2 days ahead)" if m.startswith("AS") else "") for m in MODELS}

    for g, name in zip(GROUPS, ("fig_t11_stock_ngrc", "fig_t12_stock_karc", "fig_t13_stock_kan")):                                      # S11-S13
        fig, ax = plt.subplots(7, 4, figsize=(7.1, 7.9), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.12, wspace=0.06))
        for i, n in enumerate(ORDER):
            for j, m in enumerate(g): panel(ax[i, j], P[n, "price"], m); years(ax[i, j], 2)
            ax[i, 0].set_ylabel(n, fontsize=8)
        for j, m in enumerate(g): ax[0, j].set_title(TITLE[m], loc="left", fontsize=8)
        fig.align_ylabels(ax[:, 0]); legend(fig, 0.905); finish(fig, name)

    E = {(r["data"], r["input"], r["model"], r["mode"]): r for r in rows}                                                                # S14
    fig, ax = plt.subplots(7, 2, figsize=(7.1, 8.3), sharex="col", gridspec_kw=dict(hspace=0.16, wspace=0.16))
    for i, n in enumerate(ORDER):
        Q = P[n, "price"]; c, d, a = Q["n"], Q["dates"], Q["price"][Q["n"]:]; m = min(DAILY, key=lambda m: E[n, "price", m, "daily"]["rmse_validation"]); p, q = Q[m, "daily"], Q["persistence", "daily"]; x, z = ax[i]
        x.plot(d[c:], a, color=TRUE, lw=2); x.plot(d[c:], p, color=BLUE, lw=0.7); x.set_ylabel(n, fontsize=8); x.text(0.02, 0.95, m, color=BLUE, transform=x.transAxes, fontsize=7, va="top")
        e, f = 100 * np.abs(p - a) / a, 100 * np.abs(q - a) / a; z.fill_between(d[c:], 0, e, color=BLUE, lw=0.3, step="mid"); z.fill_between(d[c:], 0, -f, color="#8a8a8a", lw=0.3, step="mid"); z.axhline(0, color="white", lw=0.5); z.set_ylim(-6.5, 6.5); z.set_yticks([-5, 0, 5]); z.set_yticklabels(["5%", "0", "5%"])
        z.text(0.02, 0.93, f"{m}, mean {e.mean():.2f}%", transform=z.transAxes, fontsize=6.5, va="top"); z.text(0.02, 0.07, f"no change, mean {f.mean():.2f}%", transform=z.transAxes, fontsize=6.5, color="#555555")
        for w in (x, z): w.tick_params(labelsize=6.5); w.xaxis.set_major_locator(md.MonthLocator((1, 7))); w.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    ax[0, 0].set_title("(a) true price (grey) and forecast from the day before (colour)", loc="left", fontsize=7.5); ax[0, 1].set_title("(b) absolute error: model (up), no change (down)", loc="left", fontsize=7.5); fig.align_ylabels(ax[:, 0]); finish(fig, "fig_t14_stock_daily")

    n = "S&P 500, 2008-2017"; fig, ax = plt.subplots(3, 4, figsize=(7.1, 4.4), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.24, wspace=0.06))      # S15
    for x, m in zip(ax.ravel(), MODELS): panel(x, P[n, "price"], m); years(x, 5); x.set_title(TITLE[m], loc="left", fontsize=8)
    for x in ax[:, 0]: x.set_ylabel("S&P 500", fontsize=8)
    legend(fig, 0.93); finish(fig, "fig_t15_sp500")


if __name__ == "__main__":
    if "--redraw" in sys.argv:                                              # figures only, from the local copy of the last run
        sys.argv.remove("--redraw")
        with open(os.path.join(DATA, "stock_forecasts.pkl"), "rb") as f: result = pickle.load(f)
    else: result = run()
    figures(*result, sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures"))

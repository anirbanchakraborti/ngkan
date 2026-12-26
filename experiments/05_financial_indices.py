"""Seven stock indices, 2010-2018, as an illustrative case study: walk-forward forecasts against econometric references.

Targets over the next H = 1, 5, 20 trading days: cumulative return; mean absolute return; mean squared return.
Windows: rolling (1000 days) and expanding.  All weights are re-estimated every 20 days; GARCH and EGARCH every 60 days.
Settings are chosen on days 751-1000 only.  Test: every later day."""
from common import *
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student
from ngkan.models import ridge_solve
import numba as nb
NAMES = ["S&P500", "NYSE", "DJI", "NASDAQ", "FTSE", "N225", "SSE"]
PUBLISHED = {"S&P500": 23.25, "NYSE": 96.13, "DJI": 225.01, "NASDAQ": 78.09, "FTSE": 54.02, "N225": 229.35, "SSE": 30.76}   # Wang et al. (2021), Table 4


def persistence(D):
    """RMSE (index points) of 'tomorrow = today' on the last 20 % of days."""
    out = []
    for n, pub in PUBLISHED.items():
        q = D[D["index"] == n]; p = q["close"].to_numpy(float); k = int(0.8 * len(p)); e = p[k:] - p[k - 1:-1]
        out.append(dict(index=n, days=len(p), test_days=len(e), first=str(q["date"].iloc[0]), last=str(q["date"].iloc[-1]), rmse_persistence=float(np.sqrt(np.mean(e**2))), mape_persistence=float(100 * np.mean(np.abs(e) / p[k:])), r2_price=float(1 - np.mean(e**2) / p[k:].var()), rmse_published=pub))
    save("persistence", out); print(pd.DataFrame(out).round(3), flush=True)


def dm(d, H):
    """Diebold-Mariano statistic: Newey-West lag max(H - 1, 4 (n/100)^(2/9)), small-sample factor of Harvey, Leybourne and Newbold."""
    n = len(d); L = max(H - 1, int(4 * (n / 100) ** (2 / 9))); e = d - d.mean(); v = e @ e / n
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    if v <= 0: return 0.0, 1.0
    s = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n); return float(s), float(2 * student.sf(abs(s), n - 1))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])); return q


@nb.njit(cache=True)
def garch(r, w, a, b, v0):
    v = np.empty(len(r) + 1); v[0] = v0
    for i in range(len(r)): v[i + 1] = w + a * r[i] ** 2 + b * v[i]
    return v


@nb.njit(cache=True)
def egarch(r, w, a, g, b, v0, cap):
    v = np.empty(len(r) + 1); l = np.log(v0); v[0] = v0
    for i in range(len(r)): z = r[i] / np.sqrt(v[i]); l = w + b * l + a * (abs(z) - 0.7978845608) + g * z; l = min(max(l, -8.0), cap); v[i + 1] = np.exp(l)
    return v


def fit_garch(r, kind):
    """Gaussian quasi-maximum likelihood; returns a function: returns -> one-step variances."""
    v0 = r.var(); nll = lambda v: 0.5 * np.mean(np.log(v[:-1]) + r**2 / v[:-1])
    if kind == "GARCH":
        tr = lambda q: (v0 * np.exp(q[0]) * 0.05, *(lambda e: (0.999 * e[0], 0.999 * e[1]))(np.exp(q[1:]) / (1 + np.exp(q[1:]).sum()))); q0 = [0.0, 0.7, 2.7]; f = garch
    else: cap = np.log((r**2).max()); tr = lambda q: (q[0], q[1], q[2], 0.999 / (1 + np.exp(-q[3])), cap); q0 = [0.0, 0.15, -0.08, 3.0]; f = egarch      # log variance never above the largest squared return seen in the window
    p = tr(minimize(lambda q: nll(f(r, *tr(q), v0)), q0, method="Nelder-Mead", options=dict(maxiter=1500, fatol=1e-8, xatol=1e-5)).x); return p, v0


def path_mean(kind, p, v, H, root):
    """Mean over the next H days of the variance (or of the standard deviation) implied by the model."""
    if kind == "GARCH": w, a, b = p; m = w / (1 - a - b); V = m + (v[:, None] - m) * (a + b) ** np.arange(H)
    else: w, a, g, b, _ = p; m = w / (1 - b); V = np.exp(m + (np.log(v[:, None]) - m) * b ** np.arange(H))
    return (np.sqrt(V) if root else V).mean(1)


def learner(maps, X, y, n0, window, H, refit=20, val=250):
    """Walk-forward ridge regression on feature maps; map and beta chosen once on the last `val` days before n0."""
    n = len(y); out = np.full(n, np.nan)

    def fit(mk, a, b, at, betas):
        """Train on rows a..b-H (targets fully known at day b), forecast rows `at`."""
        i = slice(a, b - H); mu, sd = X[i].mean(0), 3 * X[i].std(0) + 1e-12; Z = lambda q: np.clip((X[q] - mu) / sd, -1, 1); m = y[i].mean(); F = mk().matrix(Z(i)); c = F.mean(0); F = F - c; A = F.T @ F; B = F.T @ (y[i] - m)[:, None]; G = mk().matrix(Z(at)) - c
        return [G @ ridge_solve(A, q, B)[:, 0] + m for q in betas]
    betas = 10.0 ** np.arange(-1, 6); v = slice(n0 - val, n0 - H); best = min((np.mean((f - y[v]) ** 2), j, b) for j, mk in enumerate(maps) for f, b in zip(fit(mk, 0, n0 - val, v, betas), betas))
    for b in range(n0, n, refit): at = slice(b, min(b + refit, n)); out[at] = fit(maps[best[1]], b - window if window else 0, b, at, [best[2]])[0]
    return out


def families(n): return {"NGRC": [lambda m=m: TotalDegree(n, m, "monomial") for m in (2, 3)], "KARC, order 1": [lambda G=G: KARC(n, 1, G, "bspline") for G in (5, 8)], "KARC, order 2": [lambda G=G: KARC(n, 2, G, "bspline") for G in (4, 5)]}


def panel(D):
    """Returns on the union of all trading days; a closed market contributes 0."""
    W = D.pivot(index="date", columns="index", values="close").sort_index()[NAMES]; return (100 * np.log(W.ffill()).diff()).fillna(0.0)


def main():
    if not os.path.exists(os.path.join(ROOT, "data", "index_prices.csv")): sys.exit("data/index_prices.csv is missing: see the section Data in README.md")
    D = pd.read_csv(os.path.join(ROOT, "data", "index_prices.csv")); D["date"] = pd.to_datetime(D["date"]).dt.strftime("%Y-%m-%d"); D = D.drop_duplicates(["index", "date"]).sort_values(["index", "date"]); persistence(D); PN = panel(D); rows, regime = [], []
    for name in NAMES:
        q = D[D["index"] == name]; p = q["close"].to_numpy(float); r = 100 * np.diff(np.log(p)); dates = q["date"].to_numpy()[1:]; a = np.abs(r); K = 21; mean = lambda x, w, T: np.array([x[t - w + 1:t + 1].mean() for t in T])
        cross = PN.loc[dates].to_numpy()                               # all seven markets, value dated the same calendar day or earlier
        for H in (1, 5, 20):
            T = np.arange(K, len(r) - H); fut = lambda x: np.array([x[t + 1:t + 1 + H].mean() for t in T]); n0 = 1000 - K; n = len(T)
            lag = np.stack([r[T - j] for j in range(5)], 1); har = lambda x: np.stack([x[T], mean(x, 5, T), mean(x, 22, T)], 1); xret = np.concatenate([lag, np.stack([cross[T - 1, j] for j in range(7) if NAMES[j] != name], 1)], 1); xvol = np.concatenate([har(a), np.stack([np.abs(cross[T - 1, j]) for j in range(7) if NAMES[j] != name], 1)], 1)
            trail = mean(a, 22, T); high = trail > np.median(trail[:n0])
            for win, W in (("rolling", 900), ("expanding", 0)):
                V = {}
                for kind in ("GARCH", "EGARCH"):                        # variance for day t + 1 from returns up to day t
                    V[kind] = {root: np.full(n, np.nan) for root in (0, 1)}
                    for b in range(n0 - 250, n, 60):
                        t0 = T[b]; i0 = max(0, t0 - W) if W else 0; par, v0 = fit_garch(r[i0:t0], kind); s1 = min(b + 60, n); v = (garch if kind == "GARCH" else egarch)(r[i0:T[s1 - 1] + 1], *par, v0); at = np.arange(b, s1)
                        for root in (0, 1): V[kind][root][at] = path_mean(kind, par, v[T[at] - i0 + 1], H, root)
                for task, y, X, XC in (("return", fut(r), lag, xret), ("absolute return", fut(a), har(a), xvol), ("squared return", fut(r**2), har(r**2), np.concatenate([har(r**2), xvol[:, 3:] ** 2], 1))):
                    F = {}; lin = [lambda: TotalDegree(X.shape[1], 1, "monomial")]
                    F["linear"] = learner(lin, X, y, n0, W, H); hist = np.array([y[max(0, i - (W or i)): max(1, i - H)].mean() for i in range(n)])
                    for m, maps in families(X.shape[1]).items(): F[m] = learner(maps, X, y, n0, W, H)
                    if task != "return":                       # signed returns added: allows an asymmetric response to losses
                        XL = np.concatenate([X, lag[:, :1], mean(r, 5, T)[:, None]], 1); F["linear, signed"] = learner([lambda: TotalDegree(5, 1, "monomial")], XL, y, n0, W, H); F["NGRC, signed"] = learner(families(5)["NGRC"], XL, y, n0, W, H); F["KARC, order 2, signed"] = learner(families(5)["KARC, order 2"], XL, y, n0, W, H)
                    F["linear, 7 markets"] = learner([lambda: TotalDegree(XC.shape[1], 1, "monomial")], XC, y, n0, W, H); F["NGRC, 7 markets"] = learner([lambda: TotalDegree(XC.shape[1], 2, "monomial")], XC, y, n0, W, H)
                    if task != "return":
                        for kind in V:                                 # scale fixed on the 250 days before the test period
                            g = V[kind][int(task == "absolute return")]; c = slice(n0 - 250, n0 - H); F[kind] = g * (y[c] @ g[c]) / (g[c] @ g[c])
                    te = slice(n0, n); yt = y[te]; ref = np.zeros(n)[te] if task == "return" else F["linear"][te]; base = (ref - yt) ** 2; F["historical mean"] = hist
                    for m, f in F.items():
                        e = (f[te] - yt) ** 2; d = base - e; s, pv = (0.0, 1.0) if np.allclose(d, 0) else dm(d, H); hg = high[te]; fl = 0.05 * y[:n0].mean(); ql = lambda z: np.mean(yt / np.maximum(z, fl) + np.log(np.maximum(z, fl)))
                        rows.append(dict(index=name, H=H, window=win, task=task, method=m, rel_rmse=float(np.sqrt(e.mean() / base.mean())), t=s, p=pv, r2=float(1 - e.mean() / np.mean((hist[te] - yt) ** 2)), qlike=float(ql(f[te]) - ql(ref)) if task == "squared return" else None,
                                         rel_calm=float(np.sqrt(e[~hg].mean() / base[~hg].mean())), rel_turbulent=float(np.sqrt(e[hg].mean() / base[hg].mean())), n_test=len(yt)))
        print(name, "done", flush=True)
    R = pd.DataFrame(rows); R["p_holm"] = 1.0
    for _, g in R.groupby(["task", "H", "window"]):
        i = g.index[~((g.task != "return") & (g.method == "linear"))]; R.loc[i, "p_holm"] = holm(R.loc[i, "p"])
    save("finance", R.to_dict("records")); pd.set_option("display.width", 220)
    G = R.groupby(["task", "window", "H", "method"]); Q = G.agg(rel=("rel_rmse", "mean"), best=("rel_rmse", "min"), r2=("r2", "mean"), qlike=("qlike", "mean"), calm=("rel_calm", "mean"), turb=("rel_turbulent", "mean")); Q["better5"] = G.apply(lambda g: int(((g.t > 0) & (g.p < 0.05)).sum())); Q["worse5"] = G.apply(lambda g: int(((g.t < 0) & (g.p < 0.05)).sum())); Q["betterHolm"] = G.apply(lambda g: int(((g.t > 0) & (g.p_holm < 0.05)).sum())); print(Q.round(3).to_string())


if __name__ == "__main__": main()

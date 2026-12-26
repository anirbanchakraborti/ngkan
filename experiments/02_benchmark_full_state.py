"""Benchmark with the FULL state observed: Lorenz-63 and the double scroll (sinh nonlinearity).

Question: how much of a reported advantage survives when the polynomial degree of NGRC is tuned as well?"""
from common import *

CFG = {"lorenz_full": dict(k=2, n_train=[400, 4000], val=20, test=30, gap=1.5, degs=[2, 3, 4, 5, 6]),
       "double_scroll": dict(k=2, n_train=[400, 4000], val=250, test=400, gap=12, degs=[3, 5, 7, 9])}
BETAS = 10.0 ** np.arange(-14, 2, 2.0)
N_VAL, N_TEST, N_SETS = 24, 100, 3


def run(name):
    c = CFG[name]; Sy = S.SYSTEMS[name]; h, odd, k, s = Sy["h"], Sy["odd"], c["k"], 1; n_in = 3 * k; t0 = time.time()
    nv, nt, gap, warm = int(c["val"] / h), int(c["test"] / h), int(c["gap"] / h), 400
    Lv, Lt = N_VAL * gap + warm + nv, N_TEST * gap + warm + nt
    lyap = S.largest_lyapunov(Sy["which"], np.array(Sy["v0"], float), Sy["p"], Sy["dt"], int(Sy["trans"] / Sy["dt"]), 6_000_000)
    out = dict(system=name, title=Sy["title"], h=h, lyap=lyap, runs={}); print(name, "LLE", lyap, flush=True)
    for ntr in c["n_train"]:
        X = S.sample(name, N_SETS * (ntr + Lt) + Lv); sc = Scaler(X[:ntr], odd); U = sc(X)
        trains = [U[i * ntr:(i + 1) * ntr] for i in range(N_SETS)]; a = N_SETS * ntr
        val = segments(U[a:], N_VAL, warm, nv, gap); a += Lv
        tests = [segments(U[a + i * Lt:], N_TEST, warm, nt, gap) for i in range(N_SETS)]
        fixed = 2 if name == "lorenz_full" else 3
        MAPS = {
            f"NGRC (degree {fixed}, literature)": [lambda: TotalDegree(n_in, fixed, "monomial", odd)],
            "NGRC (degree tuned)": [lambda m=m: TotalDegree(n_in, m, "monomial", odd) for m in c["degs"]],
            "NGRC-Ch (degree tuned)": [lambda m=m: TotalDegree(n_in, m, "chebyshev", odd) for m in c["degs"]],
            "KARC-1 (additive)": [lambda: KARC(n_in, 1, 8, "fourier", 4.0, odd), lambda: KARC(n_in, 1, 24, "fourier", 4.0, odd),
                                  lambda: KARC(n_in, 1, 8, "chebyshev", odd=odd), lambda: KARC(n_in, 1, 16, "chebyshev", odd=odd)],
            "KARC (order 2)": [lambda: KARC(n_in, 2, 8, "fourier", 3.0, odd), lambda: KARC(n_in, 2, 8, "fourier", 4.0, odd),
                               lambda: KARC(n_in, 2, 12, "fourier", 4.0, odd), lambda: KARC(n_in, 2, 8, "chebyshev", odd=odd)]}
        best = {}

        def consider(m, model, cfg):
            _, esc, T = score(model, val, warm, nv, h); q = key(esc, T)
            if m not in best or q > best[m][0]: best[m] = (q, cfg)
        for m, maps in MAPS.items():
            for i, mk in enumerate(maps):
                f = mk(); R = Regression(f, trains[0], k, s, h, False)
                for b in BETAS: consider(m, R.model(b), dict(map=i, label=f.label, d=f.d, beta=b))
        g = np.random.default_rng(2)
        for _ in range(8):
            p = dict(rho=float(g.uniform(0.2, 1.2)), leak=float(g.uniform(0.2, 1)), sigma=float(10 ** g.uniform(-1.5, 0.3)), bias=0.5)
            r = Reservoir(3, 1000, odd=odd, seed=0, **p).fit(trains[0], h, wash=50)
            for b in (1e-10, 1e-8, 1e-6): consider("RC (N=1000)", r.solve(b), dict(d=1003, beta=b, label="N=1000", hyp=p))
        res = {}
        for m, (_, q) in best.items():
            T, E, N1 = [], [], []
            for i, (tr, te) in enumerate(zip(trains, tests)):
                M = (Reservoir(3, 1000, odd=odd, seed=100 + i, **q["hyp"]).fit(tr, h, wash=50).solve(q["beta"]) if m.startswith("RC")
                     else Regression(MAPS[m][q["map"]](), tr, k, s, h, False).model(q["beta"]))
                P, esc, t = score(M, te, warm, nt, h); T.append(t); E.append(np.isfinite(esc)); nl = max(1, int(1 / lyap / h))
                N1.append(np.sqrt(np.mean((P[:, :nl] - te[:, warm:warm + nl]) ** 2, axis=(1, 2)) / np.var(te)))
            md, lo, hi = median_ci(np.concatenate(T))
            res[m] = dict(median=md, ci=[lo, hi], median_LT=md * lyap, ci_LT=[lo * lyap, hi * lyap], escaped=float(np.mean(E)), nrmse_1LT=float(np.median(np.concatenate(N1))), **q)
            print(f"{name} n={ntr} {time.time() - t0:5.0f}s {m:34s} {md * lyap:6.2f} LT [{lo * lyap:.2f}, {hi * lyap:.2f}] esc {np.mean(E):.2f} nrmse1 {res[m]['nrmse_1LT']:.1e}  {q['label']} beta={q['beta']:.0e} d={q['d']}", flush=True)
        out["runs"][str(ntr)] = res
    save("full_" + name, out)


if __name__ == "__main__":
    for nme in sys.argv[1:] or CFG: run(nme)

"""Main benchmark, ONE observed variable: twelve methods, the same data, the same number of settings.

Tuning uses three training segments at once, testing three others, so that neither depends on one lucky segment.
Every method gets N_SET = 40 settings drawn from its full grid; constrained methods draw dictionary, beta and lambda jointly.

usage: python 01_benchmark_scalar.py [system ...]"""
from common import *
from ngkan.kan import KAN, LastLayer

BETAS = 10.0 ** np.arange(-12, -2)
CFG = {  # k, s = tau/h; times: training, validation horizon, test horizon, spacing of starts, warm-up; polynomial degrees; lambda grid
    "lorenz_x": dict(k=6, s=15, t_train=300, t_val=150, t_test=200, gap=7, warm=15, degs=[3, 5, 7, 9], lams=[-3, -6, -9, -12, -16, -20]),
    "hr_classical": dict(k=6, s=20, t_train=2000, t_val=600, t_test=1000, gap=110, warm=120, degs=[5, 6, 7, 8], lams=[-0.2, -0.5, -1, -1.5, -2, -3])}
for n in ("hr_magnetic", "hr_bluesky_chaotic", "hr_bluesky"): CFG[n] = dict(CFG["hr_classical"])
CFG["hr_bluesky"].update(t_train=3000, t_val=1000, t_test=1500)
N_SET, N_VAL, N_TEST, N_SEG = 40, 8, 100, 3


def dictionaries(k, odd, degs):
    """Four dictionaries per family."""
    return {"NGRC": [lambda m=m: TotalDegree(k, m, "monomial", odd) for m in degs], "NGRC-Ch": [lambda m=m: TotalDegree(k, m, "chebyshev", odd) for m in degs],
            "KARC-1": [lambda: KARC(k, 1, 12, "fourier", 4.0, odd), lambda: KARC(k, 1, 48, "fourier", 4.0, odd), lambda: KARC(k, 1, 16, "chebyshev", odd=odd),
                       (lambda: KARC(k, 1, 24, "fourier", 3.0, True)) if odd else (lambda: KARC(k, 1, 23, "bspline"))],
            "KARC": [lambda: KARC(k, 2, 8, "fourier", 3.0, odd), lambda: KARC(k, 2, 8, "fourier", 6.0, odd), lambda: KARC(k, 2, 12, "fourier", 4.0, odd), lambda: KARC(k, 3, 4, "chebyshev", odd=odd)]}


def train_kan(U, k, s, h, odd, hidden, G, seed, n=6000, iters=60):
    """Two or three KAN layers, Levenberg-Marquardt on n random training pairs; targets scaled to unit variance."""
    X, Y = delay_matrix(U, k, s, h); g = np.random.default_rng(seed); i = g.choice(len(X), n, replace=False); X, Y = X[i], Y[i] / Y.std()
    if odd: X, Y = np.concatenate([X[: n // 2], -X[: n // 2]]), np.concatenate([Y[: n // 2], -Y[: n // 2]])
    net = KAN([k] + hidden + [1], G=G, seed=seed); hist = net.fit(X, Y, iters); return net, float(np.sqrt(hist[-1]))


def run(name):
    c = CFG[name]; Sy = S.SYSTEMS[name]; h, odd, k, s = Sy["h"], Sy["odd"], c["k"], c["s"]; t0 = time.time(); rng = np.random.default_rng(7)
    ntr, nv, nt, gap, warm = (int(round(x)) for x in (c["t_train"] / h, c["t_val"] / h, c["t_test"] / h, c["gap"] / h, c["warm"] / h)); slow = name.startswith("hr")
    Lv, Lt = N_VAL * gap + warm + nv, N_TEST * gap + warm + nt
    X = S.sample(name, 2 * N_SEG * ntr + N_SEG * (Lv + Lt)); U = Scaler(X[:ntr], odd)(X)
    tune = [U[i * ntr:(i + 1) * ntr] for i in range(N_SEG)]; train = [U[i * ntr:(i + 1) * ntr] for i in range(N_SEG, 2 * N_SEG)]; a = 2 * N_SEG * ntr
    val = [segments(U[a + i * Lv:], N_VAL, warm, nv, gap) for i in range(N_SEG)]; a += N_SEG * Lv
    test = [segments(U[a + i * Lt:], N_TEST, warm, nt, gap) for i in range(N_SEG)]
    log = lambda *m: print(f"[{name} {time.time() - t0:6.0f}s]", *m, flush=True)
    MAPS = dictionaries(k, odd, c["degs"]); trials = {}

    def record(method, cfg, model, i):
        _, esc, T = score(model, val[i], warm, nv, h); trials.setdefault(method, {}).setdefault(json.dumps(cfg, sort_keys=True), []).append((np.isfinite(esc), T))

    def best(method):
        return json.loads(max(trials[method], key=lambda q: key(np.where(np.concatenate([e for e, _ in trials[method][q]]), 0.0, np.inf), np.concatenate([t for _, t in trials[method][q]]))))
    # ---------- tuning: explicit dictionaries ----------
    for fam, maps in MAPS.items():
        joint = [(j, b, l) for j in range(4) for b in BETAS for l in c["lams"]]; pick = [joint[i] for i in rng.choice(len(joint), N_SET, replace=False)]
        for j, mk in enumerate(maps):
            f = mk()
            for i in range(N_SEG):
                R = Regression(f, tune[i], k, s, h)
                for b in BETAS: record(fam, dict(map=j, label=f.label, d=f.d, beta=b), R.model(b), i)
                if fam in ("NGRC-Ch", "KARC"):
                    for jj, b, l in pick:
                        if jj == j: record("ESP-" + fam, dict(map=j, label=f.label, d=f.d, beta=b, lam=l), R.model(b, l), i)
        for m in [fam] + (["ESP-" + fam] if fam in ("NGRC-Ch", "KARC") else []): log(m, best(m))
    # ---------- tuning: reservoirs, 10 random reservoirs x 4 ridge values (or 4 random pairs beta, lambda) ----------
    for m, N, G in (("RC, 1000 nodes", 1000, 0), ("RC, 300 nodes", 300, 0), ("RC + KAN layer", 300, 5)):
        for q in range(10):
            p = dict(N=N, G=G, rho=float(rng.uniform(0.2, 1.2)), leak=float(10 ** (rng.uniform(-2, -0.3) if slow else rng.uniform(-1.3, 0))), sigma=float(10 ** rng.uniform(-0.7, 0.6)), bias=0.5)
            pairs = [(float(10.0 ** rng.integers(-12, -3)), float(rng.choice(c["lams"]))) for _ in range(4)]
            for i in range(N_SEG):
                r = Reservoir(1, odd=odd, seed=q, **p).fit(tune[i], h)
                for b in (1e-11, 1e-9, 1e-7, 1e-5): record(m, dict(p, beta=b, d=len(r.A)), r.solve(b), i)
                if G:
                    for b, l in pairs: record("ESP-RC + KAN layer", dict(p, beta=b, lam=l, d=len(r.A)), r.solve(b, l), i)
        log(m, best(m))
    log("ESP-RC + KAN layer", best("ESP-RC + KAN layer"))
    # ---------- tuning: trained KAN, 4 architectures; last layer re-solved for 10 ridge values (or 10 random pairs) ----------
    ARCH = [dict(hidden=[8], G=8), dict(hidden=[16], G=8), dict(hidden=[8], G=16), dict(hidden=[8, 8], G=8)]
    for A in ARCH:
        pairs = [(float(10.0 ** rng.integers(-10, -1)), float(rng.choice(c["lams"]))) for _ in range(10)]
        for i in range(N_SEG):
            net, e = train_kan(tune[i], k, s, h, odd, seed=i, **A); f = LastLayer(net, odd); R = Regression(f, tune[i], k, s, h)
            for b in BETAS * 100: record("KAN", dict(A, beta=b, d=net.n_par), R.model(b), i)
            for b, l in pairs: record("ESP-KAN", dict(A, beta=b, lam=l, d=net.n_par), R.model(b, l), i)
        log("KAN", A, f"relative training error {e:.1e}")
    log("KAN", best("KAN")); log("ESP-KAN", best("ESP-KAN"))
    # ---------- test: refit on three new training segments, 100 unseen starts each ----------
    truth = np.concatenate([t[:, warm + nt // 4:, 0] for t in test]); clim = Climate(truth[: 2 * N_TEST], s, h, truth[2 * N_TEST:]); LL = S.largest_lyapunov(Sy["which"], np.array(Sy["v0"], float), Sy["p"], Sy["dt"], int(Sy["trans"] / Sy["dt"]), 6_000_000)
    out = dict(system=name, title=Sy["title"], h=h, lyap=LL, horizon=c["t_test"], climate_floor=clim.floor, methods={})
    for m in trials:
        q = best(m); T, E, wrong, tail, show, tm, ts, lam = {0.01: [], 0.05: [], 0.2: []}, [], [], [], None, [], [], []
        for i in range(N_SEG):
            t1 = time.time()
            if "RC, " in m or "RC +" in m:
                M = Reservoir(1, odd=odd, seed=100 + i, **{z: q[z] for z in ("N", "G", "rho", "leak", "sigma", "bias")}).fit(train[i], h).solve(q["beta"], q.get("lam")); le = M.lam_eff
            elif "KAN" in m:
                net, _ = train_kan(train[i], k, s, h, odd, q["hidden"], q["G"], seed=50 + i); R = Regression(LastLayer(net, odd), train[i], k, s, h); M = R.model(q["beta"], q.get("lam")); le = float(M.W[0] @ R.C[:, 0])
            else: R = Regression(MAPS[m.replace("ESP-", "")][q["map"]](), train[i], k, s, h); M = R.model(q["beta"], q.get("lam")); le = float(M.W[0] @ R.C[:, 0])
            tm.append(time.time() - t1); lam.append(le); t1 = time.time(); P, esc, t = score(M, test[i], warm, nt, h); ts.append((time.time() - t1) / (N_TEST * (nt + (warm if "RC" in m and "KARC" not in m and "NGRC" not in m else 0))))
            for th in T: T[th].append(valid_time(P, test[i][:, warm:], h, th))
            ok = ~np.isfinite(esc); E.append(~ok); q3 = P[ok][:, nt // 4:, 0]; tail.append(q3)
            if len(q3): wrong.append(clim(q3)["wrong"])
            if i == 0: j = int(np.argsort(t)[len(t) // 2]); L = int((800 if slow else 25) / h); show = dict(start=j, pred=np.round(P[j, :L, 0], 4), true=np.round(test[i][j, warm:warm + L, 0], 4))
        al = np.concatenate(tail); r = clim(al, single=False); res = {str(th): dict(zip(("median", "lo", "hi"), median_ci(np.concatenate(v))), q1=float(np.percentile(np.concatenate(v), 25)), q3=float(np.percentile(np.concatenate(v), 75))) for th, v in T.items()}
        out["methods"][m] = dict(config=q, T=res, per_segment=[float(np.median(x)) for x in T[0.01]], escaped=float(np.mean(np.concatenate(E))), escaped_per_segment=[float(np.mean(e)) for e in E], wrong=float(sum(wrong) / (N_SEG * N_TEST)),
                                 climate=r, lam_eff=lam, train_time=float(np.median(tm)), step_time=float(np.median(ts)), show=show)
        z = out["methods"][m]; log(f"TEST {m:20s} T = {res['0.01']['median']:7.2f} [{res['0.01']['lo']:.2f}, {res['0.01']['hi']:.2f}] segs {np.round(z['per_segment'], 1)} esc {z['escaped']:.2f} wrong {z['wrong']:.2f} w1 {r['w1']} joint {r['joint']} lam {np.round(lam, 2)} train {z['train_time']:.1f}s step {1e6 * z['step_time']:.1f}us")
        save("benchmark_" + name, out)


if __name__ == "__main__":
    for nme in sys.argv[1:] or CFG: run(nme)

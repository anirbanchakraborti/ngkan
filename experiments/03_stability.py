"""What the transverse-exponent constraint does: scans of lambda, closed-loop Lyapunov spectra, driven forecasts, conditioning."""
from common import *


def lorenz_data(n_test=200, t_test=100):
    Sy = S.SYSTEMS["lorenz_x"]; X = S.sample("lorenz_x", 30000 + n_test * 700 + 100 + int(t_test / 0.01)); U = Scaler(X[:30000], True)(X)
    return U[:30000], segments(U[30000:], n_test, 76, int(t_test / 0.01), 700), U


def scan():
    tr, te, U = lorenz_data(); out = {}; lams = [None, 10, 5, 0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -12, -14, -16, -18, -20, -25, -30]
    for nme, f in (("NGRC-Ch", TotalDegree(6, 7, odd=True)), ("KARC", KARC(6, 2, 12, "fourier", 4.0, True))):
        R = Regression(f, tr, 6, 15, 0.01); beta = 1e-7; rows = []
        for lam in lams:
            M = R.model(beta, lam); P, esc, T = score(M, te, 76, te.shape[1] - 76, 0.01); md, lo, hi = median_ci(T)
            W = M.W[0]; resid = float(np.sqrt(max(0.0, (W @ R.A @ W - 2 * W @ R.B[:, 0]) / R.N + np.mean(delay_y(tr) ** 2))))
            ok = ~np.isfinite(esc); half = P.shape[1] // 2; ref = te[:, 76 + half:, 0].ravel()
            w1 = [wasserstein(P[i, half:, 0], ref) for i in np.where(ok)[0]]                         # climate of every surviving run
            base = [wasserstein(te[i, 76 + half:, 0], ref) for i in range(len(te))]; wrong = float(np.sum(np.array(w1) > np.max(base)) / len(te))
            rows.append(dict(wrong_climate=wrong, w1_median=float(np.median(w1)) if w1 else None, lam=lam, lam_eff=float(W @ R.C), median=md, ci=[lo, hi], q=np.percentile(T, [25, 75]), escaped=float(np.mean(np.isfinite(esc))), resid=resid))
            print(nme, lam, f"Lambda_perp={rows[-1]['lam_eff']:.2f} T_vp={md:.2f} esc={rows[-1]['escaped']:.2f} resid={resid:.2e} wrong climate={wrong:.2f}", flush=True)
        spec = {}
        for lab, lam in (("ridge", None), ("lam=-3", -3), ("lam=-9", -9), ("lam=-20", -20)):
            spec[lab] = R.model(beta, lam).lyapunov(tr[:5000], 100000, q=6); print(nme, lab, "closed-loop exponents", np.round(spec[lab], 3), flush=True)
        rl = Regression(f, tr, 6, 15, 0.01).model(1e-2); spec["ridge, beta=1e-2"] = rl.lyapunov(tr[:5000], 100000, q=6); print("strong ridge", np.round(spec["ridge, beta=1e-2"], 3))
        dr = R.model(beta, -9).driven(U[30000:60000, 0]); u = U[30000:60000, 0]
        out[nme] = dict(d=f.d, scan=rows, spectra=spec, driven_nrmse=[float(np.sqrt(np.mean((dr[j, 5000:] - u[5000:]) ** 2)) / u.std()) for j in range(3)])
        print(nme, "driven NRMSE at tau, 2 tau, 3 tau:", out[nme]["driven_nrmse"])
    save("stability_scan", out)


def delay_y(U): return (U[76:, 0] - U[75:-1, 0]) / 0.01


def cond(F):
    """2-norm condition number, raw and with every column scaled to unit norm."""
    f = lambda M: (lambda v: float(v[0] / max(v[-1], 1e-300)))(np.linalg.svd(M, compute_uv=False))
    return dict(d=F.shape[1], cond=f(F), cond_scaled=f(F / np.linalg.norm(F, axis=0)))


def conditioning():
    """Conditioning of feature matrices: Lorenz delay vectors, and independent uniform inputs for comparison."""
    tr, _, _ = lorenz_data(2, 1); rows = []
    from ngkan.models import delay_matrix
    X, _ = delay_matrix(tr, 6, 15, 0.01)
    Z = np.random.default_rng(0).uniform(-1, 1, X[::3].shape)
    for m in range(1, 7):
        L = [("monomial", TotalDegree(6, m, "monomial")), ("chebyshev", TotalDegree(6, m))]
        if m % 2 == 0: L.append(("fourier-1", KARC(6, 1, m, "fourier", 4.0)))
        for b, f in L:
            for src, Q in (("lorenz", X[::3]), ("uniform", Z)): rows.append(dict(map=b, m=m, data=src, **cond(f.matrix(Q))))
        print(*rows[-4:], sep="\n", flush=True)
    save("conditioning", rows)


def noise():
    """Observation noise on training data and warm-up; every setting re-tuned at every noise level on validation starts."""
    rows = []; h, k, s = 0.01, 6, 15; g = np.random.default_rng(5)
    X = S.sample("lorenz_x", 30000 + 24 * 700 + 7600 + 150 * 700 + 7600); U = Scaler(X[:30000], True)(X)
    P = {"NGRC-Ch": TotalDegree(6, 7, odd=True), "KARC": KARC(6, 2, 12, "fourier", 4.0, True)}; w = 1500
    for sig in (0.0, 1e-4, 1e-3, 1e-2, 3e-2):
        Un = U + sig * U[:30000].std() * g.normal(size=U.shape); tr = Un[:30000]
        cut = lambda V, a, n: segments(V[a:], n, w, 6000, 700)
        a, b = 30000, 30000 + 24 * 700 + 7600; val, valn, te, ten = cut(U, a, 24), cut(Un, a, 24), cut(U, b, 150), cut(Un, b, 150)

        def ev(M, noisy, clean):
            Q, esc = M.rollout(noisy[:, :w], 6000); return esc, valid_time(Q, clean[:, w:], h, 0.05)
        cand = {}
        for nme, f in P.items():
            R = Regression(f, tr, k, s, h)
            for beta in 10.0 ** np.arange(-7, 4):
                cand.setdefault(nme, []).append(R.model(beta))
                for lam in (-5, -10, -20): cand.setdefault("ESP-" + nme, []).append(R.model(beta, lam))
        r = Reservoir(1, 1000, 1.06, 0.17, 1.03, odd=True, seed=0).fit(tr, h)
        import copy
        for beta in 10.0 ** np.arange(-7, 4): cand.setdefault("RC", []).append(copy.copy(r).solve(beta))
        for m, L in cand.items():
            q = [key(*ev(M, valn, val)) for M in L]; esc, T = ev(L[int(max(range(len(L)), key=lambda i: q[i]))], ten, te); md, lo, hi = median_ci(T)
            rows.append(dict(sigma=sig, method=m, median=md, ci=[lo, hi], escaped=float(np.mean(np.isfinite(esc))))); print(sig, m, round(md, 2), round(lo, 2), round(hi, 2), rows[-1]["escaped"], flush=True)
    save("noise", rows)


def transfer(n_sets=10, n_runs=40):
    """Does a setting that is stable for one training segment stay stable for another?  Lorenz, x only."""
    h, k, s, n = 0.01, 6, 15, 20000; X = S.sample("lorenz_x", 30000 * n_sets + n_runs * 700 + 76 + n); U = Scaler(X[:30000], True)(X); te = segments(U[30000 * n_sets:], n_runs, 76, n, 700); rows = []
    ref = te[:, 76 + n // 2:, 0].ravel(); lim = max(wasserstein(te[i, 76 + n // 2:, 0], ref) for i in range(n_runs))
    for nme, f, lams in (("NGRC-Ch, degree 7", TotalDegree(6, 7, odd=True), (-7, -9, -11)), ("NGRC-Ch, degree 9", TotalDegree(6, 9, odd=True), (-7, -9, -11)), ("KARC, order 2, b=12", KARC(6, 2, 12, "fourier", 4.0, True), (-9, -14, -20))):
        for i in range(n_sets):
            R = Regression(f, U[i * 30000:(i + 1) * 30000], k, s, h)
            for lam in lams:
                P, esc, T = score(R.model(1e-7, lam), te, 76, n, h); ok = np.where(~np.isfinite(esc))[0]
                rows.append(dict(model=nme, d=f.d, lam=lam, set=i, median=float(np.median(T)), escaped=float(np.mean(np.isfinite(esc))), wrong_climate=float(sum(wasserstein(P[j, n // 2:, 0], ref) > lim for j in ok) / n_runs)))
        for lam in lams: q = [r for r in rows if r["model"] == nme and r["lam"] == lam]; print(nme, lam, "T_vp", [round(r["median"], 1) for r in q], "escaped", [r["escaped"] for r in q], "wrong climate", [round(r["wrong_climate"], 2) for r in q], flush=True)
    save("transfer", rows)


def neuron(n_sets=3, n_runs=100):
    """Hindmarsh-Rose: gain from the constraint at a fixed and at a tuned ridge parameter."""
    h, k, s, n, w = 0.05, 6, 20, 20000, 101; X = S.sample("hr_classical", 40000 * n_sets + n_runs * 2200 + w + n); U = Scaler(X[:40000], False)(X); te = segments(U[40000 * n_sets:], n_runs, w, n, 2200); rows = []
    for nme, f in (("NGRC-Ch", TotalDegree(6, 8)), ("KARC", KARC(6, 3, 4, "chebyshev"))):
        T = {}
        for i in range(n_sets):
            R = Regression(f, U[i * 40000:(i + 1) * 40000], k, s, h)
            for beta in (1e-9, 1e-8, 1e-7, 1e-6):
                for lam in (None, -0.5, -1, -2): _, esc, t = score(R.model(beta, lam), te, w, n, h); T.setdefault((beta, lam), []).append((t, np.isfinite(esc)))
        for (beta, lam), q in T.items():
            md, lo, hi = median_ci(np.concatenate([a for a, _ in q])); rows.append(dict(model=nme, beta=beta, lam=lam, median=md, ci=[lo, hi], escaped=float(np.mean([b for _, b in q])))); print(rows[-1], flush=True)
    eff = {}                                                             # exponent of the unconstrained fits
    for nme, f in (("NGRC-Ch", TotalDegree(6, 8)), ("KARC", KARC(6, 3, 4, "chebyshev"))):
        R = Regression(f, U[:40000], k, s, h); eff[nme] = {str(b): float(R.weights(b)[0] @ R.C) for b in (1e-9, 1e-8, 1e-7, 1e-6)}
    print("exponent of plain ridge:", eff); save("neuron_constraint", dict(rows=rows, ridge_exponent=eff))


if __name__ == "__main__":
    for f in sys.argv[1:] or ["scan", "conditioning", "noise", "transfer", "neuron"]: globals()[f]()

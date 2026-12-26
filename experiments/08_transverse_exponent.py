"""Prescribed, actual and closed-loop exponents on twelve training segments; delay, sampling and interaction-order tests.

usage: python 08_transverse_exponent.py [exponents] [ridge] [delays] [interaction]"""
from common import *


def split(name, n_seg, ntr, n_runs, gap, warm, n):
    Sy = S.SYSTEMS[name]; X = S.sample(name, n_seg * ntr + n_runs * gap + warm + n); U = Scaler(X[:ntr], Sy["odd"])(X); return [U[i * ntr:(i + 1) * ntr] for i in range(n_seg)], segments(U[n_seg * ntr:], n_runs, warm, n, gap)


def exponents(n_seg=12):
    """(i) lambda = training mean of W O';  (ii) <ln|1 + h W O'|>/h on new data;  (iii) spectrum of the free-running model."""
    rows = []; J = [("lorenz_x", 6, 15, 30000, 700, "NGRC-Ch", TotalDegree(6, 7, odd=True), 1e-7, (None, -3, -6, -9, -12, -16)), ("lorenz_x", 6, 15, 30000, 700, "KARC", KARC(6, 2, 12, "fourier", 4.0, True), 1e-7, (None, -3, -6, -9, -12, -16)),
                    ("hr_classical", 6, 20, 40000, 2200, "NGRC-Ch", TotalDegree(6, 7), 1e-8, (None, -0.5, -1, -2)), ("hr_classical", 6, 20, 40000, 2200, "KARC", KARC(6, 3, 4, "chebyshev"), 1e-8, (None, -0.5, -1, -2))]
    for name, k, s, ntr, gap, m, f, beta, lams in J:
        h = S.SYSTEMS[name]["h"]; w = (k - 1) * s + 1; n = 20000; trains, te = split(name, n_seg, ntr, 40, gap, w, n)
        for i in range(n_seg):
            R = Regression(f, trains[i], k, s, h); probe = trains[(i + 1) % n_seg]
            for lam in lams:
                M = R.model(beta, lam); P, esc, T = score(M, te, w, n, h); ex, mean, a = M.transverse_exponent(probe); u = 1 + h * a
                sp = M.lyapunov(trains[i][:5000], 40000 if name == "lorenz_x" else 120000, q=4)
                rows.append(dict(system=name, method=m, set=i, lam=lam, train_mean=float(M.W[0] @ R.C[:, 0]), test_mean=mean, exact=ex, amin=float(a.min()), amax=float(a.max()), negative=float(np.mean(u < 0)), spectrum=sp, T=float(np.median(T)), escaped=float(np.mean(np.isfinite(esc))), resid=R.residual(M.W)))
        for lam in lams:
            q = [r for r in rows if r["system"] == name and r["method"] == m and r["lam"] == lam]; g = lambda z: np.array([r[z] for r in q], float); sp = np.array([r["spectrum"] for r in q])
            print(name, m, lam, "mean", np.round(g("train_mean").mean(), 2), "exact", np.round([g("exact").min(), g("exact").max()], 2), "range", np.round([g("amin").min(), g("amax").max()], 1), "neg", g("negative").max(), "L1", np.round(np.nanpercentile(sp[:, 0], [0, 50, 100]), 3), "L3", np.round(np.nanpercentile(sp[:, 2], [0, 50, 100]), 3), "finite", int(np.isfinite(sp[:, 0]).sum()), "T", np.round(g("T"), 1), "esc", np.round(g("escaped"), 2), flush=True)
        save("exponents", rows)


def ridge(n_seg=12):
    """Escapes and valid time over twelve training segments against beta, at a fixed prescribed exponent (Lorenz, x only)."""
    rows = []; trains, te = split("lorenz_x", n_seg, 30000, 40, 700, 76, 20000)
    for m, f, lam in (("NGRC-Ch", TotalDegree(6, 7, odd=True), -9), ("KARC", KARC(6, 3, 4, "chebyshev", odd=True), -9)):
        for i in range(n_seg):
            R = Regression(f, trains[i], 6, 15, 0.01)
            for b in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4): M = R.model(b, lam); _, esc, T = score(M, te, 76, 20000, 0.01); sp = M.lyapunov(trains[i][:5000], 40000, q=4); rows.append(dict(method=m, set=i, lam=lam, beta=b, T=float(np.median(T)), escaped=float(np.mean(np.isfinite(esc))), spectrum=sp))
        for b in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4): q = [r for r in rows if r["method"] == m and r["beta"] == b]; print(m, lam, b, "T", np.round([r["T"] for r in q], 1), "esc", np.round([r["escaped"] for r in q], 2), "L3", np.round([r["spectrum"][2] for r in q], 2), flush=True)
    save("ridge_segments", rows)


def delays():
    """Sensitivity to the delay tau, the number of delays k and the sampling step h (Lorenz, x only); tau and h scans hold the rest fixed."""
    rows = []; Sy = S.SYSTEMS["lorenz_x"]; base = dict(k=6, s=15, h=0.01)

    def one(label, k, s, h):
        every = int(round(h / 0.0025)); ntr = int(300 / h); w = (k - 1) * s + 1; n = int(100 / h); gap = int(7 / h); X = S.integrate(S.LORENZ, np.array([1.0, 1, 1]), S.lorenz_par(), 0.0025, every, 2 * ntr + 60 * gap + w + n, int(100 / h))[:, :1]
        U = Scaler(X[:ntr], True)(X); val, te = segments(U[2 * ntr:], 20, w, n, gap), segments(U[2 * ntr + 20 * gap:], 40, w, n, gap)
        for m, f in (("NGRC-Ch", TotalDegree(k, 7 if k < 8 else 5, odd=True)), ("KARC", KARC(k, 2, 8, "fourier", 3.0, True))):
            R = Regression(f, U[:ntr], k, s, h); best = max((key(*score(R.model(b, l), val, w, n, h)[1:]), b, l) for b in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4) for l in (-3, -6, -9, -14)); P, esc, T = score(R.model(best[1], best[2]), te, w, n, h)
            C = np.abs(np.corrcoef(np.stack([U[(k - 1 - j) * s: ntr - j * s, 0] for j in range(k)]))); md = median_ci(T)
            rows.append(dict(scan=label, k=k, tau=s * h, h=h, method=m, d=f.d, beta=best[1], lam=best[2], T=md, escaped=float(np.mean(np.isfinite(esc))), max_corr=float(C[0, 1]))); print(rows[-1], flush=True)
    for s in (2, 4, 7, 10, 15, 20, 30, 45): one("tau", 6, s, 0.01)
    for k in (2, 3, 4, 5, 6, 8): one("k", k, 15, 0.01)
    for h, s in ((0.005, 30), (0.01, 15), (0.025, 6), (0.05, 3)): one("h", 6, s, h)
    save("delays", rows)


def interaction():
    """How much of the increment needs products of 1, 2, 3, ... different delays?  Held-out error of the best model of each order,
    with the interactions limited but the univariate resolution generous; the same systems with their full state observed."""
    rows = []
    for name in ("lorenz_x", "hr_classical", "hr_magnetic", "hr_bluesky_chaotic", "lorenz_full"):
        Sy = S.SYSTEMS[name]; k, s = (1, 1) if name == "lorenz_full" else (4, 15 if name == "lorenz_x" else 20); X = S.sample(name, 60000); U = Scaler(X[:40000], Sy["odd"])(X)
        A, Ya = delay_matrix(U[:40000], k, s, Sy["h"]); B, Yb = delay_matrix(U[40000:], k, s, Sy["h"]); n = A.shape[1]; A, Ya, B, Yb = A[::4], Ya[::4], B[::2], Yb[::2]
        for O in range(1, n + 1):
            e = []
            for m in (6, 10, 16) if O == 1 else (4, 6, 10) if O == 2 else (4, 6) if O == 3 else (4, 5):
                f = KARC(n, O, m, "chebyshev"); F, G = f.matrix(A), f.matrix(B); H, Q = F.T @ F, F.T @ Ya
                from ngkan.models import ridge_solve
                e += [np.sqrt(np.mean((G @ ridge_solve(H, b, Q) - Yb) ** 2, 0) / np.var(Yb, 0)) for b in (1e-8, 1e-6, 1e-4)]
            rows.append(dict(system=name, order=O, error=np.min(e, 0))); print(name, O, np.min(e, 0), flush=True)
        # dependence between the inputs: variance of each delay coordinate explained by the others
        R = []
        for i in range(n):
            f = KARC(n - 1, 2, 6, "chebyshev"); Z, V = np.delete(A, i, 1), np.delete(B, i, 1); F, G = f.matrix(Z), f.matrix(V); w = np.linalg.solve(F.T @ F + 1e-6 * np.eye(f.d), F.T @ A[:, i]); R.append(float(1 - np.mean((G @ w - B[:, i]) ** 2) / B[:, i].var()))
        rows.append(dict(system=name, order=0, explained_by_others=R)); print(name, "variance of each input explained by the others", np.round(R, 4), flush=True)
    save("interaction", rows)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["exponents", "ridge", "delays", "interaction"]: globals()[a]()

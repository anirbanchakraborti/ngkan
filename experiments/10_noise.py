"""Observation noise on Lorenz, x only: white Gaussian, white Student-t (3 degrees of freedom) and coloured (AR(1), correlation time 0.1).
Noise is added to training data and to the warm-up; 'clean start' uses a noise-free warm-up.  Error is measured against the
noise-free truth.  Every setting is chosen again at every noise level, on noisy validation starts.  T_0.05: threshold 5 %."""
from common import *
from scipy.signal import lfilter


def noise(kind, shape, g, h):
    if kind == "gaussian": return g.normal(size=shape)
    if kind == "student": return g.standard_t(3, shape) / np.sqrt(3)
    a = np.exp(-h / 0.1); return lfilter([np.sqrt(1 - a * a)], [1, -a], g.normal(size=shape), axis=0)


def main():
    rows = []; h, k, s, w, n, gap, nv, nt = 0.01, 6, 15, 1500, 3500, 700, 20, 100; ntr = 30000; X = S.sample("lorenz_x", 3 * ntr + (nv + nt) * gap + 2 * (w + n)); U = Scaler(X[:ntr], True)(X); sd = U[:ntr].std(); g = np.random.default_rng(5)
    P = {"NGRC-Ch": TotalDegree(6, 7, odd=True), "KARC": KARC(6, 3, 4, "chebyshev", odd=True)}; a, b = 3 * ntr, 3 * ntr + nv * gap + w + n; betas = 10.0 ** np.arange(-7, 4)
    for kind, levels in (("gaussian", (0, 1e-4, 1e-3, 1e-2, 3e-2)), ("student", (1e-3, 1e-2)), ("coloured", (1e-3, 1e-2))):
        for sig in levels:
            Un = U + sig * sd * noise(kind, U.shape, g, h); V, Vn, T, Tn = segments(U[a:], nv, w, n, gap), segments(Un[a:], nv, w, n, gap), segments(U[b:], nt, w, n, gap), segments(Un[b:], nt, w, n, gap)
            ev = lambda M, noisy, clean: (lambda Q: (Q[1], valid_time(Q[0], clean[:, w:], h, 0.05)))(M.rollout(noisy[:, :w], n)); C = {}
            for m, f in P.items():
                R = Regression(f, Un[:ntr], k, s, h)
                for q in betas:
                    C.setdefault(m, []).append((R.model(q), q, None))
                    for l in (-5, -10, -20): C.setdefault("ESP-" + m, []).append((R.model(q, l), q, l))
            import copy; r = Reservoir(1, 1000, 1.01, 0.36, 1.24, 0.5, odd=True, seed=0).fit(Un[:ntr], h)
            for q in betas: C.setdefault("RC, 1000 nodes", []).append((copy.copy(r).solve(q), q, None))
            for m, L in C.items():
                j = max(range(len(L)), key=lambda i: key(*ev(L[i][0], Vn, V)))
                for start, Z in (("noisy", Tn), ("clean", T)): esc, t = ev(L[j][0], Z, T); rows.append(dict(kind=kind, sigma=sig, method=m, start=start, beta=L[j][1], lam=L[j][2], T=median_ci(t), escaped=float(np.mean(np.isfinite(esc))))); print(*[rows[-1][q] for q in ("kind", "sigma", "method", "start", "beta", "lam", "T", "escaped")], flush=True)
            save("noise", rows)


if __name__ == "__main__": main()

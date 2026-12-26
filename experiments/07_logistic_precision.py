"""Logistic map: what limits the forecast when the model class contains the exact rule?

T_vp should follow ln(theta/eps0)/Lambda, where eps0 is the one-step error of the fitted map."""
from common import *


def main(r=3.9, n_runs=300):
    x = S.logistic(0.2, r, 400000); lam = float(np.mean(np.log(np.abs(r * (1 - 2 * x))))); g = np.random.default_rng(0); rows = []
    U = Scaler(x[:2000, None], False)(x[:2000 + n_runs * 60 + 500, None])
    te = segments(U[2000:], n_runs, 3, 200, 60)
    cases = [("NGRC-Ch, degree 2", lambda: TotalDegree(1, 2)), ("NGRC-Ch, degree 8", lambda: TotalDegree(1, 8)), ("KARC, Fourier m=8", lambda: KARC(1, 1, 8, "fourier", 4.0)), ("KARC, Fourier m=16", lambda: KARC(1, 1, 16, "fourier", 4.0)), ("KARC, B-spline m=23", lambda: KARC(1, 1, 23, "bspline"))]
    for sig in [0] + list(10.0 ** np.arange(-14, -1)):
        for nme, mk in cases:
            tr = U[:2000] + sig * g.normal(size=(2000, 1)); f = mk(); F = f.matrix(tr[:-1]); y = tr[1:] - tr[:-1]
            W = np.linalg.lstsq(F, y, rcond=1e-15)[0].T                       # SVD solution, no ridge
            from ngkan.models import Model
            M = Model(f, W, 1, 1, 1.0); z = U[2000:12000]; e1 = float(np.sqrt(np.mean((z[:-1] + f.matrix(z[:-1]) @ W.T - z[1:]) ** 2)))
            P, esc = M.rollout(te[:, :3], 200); T = valid_time(P, te[:, 3:], 1.0); md, lo, hi = median_ci(T)
            rows.append(dict(sigma=float(sig), model=nme, eps0=e1, median=md, ci=[lo, hi], escaped=float(np.mean(np.isfinite(esc)))))
            if sig in (0, 1e-8) or sig > 5e-3: print(rows[-1], flush=True)
    save("logistic", dict(lyap=lam, rows=rows))


if __name__ == "__main__": main()

"""Ikeda map: additive, polynomial, product and compositional (KAN) models of a map with no sparse polynomial form."""
from common import *
from ngkan.kan import KAN2


def lyap_map(F, x0, n=20000, e=1e-7):
    x = np.array(x0, float); y = x + [e, 0]; s = 0.0
    for i in range(n):
        X = F(np.stack([x, y])); x = X[0]; d = X[1] - X[0]; r = np.hypot(*d)
        if not np.isfinite(r) or np.abs(x).max() > 3: return np.nan
        s += np.log(r / e); y = x + d * e / r
    return s / n


def orbit(F, x0, n):
    x = np.array(x0, float)[None]; out = np.empty((n, 2))
    for i in range(n):
        x = F(x)
        if not np.abs(x).max() < 3: return None
        out[i] = x[0]
    return out


def hist2(A, r=((-1.1, 1.1), (-1.1, 1.1))): return np.histogram2d(A[:, 0], A[:, 1], 60, range=r)[0] / len(A)


def main(seeds=5, ntr=4000):
    X = S.ikeda((0.1, 0.1), 0.9, ntr * seeds + 24000 + 60000); sc = Scaler(X[:ntr], False); U = sc(X); test = U[ntr * seeds:ntr * seeds + 20001]; ref = U[-60001:]; P0 = hist2(ref[:30000]); floor = 0.5 * np.abs(P0 - hist2(ref[30000:])).sum()
    true = lambda Z: sc(np.array([S.ikeda(tuple(v), 0.9, 2, 0)[1] for v in Z * sc.w + sc.c])); L0 = lyap_map(true, U[0], 20000); print("true exponent", L0, "TV floor", floor)
    rows = []; keep = {}

    def record(name, npar, F, seed):
        rm = float(np.sqrt(np.mean((F(test[:-1]) - test[1:]) ** 2))); o = orbit(F, test[0], 30000)
        rows.append(dict(model=name, params=npar, seed=seed, rmse=rm, lyap=None if o is None else lyap_map(F, test[0]), tv=None if o is None else float(0.5 * np.abs(hist2(o) - P0).sum())))
        if seed == 0: print(rows[-1], flush=True); keep[name] = None if o is None else o[:12000] * sc.w + sc.c
    for sd in range(seeds):
        tr = U[sd * ntr:(sd + 1) * ntr]; x, y = tr[:-1], tr[1:]; cut = int(0.8 * len(x))
        def ridge(f):
            A, B = f.matrix(x[:cut]), f.matrix(x[cut:]); best = min((np.mean((B @ np.linalg.solve(A.T @ A + b * np.eye(f.d), A.T @ y[:cut]) - y[cut:]) ** 2), b) for b in 10.0 ** np.arange(-12, 1))
            F = f.matrix(x); W = np.linalg.solve(F.T @ F + best[1] * np.eye(f.d), F.T @ y); return lambda Z: f.matrix(np.atleast_2d(Z)) @ W
        for m in (3, 6, 9, 12, 16, 20): f = TotalDegree(2, m); record(f"NGRC-Ch degree {m}", 2 * f.d, ridge(f), sd)
        for m in (8, 16, 32): f = KARC(2, 1, m, "fourier", 4.0); record(f"KARC order 1, Fourier {m}", 2 * f.d, ridge(f), sd)
        for m in (8, 12, 16, 20): f = KARC(2, 2, m, "fourier", 4.0); record(f"KARC order 2, Fourier {m}", 2 * f.d, ridge(f), sd)
        cand = []
        for r in range(3):
            K = KAN2(2, 6, 2, G=6, seed=100 * sd + r); K.fit(x[:cut], y[:cut], 60)
            for G in (6, 10, 16):
                if G > 6: K.refine(G, x); K.fit(x[:cut], y[:cut], 60)
                import copy; cand.append((G, float(np.mean((K(x[cut:]) - y[cut:]) ** 2)), copy.deepcopy(K)))
        for G in (6, 10, 16):
            K = min((c for c in cand if c[0] == G), key=lambda c: c[1])[2]; record(f"KAN [2,6,2], G={G}", K.n_par, lambda Z, K=K: K(np.atleast_2d(Z)), sd)
            if sd == 0 and G == 16:
                t = np.linspace(-1, 1, 200)[:, None]; edges = np.einsum("nip,qip->nqi", K.L1.basis(np.repeat(t, 2, 1))[0], K.L1.C)
    save("ikeda", dict(rows=rows, true_lyap=L0, tv_floor=floor, orbits={k: v for k, v in keep.items() if k in ("NGRC-Ch degree 6", "KARC order 1, Fourier 32", "KARC order 2, Fourier 16", "KAN [2,6,2], G=16")}, truth=X[-12000:], edges=edges))


if __name__ == "__main__": main()

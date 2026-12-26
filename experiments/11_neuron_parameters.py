"""Hindmarsh-Rose: numerical convergence of the largest Lyapunov exponent, and the forecast comparison at several parameter sets."""
from common import *
SETS = {"classical, I = 3.25": dict(), "classical, I = 3.0": dict(I=3.0), "classical, I = 3.3": dict(I=3.3), "s = 4.2": dict(s=4.2), "r = 0.008": dict(r=0.008), "magnetic, k1 = 0.4": dict(k1=0.4), "magnetic, k1 = 0.2": dict(k1=0.2), "magnetic, I = 3.5, k1 = 1": dict(I=3.5, k1=1.0),
        "blue-sky, r = 0.0078, eta = 0.079": dict(c=-3.0, x0=-1.4, r=0.0078, I=5.0, eta=0.079), "blue-sky, r = 0.002, eta = 0.0083": dict(c=-3.0, x0=-1.4, r=0.002, I=5.0, eta=0.0083)}


def convergence():
    rows = []
    for lab in SETS:
        p = S.hr_par(**SETS[lab]); L = lambda dt, T, v0, trans=5000: S.largest_lyapunov(S.HR, np.array(v0, float), p, dt, int(trans / dt), int(T / dt), int(0.5 / dt)); v = [0.1, 0, 0, 0]; V = [[-1.6, -10, 2, 0], v, [1, 1, 1, 0], [-1, -5, 1, 0], [0.5, -2, 3, 0.5]]
        r = dict(set=lab, dt={str(d): L(d, 60000, v) for d in (0.02, 0.01, 0.005)}, length={str(T): L(0.01, T, v) for T in (5000, 20000, 60000, 200000)}, starts=[L(0.01, 60000, u) for u in V])
        x = S.integrate(S.HR, np.array(v, float), p, 0.01, 5, 400000, 100000)[:, 0]; from ngkan.metrics import spike_intervals; I = spike_intervals(x[None], 0.05); r.update(mean_isi=float(I.mean()), cv_isi=float(I.std() / I.mean())); rows.append(r); print(r, flush=True)
    save("neuron_lyapunov", rows)


def benchmark():
    h, k, s, ntr, n, gap, w = 0.05, 6, 20, 40000, 20000, 2200, 2400; rows = []; ly = {r["set"]: r["length"]["200000"] for r in load("neuron_lyapunov")}
    for lab, q in SETS.items():
        X = S.integrate(S.HR, np.array([0.1, 0, 0, 0]), S.hr_par(**q), 0.01, 5, 2 * ntr + 70 * gap + 2 * (n + w), 100000)[:, :1]; U = Scaler(X[:ntr], False)(X); V, T = segments(U[2 * ntr:], 10, w, n, gap), segments(U[2 * ntr + 10 * gap + n + w:], 60, w, n, gap); C = {}
        for m, f in (("NGRC-Ch", TotalDegree(6, 7)), ("KARC", KARC(6, 3, 4, "chebyshev")), ("NGRC", TotalDegree(6, 5, "monomial"))):
            R = Regression(f, U[:ntr], k, s, h)
            for b in (1e-11, 1e-10, 1e-9, 1e-8, 1e-7):
                C.setdefault(m, []).append((R.model(b), b, None))
                if m != "NGRC":
                    for l in (-0.5, -1, -2): C.setdefault("ESP-" + m, []).append((R.model(b, l), b, l))
        for m, L in C.items():
            j = max(range(len(L)), key=lambda i: key(*score(L[i][0], V, w, n, h)[1:])); _, esc, t = score(L[j][0], T, w, n, h); md = median_ci(t); lam = ly[lab] if ly[lab] > 1e-3 else None
            rows.append(dict(set=lab, lyap=lam, method=m, beta=L[j][1], lam=L[j][2], T=md, T_LT=[z * lam for z in md] if lam else None, escaped=float(np.mean(np.isfinite(esc))))); print(rows[-1], flush=True)
        save("neuron_parameters", rows)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["convergence", "benchmark"]: globals()[a]()

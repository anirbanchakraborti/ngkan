"""Spatiotemporal chaos: Lorenz-96 and Kuramoto-Sivashinsky, full state observed.

Local models share one set of weights over all sites (translation invariance); inputs are the 2r + 1 nearest sites.
usage: python 09_spatiotemporal.py [lorenz96] [ks] [dimension]"""
from common import *
import numba as nb
from ngkan.models import ridge_solve


@nb.njit(cache=True)
def l96(x0, F, dt, every, n, skip):
    N = len(x0); x = x0.copy(); out = np.empty((n, N)); k = np.empty((4, N)); w = np.empty(N)
    for i in range(-skip, n):
        if i >= 0: out[i] = x
        for _ in range(every):
            for s in range(4):
                c = 0.0 if s == 0 else (dt if s == 3 else dt / 2)
                for j in range(N): w[j] = x[j] + c * k[s - 1, j] if s else x[j]
                for j in range(N): k[s, j] = (w[(j + 1) % N] - w[j - 2]) * w[j - 1] - w[j] + F
            for j in range(N): x[j] += dt / 6 * (k[0, j] + 2 * k[1, j] + 2 * k[2, j] + k[3, j])
    return out


def ks(u0, L, h, every, n, skip):
    """ETDRK4 (Kassam and Trefethen 2005); h is the integration step."""
    N = len(u0); q = 2 * np.pi / L * np.fft.rfftfreq(N, 1 / N); Lk = q**2 - q**4; E, E2 = np.exp(h * Lk), np.exp(h * Lk / 2)
    r = np.exp(1j * np.pi * (np.arange(1, 33) - 0.5) / 32); z = h * Lk[:, None] + r; Q = h * np.real(np.mean((np.exp(z / 2) - 1) / z, 1))
    f1 = h * np.real(np.mean((-4 - z + np.exp(z) * (4 - 3 * z + z**2)) / z**3, 1)); f2 = h * np.real(np.mean((2 + z + np.exp(z) * (z - 2)) / z**3, 1)); f3 = h * np.real(np.mean((-4 - 3 * z - z**2 + np.exp(z) * (4 - z)) / z**3, 1))
    g = -0.5j * q; g[-1] = 0; NL = lambda v: g * np.fft.rfft(np.fft.irfft(v, N) ** 2); v = np.fft.rfft(u0); out = np.empty((n, N))
    for i in range(-skip, n):
        if i >= 0: out[i] = np.fft.irfft(v, N)
        for _ in range(every):
            Nv = NL(v); a = E2 * v + Q * Nv; Na = NL(a); b = E2 * v + Q * Na; Nb = NL(b); c = E2 * a + Q * (2 * Nb - Nv); v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + NL(c) * f3
    return out


def data(system, N, n, seed=0):
    g = np.random.default_rng(seed)
    if system == "lorenz96": return l96(8 + 0.01 * g.normal(size=N), 8.0, 0.01, 1, n, 5000), 0.01
    return ks(0.1 * g.normal(size=N), N * 22 / 32, 0.125, 2, n, 4000), 0.25


def lyap(system, N, T):
    """Largest Lyapunov exponent from renormalised twin trajectories."""
    h = data(system, N, 1)[1]; step = 20; x = data(system, N, 1)[0][0]; g = np.random.default_rng(1); y = x + 1e-7 * g.normal(size=N); e = np.linalg.norm(y - x); s = 0; n = int(T / (h * step))
    adv = (lambda v: l96(v, 8.0, 0.01, step, 2, 0)[1]) if system == "lorenz96" else (lambda v: ks(v, N * 22 / 32, 0.125, 2 * step, 2, 0)[1])
    for i in range(n):
        x, y = adv(x), adv(y); d = np.linalg.norm(y - x)
        if i >= n // 10: s += np.log(d / e)
        y = x + (y - x) * e / d
    return s / ((n - n // 10) * step * h)


class Local:
    """One regression shared by all sites.  X rows: site i at 2r + 1 neighbours and k delays."""

    def __init__(self, fmap, r, k, h, direct=False): self.f, self.r, self.k, self.h, self.a = fmap, r, k, (1.0 if direct else h), (0.0 if direct else 1.0)      # direct: the state itself is the target

    def inputs(self, H):
        """H (k, runs, N), newest first -> (runs * N, (2r + 1) k)"""
        return np.stack([np.roll(H[j], -o, axis=-1).ravel() for j in range(self.k) for o in range(-self.r, self.r + 1)], 1)

    def fit(self, U, stride=1):
        d = self.f.d; self.A, self.b = np.zeros((d, d)), np.zeros((d, 1)); t = np.arange(self.k - 1, len(U) - 1, stride)
        for c in np.array_split(t, max(1, len(t) * U.shape[1] // 20000)):
            F = self.f.matrix(self.inputs(np.stack([U[c - j] for j in range(self.k)]))); self.A += F.T @ F; self.b += F.T @ ((U[c + 1] - self.a * U[c]) / self.h).reshape(-1, 1)
        return self

    def solve(self, beta): self.w = ridge_solve(self.A, beta, self.b)[:, 0]; return self

    def rollout(self, U0, n):
        """U0 (runs, >= k, N) -> (runs, n, N)"""
        H = [U0[:, -1 - j].copy() for j in range(self.k)]; out = np.empty((len(U0), n, U0.shape[2]))
        for i in range(n):
            new = np.clip(self.a * H[0] + self.h * (self.f.matrix(self.inputs(np.stack(H))) @ self.w).reshape(H[0].shape), -3, 3); out[:, i] = new; H = [new] + H[:-1]
        return out


@nb.njit(cache=True, parallel=True, fastmath=True)
def _res(R, X, idx, val, Win, b, leak):
    S, N = R.shape; Q = np.empty_like(R)
    for s in nb.prange(S):
        for i in range(N):
            a = b[i]
            for j in range(len(idx)): a += val[j, i] * R[s, idx[j, i]]
            for c in range(X.shape[1]): a += Win[i, c] * X[s, c]
            Q[s, i] = (1 - leak) * R[s, i] + leak * np.tanh(a)
    return Q


class LocalRC:
    """Parallel reservoirs (Pathak et al. 2018) with one shared reservoir and one shared readout; squared states included."""

    def __init__(self, r, h, N=500, rho=0.6, leak=1.0, sigma=0.5, seed=0):
        R = Reservoir(2 * r + 1, N, rho, leak, sigma, 0.5, seed=seed); self.p = (R.idx, R.val, R.Win, R.b, leak); self.r, self.h, self.N = r, h, N

    def nb(self, u): return np.stack([np.roll(u, -o, axis=-1).ravel() for o in range(-self.r, self.r + 1)], 1)

    def feat(self, R, X): Q = R.copy(); Q[:, ::2] **= 2; return np.concatenate([Q, X, np.ones((len(R), 1))], 1)

    def fit(self, U, wash=200, stride=4):
        R = np.zeros((U.shape[1], self.N)); d = self.N + 2 * self.r + 2; self.A, self.b = np.zeros((d, d)), np.zeros((d, 1)); Fs, Y = [], []
        for i in range(len(U) - 1):
            X = self.nb(U[i]); R = _res(R, X, *self.p)
            if i >= wash and i % stride == 0: Fs.append(self.feat(R, X)); Y.append((U[i + 1] - U[i]) / self.h)
            if len(Fs) * len(R) > 20000 or i == len(U) - 2:
                F = np.concatenate(Fs); self.A += F.T @ F; self.b += F.T @ np.concatenate(Y)[:, None]; Fs, Y = [], []
        return self

    solve = Local.solve

    def rollout(self, U0, n):
        R = np.zeros((U0.shape[0] * U0.shape[2], self.N)); out = np.empty((len(U0), n, U0.shape[2]))
        for i in range(U0.shape[1]): R = _res(R, self.nb(U0[:, i]), *self.p)
        u = U0[:, -1]
        for i in range(n):
            u = np.clip(u + self.h * (self.feat(R, self.nb(u)) @ self.w).reshape(u.shape), -3, 3); out[:, i] = u; R = _res(R, self.nb(u), *self.p)
        return out


CFG = {"lorenz96": dict(N=40, train=10000, stride=5, n=1000, gap=300, warm=100, r=2, k=1), "ks": dict(N=32, train=20000, stride=4, n=1200, gap=200, warm=100, r=4, k=2)}


def accuracy(system, N, maps, n_val=8, n_test=40, rc=True, show=False, train=None):
    c = CFG[system]; ntr = train or c["train"]; m = (n_val + n_test) * c["gap"] + c["n"] + c["warm"]; X, h = data(system, N, ntr + m + c["n"]); s = np.abs(X[:ntr]).max() / 0.98; U = X / s
    LL = lyap(system, N, 200 if system == "lorenz96" else 4000); V = segments(U[ntr:], n_val, c["warm"], c["n"], c["gap"]); T = segments(U[ntr + n_val * c["gap"] + c["n"]:], n_test, c["warm"], c["n"], c["gap"]); sd = U[:ntr].std(); out = []

    def vt(M, seg):
        P = M.rollout(seg[:, :c["warm"]], c["n"]); e = np.sqrt(np.mean((P - seg[:, c["warm"]:]) ** 2, 2)) / sd
        return P, {t: np.where((e > t).any(1), ((e > t).argmax(1) + 1) * h, c["n"] * h) * LL for t in (0.1, 0.4)}, float(np.mean(np.abs(P).max((1, 2)) >= 3))
    C = [(lab, Local(f, r, k, h, dr).fit(U[:ntr], c["stride"]), f.d, 10.0 ** np.arange(-9, 3), dict(r=r, k=k, direct=dr)) for lab, f, r, k, dr in maps]
    if rc:
        for i, (rho, leak, sig) in enumerate(((0.6, 1.0, 0.5), (0.9, 0.5, 0.5), (0.4, 1.0, 1.0), (0.6, 0.3, 1.0))): C.append(("RC, parallel, 500 nodes", LocalRC(4 if system == "ks" else 2, h, 500, rho, leak, sig, i).fit(U[:ntr]), 510, 10.0 ** np.arange(-7, 1, 2), dict(rho=rho, leak=leak, sigma=sig)))
    best = {}
    for lab, M, d, B, z in C:
        for b in B:
            q = np.median(vt(M.solve(b), V)[1][0.4])
            if lab not in best or q > best[lab][0]: best[lab] = (q, M, b, d, z)
    for lab, (_, M, b, d, z) in best.items():
        t0 = time.time(); M.solve(b); P, t, esc = vt(M, T); cost = (time.time() - t0) / (c['n'] * n_test); md = {str(q): median_ci(v) for q, v in t.items()}; j = int(np.argsort(t[0.4])[n_test // 2]); row = dict(system=system, N=N, lyap=LL, method=lab, d=d, beta=b, T=md, escaped=esc, config=z, t_step=cost)
        if show: row["show"] = dict(pred=np.round(P[j, ::4], 3), true=np.round(T[j, c["warm"]::4], 3), dt=4 * h, scale=s)
        out.append(row); print(system, N, f"{lab:28s} d={d:5d} beta={b:.0e} T(0.1)={md['0.1'][0]:.2f} T(0.4)={md['0.4'][0]:.2f} {np.round(md['0.4'][1:], 2)} esc={esc:.2f} {z}", flush=True)
    return out


def local_maps(system):
    """Every family is tuned over stencil half-width r, delays k and target (state or increment)."""
    P, C = lambda n, q: TotalDegree(n, q, "monomial"), lambda n, R, m: KARC(n, R, m, "chebyshev"); O = []; ks_ = system == "ks"
    for r, k in (((4, 1), (6, 1), (4, 2), (6, 2)) if ks_ else ((2, 1), (3, 1), (2, 2), (3, 2))):
        n = (2 * r + 1) * k
        L = [("NGRC, degree 1", P(n, 1)), ("NGRC, degree 2", P(n, 2)), ("KARC, order 1", C(n, 1, 8))]
        if n <= 18: L += [("NGRC, degree 3", P(n, 3)), ("KARC, order 2", C(n, 2, 3))]
        O += [(a, f, r, k, d) for a, f in L for d in (True, False)]
        if ks_: O.append(("NGRC, degree 2, increments", P(n, 2), r, k, False)); O.append(("KARC, order 1, increments", C(n, 1, 8), r, k, False))
    return O


def lorenz96(): save("lorenz96", accuracy("lorenz96", 40, local_maps("lorenz96"), show=True))
def kuramoto(): save("ks", accuracy("ks", 32, local_maps("ks"), show=True))


def dimension():
    """Accuracy and cost against the number of sites: local shared weights against a global feature vector."""
    rows = []
    for N in (8, 16, 32, 64, 128):
        for lab, f, k in (("local NGRC, degree 2, k = 1", TotalDegree(5, 2, "monomial"), 1), ("local NGRC, degree 2, k = 2", TotalDegree(10, 2, "monomial"), 2)): rows += accuracy("lorenz96", N, [(lab, f, 2, k, True)], rc=False, n_test=30)
        ntr = 10000; n_val, n_test = 6, 20; X, h = data("lorenz96", N, ntr + 40 * 300 + 2000); s = np.abs(X[:ntr]).max() / 0.98; U = X / s; Y = (U[1:ntr] - U[: ntr - 1]) / h; LL = rows[-1]["lyap"]; V, T = segments(U[ntr:], n_val, 1, 1000, 300), segments(U[ntr + 3000:], n_test, 1, 1000, 300); sd = U[:ntr].std()
        for lab, f in (("global NGRC, degree 2", TotalDegree(N, 2, "monomial")), ("global KARC, order 1", KARC(N, 1, 8, "chebyshev"))):
            t0 = time.time(); F = f.matrix(U[: ntr - 1]); A, B = F.T @ F, F.T @ Y; tg = time.time() - t0; t0 = time.time(); ridge_solve(A, 1e-6, B); ts = time.time() - t0

            def run(W, seg):
                u = seg[:, 0]; P = np.empty((len(seg), 1000, N))
                for i in range(1000): u = np.clip(u + h * f.matrix(u) @ W, -3, 3); P[:, i] = u
                e = np.sqrt(np.mean((P - seg[:, 1:]) ** 2, 2)) / sd; return np.where((e > 0.4).any(1), ((e > 0.4).argmax(1) + 1) * h, 1000 * h) * LL
            W = max((ridge_solve(A, b, B) for b in 10.0 ** np.arange(-8, 2, 1.0 if N < 128 else 2.0)), key=lambda W: np.median(run(W, V))); t0 = time.time(); q = run(W, T); ti = (time.time() - t0) / 1000 / n_test
            rows.append(dict(system="lorenz96", N=N, lyap=LL, method=lab, d=f.d, T={"0.4": median_ci(q)}, t_gram=tg, t_solve=ts, t_step=ti, weights=f.d * N, gram_MB=f.d**2 * 8 / 1e6)); print(N, lab, f.d, np.round(median_ci(q), 2), f"gram {tg:.2f}s solve {ts:.2f}s step {1e6 * ti:.1f}us", flush=True)
    save("dimension", rows)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["lorenz96", "ks", "dimension"]: dict(lorenz96=lorenz96, ks=kuramoto, dimension=dimension)[a]()

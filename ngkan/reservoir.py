"""Echo state network with a linear readout (RC) or a one-layer Kolmogorov-Arnold readout (RC + KAN layer).

A single KAN layer on a fixed spline grid is linear in its coefficients, so it is trained by ridge regression.
Its transverse exponent can be prescribed in the same way as for NGRC: the derivative of every feature with respect to
the newest input is taken through the reservoir update at a fixed previous state."""
import numpy as np
import numba as nb
from .features import _b3, _db3
from .models import ridge_solve


class Reservoir:
    """G = 0: linear readout.  G > 0: each state, scaled to its training range, passes through a linear term and G + 3 cubic B-splines."""

    def __init__(self, D, N=1000, rho=0.9, leak=0.3, sigma=1.0, bias=0.0, degree=6, G=0, odd=False, seed=0):
        g = np.random.default_rng(seed); self.N, self.leak, self.D, self.G, self.odd = N, leak, D, G, odd
        self.idx = g.integers(0, N, (N, degree)); A = g.uniform(-1, 1, (N, degree))
        full = np.zeros((N, N)); np.add.at(full, (np.arange(N)[:, None], self.idx), A)
        self.val = np.ascontiguousarray((A * rho / np.abs(np.linalg.eigvals(full)).max()).T); self.idx = np.ascontiguousarray(self.idx.T).astype(np.uint32)
        self.Win = g.uniform(-sigma, sigma, (N, D)); self.b = np.zeros(N) if odd else g.uniform(-bias, bias, N)
        self.width = 1 if G == 0 else 1 + ((G + 3) // 2 if odd else G + 3)

    def fit(self, U, h, wash=1000, chunk=2000):
        """Accumulate the normal equations; call solve(beta[, lam]) afterwards."""
        d = self.N * self.width + self.D + (0 if self.odd else 1); self.h = h; Y = (U[1:] - U[:-1]) / h; R = _drive(U[:-1], np.zeros(self.N), self.idx, self.val, self.Win, self.b, self.leak)
        lo, hi = R[wash:].min(0), R[wash:].max(0); self.cen = np.zeros(self.N) if self.odd else (lo + hi) / 2
        self.wid = (np.maximum(-lo, hi) if self.odd else (hi - lo) / 2) / 0.98 + 1e-300
        if self.G == 0: self.cen, self.wid = np.zeros(self.N), np.ones(self.N)
        self.A, self.B, self.C, self._cache = np.zeros((d, d)), np.zeros((d, self.D)), np.zeros((d, 1)), {}
        for i in range(wash, len(R), chunk):
            j = min(i + chunk, len(R)); F, dF = self.features(R[i:j], U[i:j], R[i - 1:j - 1]); self.A += F.T @ F; self.B += F.T @ Y[i:j]; self.C[:, 0] += dF
        self.C /= len(R) - wash; return self

    def features(self, R, U, Rprev=None):
        """Feature matrix and the sum over time of its derivative with respect to the newest input (first component)."""
        dR = np.zeros((1, self.N)) if Rprev is None else self.leak * (1 - ((R - (1 - self.leak) * Rprev) / self.leak) ** 2) * self.Win[:, 0] / self.wid
        S, dS = _readout((R - self.cen) / self.wid, dR, self.G, self.odd, self.width); one = [] if self.odd else [np.ones((len(R), 1))]
        return np.concatenate([S, U] + one, axis=1), np.concatenate([dS, [len(R)], np.zeros(self.D - 1 + len(one))])

    def solve(self, beta, lam=None):
        if beta not in self._cache: self._cache[beta] = ridge_solve(self.A, beta, np.hstack([self.B, self.C]))
        X = self._cache[beta]; W, q = X[:, :self.D], X[:, self.D:]
        if lam is not None: W = W - q @ ((self.C.T @ W - lam) / (self.C.T @ q))
        self.W = np.ascontiguousarray(W.T); self.lam_eff = float(W[:, 0] @ self.C[:, 0]); return self

    def rollout(self, U0, n, bound=2.0):
        return _run(np.ascontiguousarray(U0), n, self.idx, self.val, self.Win, self.b, self.leak, self.h, self.W, self.G, self.width, self.odd, self.cen, self.wid, bound)


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _step(r, q, u, idx, val, Win, b, leak):
    """One update of the state r -> q.  idx, val: (nonzeros per node, nodes)."""
    N = len(r); q[:] = b
    for j in range(len(idx)):
        I = idx[j]; V = val[j]
        for i in range(N): q[i] += V[i] * r[I[i]]
    for c in range(len(u)):
        for i in range(N): q[i] += Win[i, c] * u[c]
    for i in range(N):                                   # tanh a = 1 - 2 / (exp(2a) + 1), written so that the compiler can vectorise it; absolute error < 1e-13
        a = q[i]; a = 19.0 if a > 19.0 else a; a = -19.0 if a < -19.0 else a; y = a * 0.0078125
        e = 1 + y * (1 + y * (0.5 + y * (1 / 6 + y * (1 / 24 + y * (1 / 120 + y * (1 / 720 + y * (1 / 5040 + y / 40320)))))))
        e *= e; e *= e; e *= e; e *= e; e *= e; e *= e; e *= e; e *= e
        q[i] = (1 - leak) * r[i] + leak * (1 - 2 / (e + 1))


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _linear(x, W, w, cen, wid):
    a = 0.0
    for e in range(len(cen)): a += W[e * w] * (x[e] - cen[e]) / wid[e]
    return a


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _splines(r, W, w, G, odd, cen, wid):
    """Sum of all spline terms of the readout; only four splines per node are nonzero."""
    a = 0.0
    for e in range(len(cen)):
        x = (r[e] - cen[e]) / wid[e]; x = min(max(x, -4.0), 4.0)
        for sg in range(2 if odd else 1):
            t = ((x if sg == 0 else -x) + 1) * 0.5 * G; j0 = int(np.floor(t)); f = t - j0; g = 1 - f; o = e * w + 1; m = w - 1; z = 0.0
            if 0 <= j0 < m: z += W[o + j0] * g * g * g
            if 0 <= j0 + 1 < m: z += W[o + j0 + 1] * (4 - 6 * f * f + 3 * f * f * f)
            if 0 <= j0 + 2 < m: z += W[o + j0 + 2] * (4 - 6 * g * g + 3 * g * g * g)
            if 0 <= j0 + 3 < m: z += W[o + j0 + 3] * f * f * f
            a += z / 6 if sg == 0 else -z / 6
    return a


@nb.njit(cache=True)
def _drive(U, r0, idx, val, Win, b, leak):
    """R[i] = state after reading U[i]."""
    R = np.empty((len(U), len(r0))); r = r0.copy(); q = np.empty(len(r0))
    for i in range(len(U)): _step(r, q, U[i], idx, val, Win, b, leak); r, q = q, r; R[i] = r
    return R


@nb.njit(cache=True, parallel=True)
def _readout(R, dR, G, odd, w):
    n, N = R.shape; F = np.empty((n, N * w)); d = np.zeros(N * w); has = len(dR) == n
    for a in nb.prange(N):
        for i in range(n):
            x = R[i, a]; F[i, a * w] = x
            if has: d[a * w] += dR[i, a]
            t = (x + 1) * 0.5 * G
            for j in range(1, w):
                v = _b3(t - (j - 2))
                if odd: v -= _b3(G - t - (j - 2))
                F[i, a * w + j] = v
                if has:
                    v = _db3(t - (j - 2))
                    if odd: v += _db3(G - t - (j - 2))
                    d[a * w + j] += v * 0.5 * G * dR[i, a]
    return F, d


@nb.njit(cache=True, parallel=True, fastmath=False)
def _run(U0, n, idx, val, Win, b, leak, h, W, G, w, odd, cen, wid, bound):
    T, L, D = U0.shape; N = len(b); P = np.empty((T, n, D)); esc = np.full(T, np.inf)
    for t in nb.prange(T):
        r = np.zeros(N); q = np.empty(N); u = np.empty(D); dead = False
        for i in range(L): _step(r, q, U0[t, i], idx, val, Win, b, leak); r, q = q, r
        u[:] = U0[t, L - 1]
        for i in range(n):
            if dead: P[t, i] = u; continue
            v = np.empty(D)
            for c in range(D):
                a = _linear(r, W[c], w, cen, wid)
                if G > 0: a += _splines(r, W[c], w, G, odd, cen, wid)
                for e in range(D): a += W[c, N * w + e] * u[e]
                if not odd: a += W[c, N * w + D]
                v[c] = u[c] + h * a
                if not abs(v[c]) <= bound: dead = True; v[c] = bound if not v[c] < 0 else -bound
            u[:] = v; P[t, i] = u
            if dead: esc[t] = (i + 1) * h
            else: _step(r, q, u, idx, val, Win, b, leak); r, q = q, r
    return P, esc

"""Linear-in-the-weights autoregressive models  x(t+h) = x(t) + h W O[x(t), x(t-tau), ...]."""
import warnings
import numpy as np
import numba as nb
import scipy.linalg as sla
warnings.filterwarnings("ignore", category=sla.LinAlgWarning)      # tiny beta on collinear delay data is part of the study
from .features import fill_psi, eval_nodes


class Scaler:
    """Linear map of the training range onto [-0.98, 0.98] (through the origin if the system is odd)."""

    def __init__(self, X, odd):
        self.c = np.zeros(X.shape[1]) if odd else (X.max(0) + X.min(0)) / 2
        self.w = np.abs(X - self.c).max(0) / 0.98

    def __call__(self, X): return (X - self.c) / self.w


def delay_matrix(U, k, s, h):
    """Rows [u(t), u(t-tau), ..., u(t-(k-1)tau)] and targets [u(t+h) - u(t)]/h."""
    n0 = (k - 1) * s; L = len(U)
    X = np.concatenate([U[n0 - j * s:L - 1 - j * s] for j in range(k)], axis=1)
    return X, (U[n0 + 1:] - U[n0:-1]) / h


class Regression:
    """Normal equations of one feature map; weights for any ridge beta and any prescribed transverse exponent.

    A (d, d), B (d, D), C (d, D): Gram matrix, feature-target products, mean derivative of the features with
    respect to the newest value of each observed component."""

    def __init__(self, fmap, U, k, s, h, constraint=True, chunk=4000):
        self.fmap, self.k, self.s, self.h, self.D = fmap, k, s, h, U.shape[1]
        X, Y = delay_matrix(U, k, s, h); d = fmap.d; deriv = constraint and self.D == 1
        self.A, self.B, self.C, self.N = np.zeros((d, d)), np.zeros((d, self.D)), np.zeros((d, self.D)), len(X); self.yy = float((Y**2).sum())
        for i in range(0, len(X), chunk):
            if deriv:
                F, G = fmap.matrix(X[i:i + chunk], True); self.C[:, 0] += G.sum(0)
            else:
                F = fmap.matrix(X[i:i + chunk])
                if constraint:                                       # vector observable: central differences, column by column
                    for c in range(self.D):
                        e = np.zeros(X.shape[1]); e[c] = 1e-5
                        self.C[:, c] += (fmap.matrix(X[i:i + chunk] + e) - fmap.matrix(X[i:i + chunk] - e)).sum(0) / 2e-5
            self.A += F.T @ F; self.B += F.T @ Y[i:i + chunk]
        self.C /= len(X); self._cache = {}

    def _solve(self, beta):
        """A^-1 [B, C] at this beta, computed once."""
        if beta not in self._cache: self._cache[beta] = ridge_solve(self.A, beta, np.hstack([self.B, self.C]))
        X = self._cache[beta]; return X[:, :self.D], X[:, self.D:]

    def weights(self, beta, lam=None):
        """Ridge regression; with lam, the training-average Jacobian W C equals lam times the unit matrix."""
        W, Q = self._solve(beta)
        if lam is not None: W = W - Q @ np.linalg.solve(self.C.T @ Q, self.C.T @ W - lam * np.eye(self.D))
        return W.T.copy()

    def model(self, beta, lam=None): return self.fmap.closed_loop(self.weights(beta, lam), self.k, self.s, self.h)

    def residual(self, W):
        """Root-mean-square training error of the increments divided by h."""
        return float(np.sqrt(max(0.0, (np.einsum("ij,jk,ik", W, self.A, W) - 2 * np.einsum("ij,ji", W, self.B) + self.yy) / self.N)))


def ridge_solve(A, beta, R):
    """Cholesky solution of (A + beta 1) X = R; LU if rounding errors make the matrix indefinite."""
    M = A.copy(); M[np.diag_indices_from(M)] += beta
    try: return sla.cho_solve(sla.cho_factor(M, overwrite_a=True, check_finite=False), R, check_finite=False)
    except np.linalg.LinAlgError:
        M = A.copy(); M[np.diag_indices_from(M)] += beta; return sla.solve(M, R, overwrite_a=True, check_finite=False)


class Model:
    def __init__(self, fmap, W, k, s, h):
        self.fmap, self.W, self.k, self.s, self.h = fmap, np.ascontiguousarray(W), k, s, h
        self.warm = (k - 1) * s + 1

    def rollout(self, U0, n, bound=2.0):
        """Autonomous forecasts from the histories U0 (runs, >= warm samples, D)."""
        return _rollout(np.ascontiguousarray(U0[:, -self.warm:]), n, self.k, self.s, self.h, bound, self.W, *self.fmap.program)

    def driven(self, u, stages=3, bound=2.0):
        """Anticipatory synchronisation: a chain of slaves, stage j runs j*tau ahead of the data."""
        return _driven(np.ascontiguousarray(u), stages, self.k, self.s, self.h, bound, self.W[0], *self.fmap.program)

    def transverse_exponent(self, U):
        """Exact exponent of the driven map, <ln|1 + h W O'|>/h, along data U (scalar observable); also min and max of W O'."""
        X, _ = delay_matrix(U, self.k, self.s, self.h); a = np.concatenate([self.fmap.matrix(X[i:i + 4000], True)[1] @ self.W[0] for i in range(0, len(X), 4000)])
        return float(np.mean(np.log(np.abs(1 + self.h * a) + 1e-300)) / self.h), float(a.mean()), a

    def lyapunov(self, U0, n, q=6, skip=2000):
        """q leading Lyapunov exponents of the closed loop (scalar observable), on its delay-line state."""
        return _lyap(np.ascontiguousarray(U0[-self.warm:, 0]), n, skip, q, self.k, self.s, self.h, self.W[0], *self.fmap.program)


@nb.njit(cache=True, parallel=True)
def _rollout(U0, n, k, s, h, bound, W, kind, m, par, parent, leaf, out):
    T, w, D = U0.shape; P = np.empty((T, n, D)); esc = np.full(T, np.inf); d = len(out)
    for t in nb.prange(T):
        Z = np.empty((w + n, D)); Z[:w] = U0[t]; x = np.empty(k * D)
        psi = np.empty(k * D * m); dpsi = np.empty(k * D * m); val = np.empty(len(parent)); dead = False
        for i in range(w - 1, w + n - 1):
            if dead: Z[i + 1] = Z[i]; continue
            for j in range(k):
                for c in range(D): x[j * D + c] = Z[i - j * s, c]
            fill_psi(kind, x, m, par, psi, dpsi); eval_nodes(parent, leaf, psi, val)
            for c in range(D):
                a = 0.0
                for j in range(d): a += W[c, j] * val[out[j]]
                v = Z[i, c] + h * a
                if not abs(v) <= bound: dead = True; v = bound if not v < 0 else -bound
                Z[i + 1, c] = v
            if dead: esc[t] = (i + 2 - w) * h
        P[t] = Z[w:]
    return P, esc


@nb.njit(cache=True)
def _driven(u, stages, k, s, h, bound, W, kind, m, par, parent, leaf, out):
    L = len(u); nu = np.empty((stages, L)); st = stages * (k - 1) * s; x = np.empty(k)
    psi = np.empty(k * m); dpsi = np.empty(k * m); val = np.empty(len(parent))
    for c in range(stages): nu[c, :st + 1] = u[:st + 1]
    for i in range(st, L - 1):
        for c in range(stages):
            x[0] = nu[c, i]
            for j in range(1, k): x[j] = u[i - j * s] if c == 0 else nu[c - 1, i - j * s]
            fill_psi(kind, x, m, par, psi, dpsi); eval_nodes(parent, leaf, psi, val); a = 0.0
            for j in range(len(out)): a += W[j] * val[out[j]]
            nu[c, i + 1] = min(max(x[0] + h * a, -bound), bound)
    return nu


@nb.njit(cache=True)
def _lyap(u0, n, skip, q, k, s, h, W, kind, m, par, parent, leaf, out):
    w = len(u0); z = u0.copy(); Q = np.zeros((w, q)); M = len(parent); acc = np.zeros(q);   # z[-1] = newest
    for a in range(q): Q[w - 1 - (a * (w - 1)) // max(q - 1, 1), a] = 1.0
    x = np.empty(k); psi = np.empty(k * m); dpsi = np.empty(k * m); val = np.empty(M); dv = np.empty(M); g = np.empty(k)
    wn = np.zeros(M)
    for j in range(len(out)): wn[out[j]] = W[j]
    for i in range(n + skip):
        for j in range(k): x[j] = z[w - 1 - j * s]
        fill_psi(kind, x, m, par, psi, dpsi); eval_nodes(parent, leaf, psi, val)
        a = 0.0
        for j in range(M): a += wn[j] * val[j]; dv[j] = wn[j]
        for j in range(k): g[j] = 0.0
        for j in range(M - 1, 0, -1):                          # reverse sweep: gradient in all k inputs
            l = leaf[j]; g[l // m] += dv[j] * val[parent[j]] * dpsi[l]; dv[parent[j]] += dv[j] * psi[l]
        new = x[0] + h * a
        if not abs(new) <= 2.0: return np.full(q, np.nan)
        for b in range(q):
            r = Q[w - 1, b]
            for j in range(k): r += h * g[j] * Q[w - 1 - j * s, b]
            for e in range(w - 1): Q[e, b] = Q[e + 1, b]
            Q[w - 1, b] = r
        for e in range(w - 1): z[e] = z[e + 1]
        z[w - 1] = new
        if (i + 1) % 5 == 0:
            for b in range(q):                                  # modified Gram-Schmidt
                for c in range(b):
                    r = 0.0
                    for e in range(w): r += Q[e, c] * Q[e, b]
                    for e in range(w): Q[e, b] -= r * Q[e, c]
                r = 0.0
                for e in range(w): r += Q[e, b] ** 2
                r = np.sqrt(r)
                for e in range(w): Q[e, b] /= r
                if i >= skip: acc[b] += np.log(r)
    return acc / (n * h)

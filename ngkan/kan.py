"""Multi-layer Kolmogorov-Arnold network trained by gradient-based optimisation (NumPy and Numba only).

Layer l:  y_q = sum_p phi_qp(x_p),   phi(x) = w x + sum_j c_j exp(-(x - g_j)^2 / 2 s^2),   Gaussians on a uniform grid.
Gaussians are close to cubic B-splines (Li, arXiv:2405.06721) and smooth everywhere.

fit()        Levenberg-Marquardt, with optional grid refinement ('grid extension')
fit_adam()   Adam, for comparison
LastLayer    the trained network seen as a feature map: its last layer can be re-solved by ridge regression, with or
             without a prescribed transverse exponent, exactly like NGRC"""
import copy
import numpy as np
import numba as nb


class KAN:
    def __init__(self, widths, G=8, lo=-1.05, hi=1.05, hidden=2.0, seed=0):
        g = np.random.default_rng(seed); self.widths = list(widths); self.G = G
        self.grid = [(lo, hi)] + [(-hidden, hidden)] * (len(widths) - 2)
        self.C = [g.normal(0, 0.3 if l < len(widths) - 2 else 0.1, (widths[l + 1], widths[l], G + 1)) / np.sqrt(max(widths[l] / 2, 1)) for l in range(len(widths) - 1)]

    @property
    def n_par(self): return sum(c.size for c in self.C)

    def _basis(self, l, x, G=None, grid=None):
        lo, hi = grid or self.grid[l]; G = G or self.G; s = (hi - lo) / (G - 1); u = (x[..., None] - np.linspace(lo, hi, G)) / s; e = np.exp(-0.5 * u * u)
        return np.concatenate([e, x[..., None]], -1), np.concatenate([-u / s * e, np.ones_like(x)[..., None]], -1)

    def __call__(self, x):
        for l, c in enumerate(self.C): x = np.tensordot(self._basis(l, x)[0], c, axes=([1, 2], [1, 2]))
        return x

    def hidden(self, x):
        for l, c in enumerate(self.C[:-1]): x = np.tensordot(self._basis(l, x)[0], c, axes=([1, 2], [1, 2]))
        return x

    def residual_jacobian(self, x, y):
        B, D = [], []; z = x; N, O = y.shape
        for l, c in enumerate(self.C): b, d = self._basis(l, z); B.append(b); D.append(d); z = np.tensordot(b, c, axes=([1, 2], [1, 2]))
        J = np.zeros((N, O, self.n_par)); off = np.cumsum([0] + [c.size for c in self.C])
        for o in range(O):
            de = np.zeros((N, O)); de[:, o] = 1
            for l in range(len(self.C) - 1, -1, -1):
                J[:, o, off[l]:off[l + 1]] = (de[:, :, None] * B[l].reshape(N, 1, -1)).reshape(N, -1)
                if l: de = np.einsum("nq,npq->np", de, np.einsum("npj,qpj->npq", D[l], self.C[l]))
        return (z - y).ravel(), J.reshape(N * O, -1)

    def _put(self, t):
        i = 0
        for l, c in enumerate(self.C): self.C[l] = t[i:i + c.size].reshape(c.shape); i += c.size

    def fit(self, x, y, iters=100, ridge=1e-9, mu=1e-2):
        th = np.concatenate([c.ravel() for c in self.C]); n = y.size
        def loss(t): self._put(t); return np.mean((self(x) - y) ** 2) + ridge * np.mean(t**2)
        cur = loss(th); hist = [cur]
        for _ in range(iters):
            self._put(th); r, J = self.residual_jacobian(x, y); H = J.T @ J / n; g = J.T @ r / n + ridge * th / len(th); ok = False
            for _ in range(10):
                M = H.copy(); M[np.diag_indices_from(M)] += mu * np.mean(np.diag(H)) + ridge / len(th); st = np.linalg.solve(M, g); new = loss(th - st)
                if new < cur: ok = True; th = th - st; gain = cur - new; cur = new; mu = max(mu / 4, 1e-13); break
                mu *= 5
            hist.append(cur)
            if not ok or gain < 1e-7 * cur: break
        self._put(th); return hist

    def fit_adam(self, x, y, steps=5000, lr=1e-2, batch=256, seed=0):
        g = np.random.default_rng(seed); th = np.concatenate([c.ravel() for c in self.C]); m = np.zeros_like(th); v = np.zeros_like(th); hist = []
        for t in range(1, steps + 1):
            i = g.integers(0, len(x), batch); self._put(th); r, J = self.residual_jacobian(x[i], y[i]); d = 2 * J.T @ r / r.size
            m = 0.9 * m + 0.1 * d; v = 0.999 * v + 0.001 * d * d; th = th - lr * 0.5 * (1 + np.cos(np.pi * t / steps)) * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-10)
            if t % max(steps // 50, 1) == 0: self._put(th); hist.append((t, float(np.mean((self(x) - y) ** 2))))
        self._put(th); return hist

    def refine(self, G, x):
        """Finer grid in every layer; edge functions are transferred by least squares."""
        for l in range(len(self.C)):
            b = self._basis(l, x)[0]; nxt = np.tensordot(b, self.C[l], axes=([1, 2], [1, 2])); grid = self.grid[l] if l == 0 else (float(x.min()) - 0.1, float(x.max()) + 0.1)
            t = np.linspace(*grid, 40 * 12)[:, None]; val = np.einsum("nj,qpj->nqp", self._basis(l, t)[0][:, 0], self.C[l]); N = self._basis(l, t, G, grid)[0][:, 0]
            q, p, _ = self.C[l].shape; self.C[l] = np.linalg.lstsq(N, val.reshape(len(t), -1), rcond=1e-10)[0].T.reshape(q, p, G + 1); self.grid[l] = grid; x = nxt
        self.G = G; return self

    def copy(self): return copy.deepcopy(self)


class LastLayer:
    """Feature map x -> basis functions of the last hidden layer of a trained KAN (scalar output)."""

    def __init__(self, net, odd=False):
        self.net, self.odd, self.h = net, odd, net.widths[-2]; self.d = self.h * (net.G + 1) + (0 if odd else 1)

    def _phi(self, X, deriv):
        z, dz = X, np.zeros_like(X); dz[:, 0] = 1; L = len(self.net.C)
        for l in range(L):
            b, db = self.net._basis(l, z)
            if l == L - 1: return b.reshape(len(X), -1), (db * dz[..., None]).reshape(len(X), -1) if deriv else None
            if deriv: dz = np.tensordot(db * dz[..., None], self.net.C[l], axes=([1, 2], [1, 2]))
            z = np.tensordot(b, self.net.C[l], axes=([1, 2], [1, 2]))

    def matrix(self, X, deriv=False):
        F, G = self._phi(X, deriv)
        if self.odd:
            F2, G2 = self._phi(-X, deriv); F = F - F2; G = G + G2 if deriv else None
        else:
            F = np.concatenate([F, np.ones((len(X), 1))], 1); G = np.concatenate([G, np.zeros((len(X), 1))], 1) if deriv else None
        return (F, G) if deriv else F

    def closed_loop(self, W, k, s, h): return KANModel(self, W, k, s, h)


class KANModel:
    def __init__(self, fmap, W, k, s, h):
        self.fmap, self.W, self.k, self.s, self.h = fmap, W, k, s, h; self.warm = (k - 1) * s + 1; net = fmap.net
        self.wid = np.array(net.widths, dtype=np.int64); q = [c.ravel() for c in net.C[:-1]] + [W[0, :fmap.h * (net.G + 1)]]
        self.off = np.cumsum([0] + [len(a) for a in q]).astype(np.int64); self.flat = np.concatenate(q); self.c0 = 0.0 if fmap.odd else W[0, -1]; self.gr = np.array(net.grid, float)

    def rollout(self, U0, n, bound=2.0):
        return _kan_run(np.ascontiguousarray(U0[:, -self.warm:, 0]), n, self.k, self.s, self.h, bound, self.flat, self.off, self.wid, self.gr, self.fmap.net.G, self.c0, self.fmap.odd)

    def transverse_exponent(self, U):
        from .models import delay_matrix
        X, _ = delay_matrix(U, self.k, self.s, self.h); a = np.concatenate([self.fmap.matrix(X[i:i + 4000], True)[1] @ self.W[0] for i in range(0, len(X), 4000)])
        return float(np.mean(np.log(np.abs(1 + self.h * a) + 1e-300)) / self.h), float(a.mean()), a


@nb.njit(cache=True, fastmath=True)
def _kan_eval(x, z, y, flat, off, wid, gr, G):
    for i in range(wid[0]): z[i] = x[i]
    for l in range(len(wid) - 1):
        lo = gr[l, 0]; s = (gr[l, 1] - lo) / (G - 1); nin, nout = wid[l], wid[l + 1]
        if l == len(wid) - 2: nout = 1
        for q in range(nout): y[q] = 0.0
        for p in range(nin):
            for j in range(G):
                u = (z[p] - lo) / s - j; e = np.exp(-0.5 * u * u)
                for q in range(nout): y[q] += flat[off[l] + (q * nin + p) * (G + 1) + j] * e
            for q in range(nout): y[q] += flat[off[l] + (q * nin + p) * (G + 1) + G] * z[p]
        for q in range(nout): z[q] = y[q]
    return y[0]


@nb.njit(cache=True, parallel=True)
def _kan_run(U0, n, k, s, h, bound, flat, off, wid, gr, G, c0, odd):
    T, w = U0.shape; P = np.empty((T, n, 1)); esc = np.full(T, np.inf); M = wid.max()
    for t in nb.prange(T):
        Z = np.empty(w + n); Z[:w] = U0[t]; x = np.empty(k); z = np.empty(M); y = np.empty(M); dead = False
        for i in range(w - 1, w + n - 1):
            if dead: Z[i + 1] = Z[i]; continue
            for j in range(k): x[j] = Z[i - j * s]
            f = c0 + _kan_eval(x, z, y, flat, off, wid, gr, G)
            if odd:
                for j in range(k): x[j] = -x[j]
                f -= _kan_eval(x, z, y, flat, off, wid, gr, G)
            v = Z[i] + h * f
            if not abs(v) <= bound: dead = True; v = bound if not v < 0 else -bound; esc[t] = (i + 2 - w) * h
            Z[i + 1] = v
        P[t, :, 0] = Z[w:]
    return P, esc

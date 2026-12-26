"""Explicit feature maps.  Every map used here is a set of products of univariate responses psi_j(x_p):

    O_j(x) = product of psi_a over a small set of factors a,

stored as a prefix tree (each node = parent node x one factor), so one multiplication per feature is enough.
NGRC          total-degree products of monomials
NGRC-Ch       total-degree products of Chebyshev polynomials
KARC, order R products of at most R responses from any univariate basis (Fourier, Chebyshev, B-spline)
"""
import itertools
import numpy as np
import numba as nb

MONOMIAL, CHEBYSHEV, FOURIER, BSPLINE = 0, 1, 2, 3
KIND = dict(monomial=0, chebyshev=1, fourier=2, bspline=3)


@nb.njit(cache=True)
def _b3(u):
    """Cardinal cubic B-spline, support (-2, 2)."""
    a = abs(u)
    if a >= 2: return 0.0
    if a >= 1: return (2 - a) ** 3 / 6
    return 2.0 / 3.0 - a * a + 0.5 * a**3


@nb.njit(cache=True)
def _db3(u):
    a = abs(u); g = np.sign(u)
    if a >= 2: return 0.0
    if a >= 1: return -g * (2 - a) ** 2 / 2
    return g * (-2 * a + 1.5 * a * a)


@nb.njit(cache=True)
def fill_psi(kind, x, m, par, psi, dpsi):
    """Univariate responses of every input (and their derivatives); psi[p*m + j]."""
    for p in range(len(x)):
        u = x[p]; o = p * m
        if kind == 0:
            psi[o] = u; dpsi[o] = 1.0
            for j in range(1, m): psi[o + j] = u * psi[o + j - 1]; dpsi[o + j] = (j + 1) * psi[o + j - 1]
        elif kind == 1:
            a, b, da, db = 1.0, u, 0.0, 1.0
            psi[o] = u; dpsi[o] = 1.0
            for j in range(1, m):
                c = 2 * u * b - a; dc = 2 * b + 2 * u * db - da
                psi[o + j] = c; dpsi[o + j] = dc; a, b, da, db = b, c, db, dc
        elif kind == 2:
            w = 2 * np.pi / par
            for q in range(m // 2):
                f = (q + 1) * w; s = np.sin(f * u); c = np.cos(f * u)
                psi[o + 2 * q] = s; psi[o + 2 * q + 1] = c
                dpsi[o + 2 * q] = f * c; dpsi[o + 2 * q + 1] = -f * s
        else:
            G = m - 3; t = (u + 1) * 0.5 * G
            for j in range(m): psi[o + j] = _b3(t - (j - 1)); dpsi[o + j] = _db3(t - (j - 1)) * 0.5 * G


@nb.njit(cache=True)
def eval_nodes(parent, leaf, psi, val):
    val[0] = 1.0
    for j in range(1, len(parent)): val[j] = val[parent[j]] * psi[leaf[j]]


@nb.njit(cache=True, parallel=True)
def _matrix(X, kind, m, par, parent, leaf, out, deriv):
    N, n = X.shape; d = len(out); F = np.empty((N, d)); G = np.empty((N if deriv else 1, d)); M = len(parent)
    nchunk = 64
    for c in nb.prange(nchunk):
        psi = np.empty(n * m); dpsi = np.empty(n * m); val = np.empty(M); dv = np.empty(M)
        for i in range(c * N // nchunk, (c + 1) * N // nchunk):
            fill_psi(kind, X[i], m, par, psi, dpsi); eval_nodes(parent, leaf, psi, val)
            for j in range(d): F[i, j] = val[out[j]]
            if deriv:
                dv[0] = 0.0
                for j in range(1, M):
                    l = leaf[j]; dv[j] = dv[parent[j]] * psi[l] + (val[parent[j]] * dpsi[l] if l < m else 0.0)
                for j in range(d): G[i, j] = dv[out[j]]
    return F, G


class FeatureMap:
    """Common base: subclasses list the factor tuples of the features they need."""

    def _build(self, n, m, kind, par, tuples):
        self.n, self.m, self.kind, self.par = n, m, KIND[kind], float(par)
        node = {(): 0}; parent = [0]; leaf = [0]

        def add(t):
            if t not in node:
                q = add(t[:-1]); node[t] = len(parent); parent.append(q); leaf.append(t[-1])
            return node[t]
        out = [add(t) for t in tuples]
        self.parent, self.leaf, self.out = (np.array(a, dtype=np.int64) for a in (parent, leaf, out))
        self.d = len(out)

    def matrix(self, X, deriv=False):
        F, G = _matrix(np.ascontiguousarray(X), self.kind, self.m, self.par, self.parent, self.leaf, self.out, deriv)
        return (F, G) if deriv else F

    def closed_loop(self, W, k, s, h):
        from .models import Model
        return Model(self, W, k, s, h)

    @property
    def program(self):
        return self.kind, self.m, self.par, self.parent, self.leaf, self.out


class TotalDegree(FeatureMap):
    """All products of univariate polynomials with total degree in `degrees` (NGRC, NGRC-Ch)."""

    def __init__(self, n, degree, basis="chebyshev", odd=False):
        tuples = [] if odd else [()]
        for deg in range(1, degree + 1):
            if odd and deg % 2 == 0: continue
            for e in _compositions(n, deg):
                tuples.append(tuple(p * degree + q - 1 for p, q in enumerate(e) if q > 0))
        self.label = f"{'NGRC' if basis == 'monomial' else 'NGRC-Ch'}, degree {degree}"
        self._build(n, degree, basis, 0.0, tuples)


class KARC(FeatureMap):
    """Products of at most `order` univariate responses.  order = 1 is purely additive."""

    def __init__(self, n, order, m, basis="fourier", period=3.0, odd=False):
        parity = {"fourier": lambda j: (j + 1) % 2, "chebyshev": lambda j: (j + 1) % 2, "monomial": lambda j: (j + 1) % 2}.get(basis)
        tuples = [] if odd else [()]
        if odd and parity is None: raise ValueError("odd symmetry needs a basis of definite parity")
        for r in range(1, order + 1):
            for t in itertools.combinations_with_replacement(range(n * m), r):
                if odd and sum(parity(a % m) for a in t) % 2 == 0: continue
                tuples.append(t)
        self.label = f"KARC order {order}, {basis} m={m}" + (f" P={period:g}" if basis == "fourier" else "")
        self._build(n, m, basis, period, tuples)


def _compositions(k, deg):
    if k == 1:
        yield (deg,); return
    for e in range(deg, -1, -1):
        for rest in _compositions(k - 1, deg - e): yield (e,) + rest

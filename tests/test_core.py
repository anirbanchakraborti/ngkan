"""python -m pytest -q     (needs about a minute the first time, because numba compiles)"""
import os, sys
from math import comb
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ngkan.features import TotalDegree, KARC
from ngkan.models import Regression, Scaler
from ngkan.reservoir import Reservoir
from ngkan import systems as S

X = np.random.default_rng(0).uniform(-0.9, 0.9, (40, 6))


def test_feature_counts():
    assert TotalDegree(6, 8).d == comb(14, 8) == 3003
    assert TotalDegree(6, 7, odd=True).d == 1106
    assert KARC(6, 1, 8).d == 1 + 48
    assert KARC(6, 2, 8).d == 1225


def test_direct_product():
    F = TotalDegree(3, 4, "chebyshev"); M = F.matrix(X[:, :3]); T = lambda e, x: np.cos(e * np.arccos(x))
    want = [np.prod([T(e, X[:, p]) for p, e in enumerate(es)], axis=0) for es in
            [(0, 0, 0)] + [es for d in range(1, 5) for es in __import__("ngkan.features", fromlist=["x"])._compositions(3, d)]]
    assert np.allclose(M, np.array(want).T)


def test_derivative():
    for F in (TotalDegree(6, 5, "monomial"), TotalDegree(6, 5), KARC(6, 2, 8), KARC(6, 2, 8, "bspline")):
        e = np.zeros(6); e[0] = 1e-6; G = F.matrix(X, True)[1]
        assert np.abs(G - (F.matrix(X + e) - F.matrix(X - e)) / 2e-6).max() < 1e-6


def test_same_span():
    """Monomial and Chebyshev total-degree features span the same space: identical least-squares fits."""
    Z = np.random.default_rng(1).uniform(-1, 1, (400, 3)); y = np.sin(3 * Z[:, 0]) * Z[:, 1]
    p = [F @ np.linalg.lstsq(F, y, rcond=None)[0] for F in (TotalDegree(3, 5, b).matrix(Z) for b in ("monomial", "chebyshev"))]
    assert np.allclose(*p, atol=1e-9)


def lorenz(n, D="lorenz_x", odd=True):
    U = S.sample(D, n); return Scaler(U, odd)(U)


def test_constraint_and_rollout():
    U = lorenz(20000); R = Regression(TotalDegree(6, 5, odd=True), U[:15000], 6, 15, 0.01); W = R.weights(1e-6, -9.0)
    assert abs(W[0] @ R.C[:, 0] + 9) < 1e-6
    a = R.model(1e-6, -9.0); P, _ = a.rollout(U[None, 15000:16000], 50); x = U[16000 - 1 - np.arange(6) * 15, 0][None]
    assert abs(P[0, 0, 0] - (x[0, 0] + 0.01 * (a.fmap.matrix(x) @ W[0])[0])) < 1e-12


def test_cost_formula():
    """Proposition 3: the constrained loss exceeds the ridge loss by (W0 C - lam)^2 / C' A^-1 C."""
    U = lorenz(10000); R = Regression(TotalDegree(6, 3, odd=True), U, 6, 15, 0.01); b = 1e-3; A = R.A + b * np.eye(len(R.A)); L = lambda W: W[0] @ A @ W[0] - 2 * W[0] @ R.B[:, 0]
    W0, W = R.weights(b), R.weights(b, -5.0); chi = R.C[:, 0] @ np.linalg.solve(A, R.C[:, 0]); assert np.isclose(L(W) - L(W0), (W0[0] @ R.C[:, 0] + 5) ** 2 / chi, rtol=1e-5)


def test_matrix_constraint():
    U = lorenz(3000, "lorenz_full", False); R = Regression(TotalDegree(6, 2), U, 2, 1, 0.025); assert np.allclose(R.weights(1e-6, -3.0) @ R.C, -3 * np.eye(3), atol=1e-6)


def test_reservoir_replay_and_derivative():
    from ngkan.reservoir import _drive
    for odd in (True, False):
        U = lorenz(6000, odd=odd)
        for G in (0, 5):
            R = Reservoir(1, 100, odd=odd, bias=0.5, G=G).fit(U, 0.01).solve(1e-6, -4.0); assert abs(R.lam_eff + 4) < 1e-6
            P, _ = R.rollout(U[None, 2000:5000], 1); st = lambda V: _drive(V, np.zeros(100), R.idx, R.val, R.Win, R.b, R.leak); V = U[2000:5000]
            f = lambda V: (R.features(st(V)[-1:], V[-1:])[0] @ R.W.T)[0, 0]; assert abs(P[0, 0, 0] - (V[-1, 0] + 0.01 * f(V))) < 1e-10
            e = np.zeros_like(V); e[-1] = 1e-6; s = st(V); assert np.isclose((f(V + e) - f(V - e)) / 2e-6, R.features(s[-1:], V[-1:], s[-2:-1])[1] @ R.W[0], rtol=1e-4)


def test_kan():
    from ngkan.kan import KAN, LastLayer
    g = np.random.default_rng(0); x = g.uniform(-1, 1, (300, 3)); y = (x[:, :1] * x[:, 1:2]); K = KAN([3, 4, 3, 1], G=5); r, J = K.residual_jacobian(x, y); t = np.concatenate([c.ravel() for c in K.C]); i = 7
    f = lambda d: (K._put(t + d), (K(x) - y).ravel())[1]; e = np.zeros_like(t); e[i] = 1e-6; assert np.allclose((f(e) - f(-e)) / 2e-6, J[:, i], atol=1e-6); K._put(t)
    K = KAN([3, 6, 1], G=6, seed=1); h = K.fit(x, y, 60); assert h[-1] < 1e-6; U = lorenz(4000)
    for odd in (True, False):
        R = Regression(LastLayer(KAN([4, 5, 5, 1], G=5), odd), U[:3000], 4, 10, 0.01); M = R.model(1e-6, -2.0); P, _ = M.rollout(U[None, 3000:3500], 1); X = U[3499 - np.arange(4) * 10, 0][None]
        assert abs(P[0, 0, 0] - (X[0, 0] + 0.01 * (R.fmap.matrix(X) @ M.W[0])[0])) < 1e-10 and abs(M.transverse_exponent(U[:3000])[1] + 2) < 1e-6


def test_lyapunov_lorenz():
    assert abs(S.largest_lyapunov(0, np.array([1.0, 1, 1]), S.lorenz_par(), 0.005, 20000, 1000000) - 0.906) < 0.02

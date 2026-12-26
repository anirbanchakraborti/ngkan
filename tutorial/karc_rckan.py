"""KARC, Hybrid KARC, RCKAN and Hybrid RCKAN on five models.

Functions and settings of the notebook of the same name in ../notebooks, as a module."""
# ---------- 1. Systems (all components are simulated; only x is given to the forecast) ----------
import time, warnings
import numpy as np, pandas as pd, numba as nb
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Parameters are copied from All_five_models.ipynb.
LORENZ, HR, LOGISTIC, LORENZ_MAP = 0, 1, -1, -2
def hr_par(a=1.0, b=3.0, c=1.0, d=5.0, s=4.0, xR=-1.6, r=0.006, I=3.25, alpha=0.0, z0=0.9, w=0.03, m_alpha=0.1, m_beta=0.02, k1=0.0, k=0.9, k2=0.5):
    """alpha = 0 switches the blue-sky hump off; k1 = 0 switches the magnetic coupling off."""
    return np.array([a, b, c, d, s, xR, r, I, alpha, z0, w, m_alpha, m_beta, k1, k, k2])
LORENZ_PAR = np.array([10.0, 28.0, 8.0 / 3.0])          # sigma, rho, beta

@nb.njit
def rhs(which, v, p, o):
    x, y, z, f = v[0], v[1], v[2], v[3]
    if which == 0:
        o[0] = p[0] * (y - x); o[1] = x * (p[1] - z) - y; o[2] = x * y - p[2] * z; o[3] = 0.0
        return
    o[0] = y - p[0] * x ** 3 + p[1] * x * x - z + p[7] - p[13] * (p[11] + 3 * p[12] * f * f) * x     # - k1 rho(phi) x
    o[1] = p[2] - p[3] * x * x - y
    o[2] = p[6] * (p[4] * (x - p[5]) - z - p[8] / ((z - p[9]) ** 2 + p[10]))                         # - blue-sky hump
    o[3] = p[14] * x - p[15] * f

@nb.njit
def rk4_step(which, v, p, dt):
    a = np.empty(4); b = np.empty(4); c = np.empty(4); d = np.empty(4)
    rhs(which, v, p, a); rhs(which, v + 0.5 * dt * a, p, b); rhs(which, v + 0.5 * dt * b, p, c); rhs(which, v + dt * c, p, d)
    return v + dt / 6 * (a + 2 * b + 2 * c + d)

@nb.njit
def simulate(which, v0, p, dt, every, n_out):
    """n_out samples (all components), one every `every` steps; also the state after the last one."""
    out = np.empty((n_out, 4)); v = v0.copy()
    for i in range(n_out):
        out[i] = v
        for _ in range(every):
            if which < 0:
                v[0] = p[0] * v[0] * (1.0 - v[0])
            else:
                v = rk4_step(which, v, p, dt)
    return out, v

@nb.njit
def lyapunov(which, v0, p, dt, n_skip, n, m=100):
    """Largest Lyapunov exponent (Benettin, two nearby trajectories)."""
    v = v0.copy()
    for _ in range(n_skip): v = rk4_step(which, v, p, dt)
    e = 1e-8; w = v.copy(); w[0] += e; s = 0.0
    for i in range(n):
        v = rk4_step(which, v, p, dt); w = rk4_step(which, w, p, dt)
        if (i + 1) % m == 0:
            d = np.sqrt(((w - v) ** 2).sum()); s += np.log(d / e); w = v + (w - v) * e / d
    return s / (n * dt)

@nb.njit
def lorenz_maxima(v0, p, dt, n_skip, n_out):
    """Successive maxima of z, refined with a parabola as in peaks() of All_five_models.ipynb."""
    v = v0.copy()
    for _ in range(n_skip): v = rk4_step(0, v, p, dt)
    out = np.empty((n_out, 4)); j = 0; a = v[2]; v = rk4_step(0, v, p, dt); b = v[2]
    while j < n_out:
        v = rk4_step(0, v, p, dt); c = v[2]
        if b > a and b >= c:
            out[j, 0] = b - (a - c) ** 2 / (8 * (a - 2 * b + c)); j += 1
        a = b; b = c
    return out

# ---------- 2. KARC features: fixed univariate basis of every delayed value + all products of two ----------
PAR = {"cheb": 0, "fourier": 1}
@nb.njit
def uni(x, kind, Q, period, p, dp):
    """Basis values p and derivatives dp at x. Fourier: cos/sin(2 pi q x / period), q = 1..Q.  Chebyshev: T_1..T_Q."""
    if kind == 1:
        for q in range(Q):
            w = 2 * np.pi * (q + 1) / period; c = np.cos(w * x); s = np.sin(w * x)
            p[q] = c; p[Q + q] = s; dp[q] = -w * s; dp[Q + q] = w * c
    else:
        a, b, da, db = 1.0, x, 0.0, 1.0; p[0] = x; dp[0] = 1.0
        for q in range(1, Q):
            c = 2 * x * b - a; dc = 2 * b + 2 * x * db - da; a, b, da, db = b, c, db, dc; p[q] = c; dp[q] = dc

class KARC:
    """O = [1, psi_j(r_p), psi_i(r_p) psi_j(r_q)]; readout by ridge. parity: 0 all terms, +1 only even, -1 only odd (Lorenz symmetry)."""
    def __init__(self, S, parity=0):
        self.kind = PAR[S["basis"]]; self.Q = S["Q"]; self.period = S["period"]; self.k = S["k"]
        nu = 2 * self.Q if self.kind else self.Q; nm = nu * self.k; self.nu, self.nm = nu, nm
        odd1 = (np.arange(nu) >= self.Q) if self.kind else (np.arange(nu) % 2 == 0); odd = np.tile(odd1, self.k).astype(int)
        i, j = np.triu_indices(nm); one = np.arange(nm); pp = (odd[i] + odd[j]) % 2
        if parity: keep = 1 if parity < 0 else 0; one = one[odd[one] == keep]; i, j = i[pp == keep], j[pp == keep]
        self.one, self.i, self.j = one, i, j; self.d = 1 + len(one) + len(i)
    def matrix(self, X, deriv=False):
        return _karc_matrix(X, self.kind, self.Q, self.period, self.nu, self.one, self.i, self.j, deriv)
    def pack(self, W):
        """W as (constant, vector, upper-triangular matrix), so that W.O = c + v.p + p'Mp."""
        v = np.zeros(self.nm); v[self.one] = W[1:1 + len(self.one)]; M = np.zeros((self.nm, self.nm)); M[self.i, self.j] = W[1 + len(self.one):]
        return W[0], v, M

@nb.njit(parallel=True)
def _karc_matrix(X, kind, Q, period, nu, one, ii, jj, deriv):
    n, k = X.shape; d = 1 + len(one) + len(ii); F = np.ones((n, d)); G = np.zeros((n, d) if deriv else (1, 1))
    for t in nb.prange(n):
        p = np.empty(nu * k); dp = np.empty(nu * k)
        for a in range(k): uni(X[t, a], kind, Q, period, p[a * nu:(a + 1) * nu], dp[a * nu:(a + 1) * nu])
        dp[nu:] = 0.0                                             # derivative with respect to the PRESENT value only
        for c in range(len(one)): F[t, 1 + c] = p[one[c]]
        for c in range(len(ii)): F[t, 1 + len(one) + c] = p[ii[c]] * p[jj[c]]
        if deriv:
            for c in range(len(one)): G[t, 1 + c] = dp[one[c]]
            for c in range(len(ii)): G[t, 1 + len(one) + c] = dp[ii[c]] * p[jj[c]] + p[ii[c]] * dp[jj[c]]
    return F, G

@nb.njit(parallel=True, fastmath=True)
def karc_free_run(U0, n, k, s, h, kind, Q, period, nu, c0, V, M, nu_th):
    """nu(t+h) = nu(t) + h W.O. Output 0 is x (closed loop); outputs 1.. are y, z, phi read from the same features."""
    nT, w = U0.shape; no = len(c0); nm = nu * k; out = np.empty((no, nT, n)); esc = -np.ones(nT)
    for t in nb.prange(nT):
        x = np.empty(w + n); x[:w] = U0[t]; p = np.empty(nm); dp = np.empty(nm); frozen = False
        for i in range(w - 1, w + n):
            if frozen:
                if i < w + n - 1: x[i + 1] = x[i]; out[0, t, i + 1 - w] = x[i]
                if i >= w:
                    for q in range(1, no): out[q, t, i - w] = out[q, t, max(i - w - 1, 0)]
                continue
            for a in range(k): uni(x[i - a * s], kind, Q, period, p[a * nu:(a + 1) * nu], dp[a * nu:(a + 1) * nu])
            for q in range(no):
                if q == 0 and i == w + n - 1: continue
                if q > 0 and i < w: continue
                f = c0[q]
                for a in range(nm):
                    g = V[q, a]
                    for b in range(a, nm): g += M[q, a, b] * p[b]
                    f += p[a] * g
                if q > 0: out[q, t, i - w] = min(max(f, -nu_th), nu_th)
                else:
                    v = x[i] + h * f
                    if not (abs(v) <= nu_th): esc[t] = (i + 2 - w) * h; v = nu_th if not (v < 0) else -nu_th; frozen = True
                    x[i + 1] = v; out[0, t, i + 1 - w] = v
    return out, esc

# ---------- 3. RCKAN: random leaky reservoir + KAN readout ----------
# readout: f = c + sum_i phi_i(q_i),  q = [reservoir states (scaled to their training range), x(t)],
# phi_i(q) = a_i q + b_i SiLU(q) + sum_j c_ij B_j(q)   (cubic B-splines, 5 grid intervals on [-1, 1])
GRID = 5; NB = GRID + 3; NF = 2 + NB
@nb.njit
def phi_terms(q, f, df):
    """The 2 + 8 one-variable KAN terms at q and their derivatives."""
    e = 1 / (1 + np.exp(-q)); f[0] = q; df[0] = 1.0; f[1] = q * e; df[1] = e + q * e * (1 - e); f[2:] = 0.0; df[2:] = 0.0
    inside = -1.0 <= q < 1.0; z = (min(max(q, -1.0), 1 - 1e-12) + 1) / 2 * GRID; j = int(z); s = z - j; c = GRID / 2 if inside else 0.0
    f[2 + j] = (1 - s) ** 3 / 6; f[3 + j] = (3 * s ** 3 - 6 * s * s + 4) / 6; f[4 + j] = (-3 * s ** 3 + 3 * s * s + 3 * s + 1) / 6; f[5 + j] = s ** 3 / 6
    df[2 + j] = -(1 - s) ** 2 / 2 * c; df[3 + j] = (3 * s * s - 4 * s) / 2 * c; df[4 + j] = (-3 * s * s + 2 * s + 1) / 2 * c; df[5 + j] = s * s / 2 * c

@nb.njit
def res_step(r, u, ip, ix, dat, win, bias, a, new):
    for i in range(len(r)):
        g = win[i] * u + bias[i]
        for c in range(ip[i], ip[i + 1]): g += dat[c] * r[ix[c]]
        new[i] = (1 - a) * r[i] + a * np.tanh(g)

@nb.njit
def res_drive(u, ip, ix, dat, win, bias, a):
    N = len(win); R = np.empty((len(u), N)); r = np.zeros(N); new = np.empty(N)
    for t in range(len(u)):
        res_step(r, u[t], ip, ix, dat, win, bias, a, new); r[:] = new; R[t] = r
    return R

@nb.njit(parallel=True)
def rckan_matrix(Q_, dQ, deriv):
    """Features [1, terms of every q_i]; derivative with respect to the present value x(t), which enters through dq_i/dx."""
    n, m = Q_.shape; F = np.empty((n, 1 + NF * m)); G = np.zeros((n, 1 + NF * m) if deriv else (1, 1))
    for t in nb.prange(n):
        f = np.empty(NF); df = np.empty(NF); F[t, 0] = 1.0
        for i in range(m):
            phi_terms(Q_[t, i], f, df); F[t, 1 + NF * i:1 + NF * (i + 1)] = f
            if deriv: G[t, 1 + NF * i:1 + NF * (i + 1)] = df * dQ[t, i]
    return F, G

class Reservoir:
    def __init__(self, S, seed=1):
        N = S["N"]; g = np.random.default_rng(seed); A = g.uniform(-1, 1, (N, N)) * (g.random((N, N)) < 0.05)
        A *= S["rho"] / np.max(np.abs(np.linalg.eigvals(A)))
        self.win, self.bias, self.a, self.N = g.uniform(-S["sigma"], S["sigma"], N), g.uniform(-0.2, 0.2, N), S["leak"], N
        self.ip = np.concatenate([[0], np.cumsum((A != 0).sum(1))]); self.ix = np.nonzero(A)[1]; self.dat = A[A != 0]
        self.args = (self.ip, self.ix, self.dat, self.win, self.bias, self.a)
    def states(self, u, fit=False):
        """q(t) = [scaled r(t), u(t)] and dq/du(t)."""
        R = res_drive(u, *self.args)
        if fit: lo, hi = R[200:].min(0), R[200:].max(0); self.c, self.w = (lo + hi) / 2, (hi - lo) / 2 / 0.98
        prev = np.vstack([np.zeros(self.N), R[:-1]]); g = (R - (1 - self.a) * prev) / self.a                     # tanh(...)
        return np.hstack([(R - self.c) / self.w, u[:, None]]), np.hstack([self.a * (1 - g * g) * self.win / self.w, np.ones((len(u), 1))])

@nb.njit(parallel=True)
def rckan_free_run(U0, n, h, W, ip, ix, dat, win, bias, a, cen, wid, nu_th):
    nT, w = U0.shape; N = len(win); no = len(W); out = np.empty((no, nT, n)); esc = -np.ones(nT)
    for t in nb.prange(nT):
        r = np.zeros(N); new = np.empty(N); f = np.empty(NF); df = np.empty(NF); y = np.empty(no); frozen = False
        for i in range(w - 1): res_step(r, U0[t, i], ip, ix, dat, win, bias, a, new); r[:] = new
        v = U0[t, w - 1]
        for i in range(-1, n):
            if frozen:
                if i + 1 < n: out[0, t, i + 1] = v
                if i >= 0: out[1:, t, i] = out[1:, t, max(i - 1, 0)]
                continue
            res_step(r, v, ip, ix, dat, win, bias, a, new); r[:] = new; y[:] = W[:, 0]
            for c in range(N + 1):
                phi_terms((r[c] - cen[c]) / wid[c] if c < N else v, f, df)
                for q in range(no):
                    s = 0.0
                    for l in range(NF): s += W[q, 1 + NF * c + l] * f[l]
                    y[q] += s
            if i >= 0:
                for q in range(1, no): out[q, t, i] = min(max(y[q], -nu_th), nu_th)
            if i + 1 < n:
                v = v + h * y[0]
                if not (abs(v) <= nu_th): esc[t] = (i + 2) * h; v = nu_th if not (v < 0) else -nu_th; frozen = True
                out[0, t, i + 1] = v
    return out, esc

# ---------- 4. Delays, ridge training and the stability condition W.C = lambda (Pyragas & Pyragas 2026, Eqs. 1-18) ----------
def delay_matrix(Z, k, s, h):
    """r(t) = [Z(t), Z(t-tau), ...] (Eq. 1) and D(t) = (Z(t+h) - Z(t)) / h."""
    nw = (k - 1) * s; L = len(Z)
    return np.stack([Z[nw - j * s: L - 1 - j * s] for j in range(k)], 1), (Z[nw + 1:] - Z[nw:-1]) / h

def solve_ridge(A, b, beta):
    return np.linalg.solve(A + beta * np.eye(len(b)), b)                           # Eqs. 6-7

def solve_constrained(A, b, C, beta, lam):
    """Ridge + Lagrange constraint  W.C = lambda_perp  (Eqs. 15-18)."""
    d = len(b); Al = np.zeros((d + 1, d + 1))
    Al[:d, :d] = A + beta * np.eye(d); Al[:d, d] = C; Al[d, :d] = C
    return np.linalg.solve(Al, np.append(b, lam))[:d]

class Normaliser:
    """Linear map of the TRAINING range onto [-0.98, 0.98]; symmetric about 0 for Lorenz x and y."""
    def __init__(self, x, symmetric):
        self.c = 0.0 if symmetric else (x.max() + x.min()) / 2
        self.w = np.abs(x).max() if symmetric else (x.max() - x.min()) / 2
    def __call__(self, x): return 0.98 * (x - self.c) / self.w
    def inverse(self, u): return u / 0.98 * self.w + self.c

def make_data(S):
    """One long run: transient | training | gap | validation starts | test starts."""
    n = lambda t: int(round(t / S["h"]))
    n_test_len = (S["n_val"] + S["n_test"]) * n(S["gap"]) + n(S["t_pred"]) + 2000
    if S["which"] == LORENZ_MAP:
        z = lorenz_maxima(np.array(S["v0"], float), S["p"], S["dt"], int(S["t_trans"] / S["dt"]), n(S["t_train"]) + n_test_len)
        return z[:n(S["t_train"])], z[n(S["t_train"]):]
    every = int(round(S["h"] / S["dt"])); p = S["p"]
    v = np.array(S["v0"], float)
    _, v = simulate(S["which"], v, p, S["dt"], every, n(S["t_trans"]))
    train, v = simulate(S["which"], v, p, S["dt"], every, n(S["t_train"]))
    test, _ = simulate(S["which"], v, p, S["dt"], every, n_test_len)
    return train, test

def errors(nu, esc, U, w, S):
    """T_vp: first time |nu-u|/2 > 0.01 (paper). NRMSE over the first `t_err`. Times in units of t (flow) or iterates (map)."""
    h = S["h"]; p, u = nu[:, w:], U[:, w:]; bad = np.abs(p - u) / 2 > 0.01
    Tvp = np.where(bad.any(1), (bad.argmax(1) + 1) * h, p.shape[1] * h)
    ne = int(round(S["t_err"] / h)); rm = np.sqrt(np.mean((p[:, :ne] - u[:, :ne]) ** 2, 1)) / np.std(U)
    return dict(Tvp=Tvp, nrmse=rm, esc=esc)

# ---------- 5. Four methods on one model ----------
def gram_blocks(make, n, Y, chunk=4000):
    """A = F'F, B = F'Y and C = mean of O'(t) (derivative with respect to the present value of x)."""
    A = B = C = 0
    for i in range(0, n, chunk):
        F, G = make(slice(i, min(i + chunk, n))); A = A + F.T @ F; B = B + F.T @ Y[i:i + chunk]; C = C + G.sum(0)
    return A, B, C / n

def run_system(name, S):
    """KARC, Hybrid KARC, RCKAN and Hybrid RCKAN. Only x is given to the forecast; y, z (phi) are read from the same features."""
    t0 = time.time(); h = S["h"]; w = S["warm"]; comps = S["comps"]; nc = len(comps); is_map = S["which"] < 0
    train, test = make_data(S); norms = [Normaliser(train[:, c], S["sym"][c]) for c in range(nc)]
    Z = [norms[c](train[:, c]) for c in range(nc)]; V = [norms[c](test[:, c]) for c in range(nc)]
    n = int(round(S["t_pred"] / h)); g = int(round(S["gap"] / h)); nv, nt = S["n_val"], S["n_test"]
    seg = [np.stack([v[i * g:i * g + w + n] for i in range(nv + nt)]) for v in V]; val, tst = slice(0, nv), slice(nv, nv + nt)
    tgt = (lambda l: np.exp(l) - 1) if is_map else (lambda l: l)                   # map: mean multiplier 1 + W.C = exp(lambda)
    rows, pred, fits = [], {}, []
    def family(label, A, B, C, beta, forecast):
        solve = lambda lam: solve_ridge(A, B[:, 0], beta) if lam is None else solve_constrained(A, B[:, 0], C, beta, tgt(lam))
        Wr = [solve_ridge(A, B[:, c], beta) for c in range(1, nc)]                 # readouts of y, z, phi
        best = None; lp = solve(None) @ C
        for lam in S["lambdas"]:                                                   # lambda chosen on VALIDATION starts only
            o, esc = forecast([solve(lam)], seg[0][val][:, :w], n); e = errors(np.hstack([seg[0][val][:, :w], o[0]]), esc, seg[0][val], w, S)
            sc = (-np.mean(esc >= 0), np.median(e["Tvp"])); print(f"   {label}: validation lambda = {lam:5.1f}: median T_vp(x) = {sc[1]:7.2f}, escaped {-100 * sc[0]:.0f}%")
            if best is None or sc > best[0]: best = (sc, lam)
        for m, lam in ((label, None), ("Hybrid " + label, best[1])):
            W = solve(lam); o, esc = forecast([W] + Wr, seg[0][tst][:, :w], n); pred[m] = list(o)
            for c in range(nc):
                e = errors(np.hstack([seg[c][tst][:, :w], o[c]]), esc, seg[c][tst], w, S)
                rows.append(dict(system=name, method=m, component=comps[c], lambda_perp=np.nan if lam is None else lam, W_dot_C=W @ C, median_Tvp=np.median(e["Tvp"]),
                                 Tvp_q1=np.percentile(e["Tvp"], 25), Tvp_q3=np.percentile(e["Tvp"], 75), median_NRMSE=np.median(e["nrmse"]),
                                 escaped_pct=100 * np.mean(esc >= 0), Tvp_all=e["Tvp"]))
        print(f"   {label}: W.C without the condition = {lp:+.2f}, chosen lambda = {best[1]}")
    # --- KARC: Fourier basis of the delay vector
    P = dict(S, **S["karc"]); K = KARC(P); k, s = P["k"], P["s"]; XX, D = delay_matrix(Z[0], k, s, h); q0 = (k - 1) * s
    Y = np.stack([D] + [Z[c][q0:-1] for c in range(1, nc)], 1); A, B, C = gram_blocks(lambda q: K.matrix(XX[q], True), len(XX), Y)
    def fk(Ws, U0, n):
        c0, v, M = zip(*[K.pack(W) for W in Ws]); return karc_free_run(np.ascontiguousarray(U0[:, -q0 - 1:]), n, k, s, h, K.kind, K.Q, K.period, K.nu, np.array(c0), np.array(v), np.array(M), 2.0)
    family("KARC", A, B, C, P["beta"], fk); print(f"   KARC: {K.d} features ({time.time() - t0:.0f} s)")
    # --- RCKAN: reservoir + KAN readout
    P = dict(S, **S["rckan"]); R = Reservoir(P); q, dq = R.states(Z[0][:-1], True); q, dq = q[w:], dq[w:]
    Y = np.stack([((Z[0][1:] - Z[0][:-1]) / h)[w:]] + [Z[c][w:-1] for c in range(1, nc)], 1)
    A, B, C = gram_blocks(lambda i: rckan_matrix(q[i], dq[i], True), len(q), Y)
    lin = np.r_[0, 1 + NF * np.arange(R.N + 1)]; F = rckan_matrix(q[:4000], dq[:4000], False)[0]   # does the KAN part help? linear readout for comparison
    e1 = F[:, lin] @ solve_ridge(A[np.ix_(lin, lin)], B[lin, 0], P["beta"]) - Y[:4000, 0]; e2 = F @ solve_ridge(A, B[:, 0], P["beta"]) - Y[:4000, 0]
    print(f"   RCKAN: training error of dx/dt, linear readout {e1.std() / Y[:4000, 0].std():.1e}, KAN readout {e2.std() / Y[:4000, 0].std():.1e}")
    family("RCKAN", A, B, C, P["beta"], lambda Ws, U0, n: rckan_free_run(np.ascontiguousarray(U0), n, h, np.array(Ws), *R.args, R.c, R.w, 2.0))
    print(f"{name}: done in {time.time() - t0:.0f} s")
    return dict(S=S, name=name, rows=rows, pred=pred, truth=[x[tst][:, w:] for x in seg], norms=norms)

# ---------- 6. Figures: one per method ----------
COL = {"KARC": "#9C5B00", "Hybrid KARC": "#B3288A", "RCKAN": "#0072B2", "Hybrid RCKAN": "#00785A"}
METHODS = list(COL)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
def one_run(r, m):
    """True and predicted series of one method in original units; the free run is cut where it escapes."""
    S = r["S"]; inv = [q.inverse for q in r["norms"]]; nc = len(S["comps"])
    row = lambda k, q: [d for d in r["rows"] if d["method"] == k and d["component"] == q][0]
    ref = row("Hybrid KARC", "x")["Tvp_all"]; i = int(np.argsort(ref)[len(ref) // 2])       # same test start for all methods
    out = np.abs(r["pred"][m][0][i]) >= 2; end = int(out.argmax()) if out.any() else len(out)
    return ([inv[c](r["truth"][c][i]) for c in range(nc)], [inv[c](r["pred"][m][c][i][:end]) for c in range(nc)],
            [row(m, q)["Tvp_all"][i] for q in S["comps"]], end * S["h"] if out.any() else None)

def plot_method(r, m):
    """One figure per method: all components on top; phase space and phase portrait, true and predicted, below."""
    S = r["S"]; comps = S["comps"]; nc = len(comps); h = S["h"]; is_map = S["which"] < 0; col = COL[m]
    U, Q, T, t_esc = one_run(r, m); n = int(round(S["t_show"] / h)); nph = int(round(S["t_phase"] / h))
    fig = plt.figure(figsize=(15, 1.75 * nc + 5.2) if not is_map else (15, 8), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.75 * nc, 4.4] if not is_map else [3, 4.4])
    ax = np.atleast_1d(top.subplots(nc, 1, sharex=True)); st = dict(marker="o", ms=3) if is_map else {}
    lim = [(u.min() - 0.12 * np.ptp(u), u.max() + 0.12 * np.ptp(u)) for u in U]
    for c, a in enumerate(ax):
        u, p = U[c][:n], Q[c][:n]
        a.plot(np.arange(1, len(u) + 1) * h, u, color="0.15", lw=0.9, label="true", **st)
        a.plot(np.arange(1, len(p) + 1) * h, p, color=col, lw=0.9, ls="--", label="predicted", **st)
        if T is not None and T[c] < S["t_show"]: a.axvline(T[c], color="0.45", lw=1.2, ls=":", label="end of valid forecast")
        a.set_ylabel(comps[c], fontsize=11); a.set_ylim(lim[c]); a.set_xlim(0, S["t_show"])
    ax[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=9, borderaxespad=0.2)
    ax[-1].set_xlabel("iterates" if is_map else "time after forecast start")
    how = f"driven by data, {S['s'] * h:g} ahead" if T is None else "free run" + (f", escapes at t = {t_esc:g}" if t_esc else "")
    fig.suptitle(f"{S['title']}   |   {m} ({how})", fontsize=13, x=0.01, ha="left", color=col)
    if is_map:                                                       # cobweb and return map, as in All_five_models
        b = bot.subplots(1, 3); g = np.linspace(0, 1, 400); rr = S["p"][0]
        for a, (s, cc, lab) in zip(b, [(U[0], "0.35", "true"), (Q[0], col, "predicted")]):
            a.plot(g, rr * g * (1 - g), "k", lw=1); a.plot(g, g, "k--", lw=0.8); cx = np.repeat(s[:60], 2); a.plot(cx[:-1], cx[1:], color=cc, lw=0.7)
            a.set_title(f"cobweb, {lab} (60 iterates)", loc="left"); a.set_xlabel("x(n)"); a.set_ylabel("x(n+1)")
        b[2].plot(U[0][:-1], U[0][1:], "o", color="0.7", ms=6, label="true"); b[2].plot(Q[0][:-1], Q[0][1:], ".", color=col, ms=4, label="predicted")
        b[2].set_title("phase space (return map)", loc="left"); b[2].set_xlabel("x(n)"); b[2].set_ylabel("x(n+1)"); b[2].legend(frameon=False)
    else:
        j = comps.index("phi") if "phi" in comps else 2              # portrait: x against z (against phi for the magnetic model)
        gs = bot.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1, 1])
        for q, (D, cc, lab) in enumerate([(U, "0.25", "true"), (Q, col, "predicted")]):
            a = bot.add_subplot(gs[0, q], projection="3d"); V3 = np.array([D[c][:nph] for c in range(3)])
            V3[:, np.any([(V3[c] < lim[c][0]) | (V3[c] > lim[c][1]) for c in range(3)], axis=0)] = np.nan      # hide what leaves the box
            a.plot(*V3, color=cc, lw=0.5)
            a.set(xlim=lim[0], ylim=lim[1], zlim=lim[2], xlabel="x", ylabel="y"); a.set_zlabel("z"); a.set_title(f"phase space, {lab}", color=cc); a.tick_params(labelsize=7)
            a.set_box_aspect(None, zoom=0.8); a.zaxis.labelpad = -2
            if q and t_esc: a.text2D(0.5, 0.02, f"only until the escape at t = {t_esc:g}", transform=a.transAxes, ha="center", fontsize=9, color=cc)
            a = bot.add_subplot(gs[0, 2 + q]); a.plot(D[j][:nph], D[0][:nph], color=cc, lw=0.5)
            a.set(xlim=lim[j], ylim=lim[0], xlabel=comps[j], ylabel="x"); a.set_title(f"phase portrait, {lab}", color=cc, loc="left")
    fig.savefig(f"{OUT}/{r['name']}_{m.replace(' ', '_')}.png", dpi=150); plt.show()

def plot_methods(r):
    for m in METHODS: plot_method(r, m)


def z_maxima(z):
    """Maxima of a sampled z(t), refined with a parabola (peaks() of All_five_models.ipynb)."""
    i = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1; a, b, c = z[i - 1], z[i], z[i + 1]
    return b - (a - c) ** 2 / (8 * (a - 2 * b + c))

def plot_lorenz_map(r, n_show=40):
    """Lorenz map from the PREDICTED z(t): return map (top) and the sequence z_max(n) (bottom)."""
    S = r["S"]; inv = r["norms"][2].inverse; ref = [q for q in r["rows"] if q["method"] == "Hybrid KARC" and q["component"] == "x"][0]["Tvp_all"]
    i = int(np.argsort(ref)[len(ref) // 2]); fig, ax = plt.subplots(2, 4, figsize=(14, 7), layout="constrained", sharey=True)
    for a, m in enumerate(METHODS):
        driven = False
        if driven: p, u = r["pred"][m][2], r["truth_as"][2]
        else:
            p, u, x = r["pred"][m][2][i], r["truth"][2][i], r["pred"][m][0][i]; out = np.abs(x) >= 2
            if out.any(): p = p[:max(out.argmax() - 1, 3)]                         # nothing after the escape
        zp, zu = z_maxima(inv(p)), z_maxima(inv(u))
        ax[0, a].plot(zu[:-1], zu[1:], ".", color="0.7", ms=5, label=f"true ({len(zu) - 1} points)")
        ax[0, a].plot(zp[:-1], zp[1:], ".", color=COL[m], ms=2.5, label=f"predicted ({max(len(zp) - 1, 0)} points)")
        ax[0, a].set_title(m + (" (driven by data)" if driven else " (free run)"), fontsize=10, loc="left", color=COL[m])
        ax[0, a].set_xlabel("z_max(n)"); ax[0, a].legend(frameon=False, fontsize=8, loc="upper left"); ax[0, a].set_xlim(27, 51)
        ax[1, a].plot(np.arange(1, len(zu[:n_show]) + 1), zu[:n_show], "o-", color="0.35", mfc="none", ms=5, lw=0.7, label="true")
        ax[1, a].plot(np.arange(1, len(zp[:n_show]) + 1), zp[:n_show], "x--", color=COL[m], ms=5, lw=0.7, label="predicted")
        ax[1, a].set_xlabel("n (number of the maximum)"); ax[1, a].legend(frameon=False, fontsize=8, ncol=2, loc="upper right"); ax[1, a].set_ylim(27, 53)
    ax[0, 0].set_ylabel("z_max(n+1)"); ax[1, 0].set_ylabel("z_max(n)")
    fig.suptitle("4. Lorenz map from the predicted z(t)", fontsize=11, x=0.01, ha="left"); fig.savefig(f"{OUT}/lorenz_map.png"); plt.show()

# ---------- 7. Settings of the five models ----------
from pathlib import Path
OUT = Path('.')
QUICK = False                       # True: fast check with short data (not for results)
T_SHOW = 2000                       # HR forecasts and plots run from 0 to T_SHOW
FOURIER = dict(basis="fourier", k=6)
RES = dict(N=300, rho=0.9, sigma=1.0)
# Basis period, number of harmonics Q, delay s, ridge beta and leak were chosen on the validation starts.
def hr(title, p, v0, comps, karc, rckan, **kw):
    S = dict(title=title, which=HR, p=p, v0=v0, dt=0.01, h=0.05, comps=comps, sym=[False] * len(comps), t_trans=2000, t_train=2000, t_pred=T_SHOW, t_err=100,
             t_show=T_SHOW, t_phase=T_SHOW, gap=150, n_val=10, n_test=30, warm=500, s=20, karc=dict(FOURIER, **karc), rckan=dict(RES, **rckan), lambdas=[-0.2, -0.5, -1, -2, -3])
    S.update(kw); return S
SYSTEMS = {
    "hr_classical": hr("1. Classical HR", hr_par(), [-1.6, -10, 2, 0], ["x", "y", "z"], dict(Q=4, period=6.0, s=20, beta=1e-8), dict(leak=0.1, beta=1e-8)),
    "hr_bluesky":   hr("2. HR + blue-sky", hr_par(c=-3.0, xR=-1.4, r=0.002, I=5.0, alpha=0.0083, z0=0.9, w=0.03), [-1, -5, 1, 0], ["x", "y", "z"],
                       dict(Q=4, period=6.0, s=10, beta=1e-8), dict(leak=0.1, beta=1e-8), t_trans=5000, t_train=3000),
    "hr_magnetic":  hr("3. HR + magnetic flux", hr_par(m_alpha=0.1, m_beta=0.02, k1=0.4, k=0.9, k2=0.5), [-1.6, -10, 2, 0], ["x", "y", "z", "phi"],
                       dict(Q=4, period=3.0, s=20, beta=1e-8), dict(leak=0.1, beta=1e-8)),
    "lorenz": dict(title="4. Lorenz system", which=LORENZ, p=LORENZ_PAR, v0=[1, 1, 1, 0], dt=0.005, h=0.01, comps=["x", "y", "z"], sym=[True, True, False],
                   t_trans=100, t_train=300, t_pred=500, t_err=1 / 0.906, t_show=30, t_phase=200, gap=20, n_val=10, n_test=30, warm=500, s=15,
                   karc=dict(FOURIER, Q=5, period=3.0, beta=1e-7), rckan=dict(RES, leak=0.3, beta=1e-10), lambdas=[-3, -6, -9, -12, -16]),
    "logistic": dict(title="5. Logistic map, r = 3.9", which=LOGISTIC, p=np.array([3.9]), v0=[0.2, 0, 0, 0], dt=1.0, h=1.0, comps=["x"], sym=[False],
                     t_trans=1000, t_train=2000, t_pred=200, t_err=10, t_show=150, t_phase=200, gap=50, n_val=10, n_test=30, warm=100, s=1,
                     karc=dict(basis="fourier", k=2, Q=4, period=3.0, beta=1e-10), rckan=dict(N=300, rho=0.1, sigma=1.0, leak=1.0, beta=1e-10), lambdas=[-0.5, -1, -2, -3]),
}
if QUICK:
    for S in SYSTEMS.values():
        if S["which"] == HR: S.update(t_train=800, n_val=3, n_test=4)



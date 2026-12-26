"""NGRC, NGRC-Ch, AS-NGRC-Ch and Hybrid NGRC-Ch on five models.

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

# ---------- 2. Polynomial features (monomial = NGRC, Chebyshev = NGRC-Ch) ----------
def exponent_table(k, degrees):
    """Exponent tuples (e_1..e_k) for degree 0 and every degree listed (paper Eqs. 3-4)."""
    def comps(k, deg):
        if k == 1:
            yield (deg,); return
        for e in range(deg, -1, -1):
            for rest in comps(k - 1, deg - e): yield (e,) + rest
    return np.array([c for d in [0] + list(degrees) for c in comps(k, d)], dtype=np.int64)

def basis_tables(X, m, cheb, deriv=False):
    T = np.empty((m + 1,) + X.shape); T[0] = 1.0; T[1] = X
    for e in range(2, m + 1): T[e] = 2 * X * T[e - 1] - T[e - 2] if cheb else X * T[e - 1]
    if not deriv: return T, None
    x = X[:, 0]; dT = np.zeros((m + 1, len(x))); dT[1] = 1.0
    for e in range(2, m + 1):
        dT[e] = 2 * T[e - 1, :, 0] + 2 * x * dT[e - 1] - dT[e - 2] if cheb else e * T[e - 1, :, 0]
    return T, dT

def features(X, E, cheb, deriv=False):
    """O (n, d); with deriv=True also O' = dO/d nu(t) (paper Eq. 12)."""
    T, dT = basis_tables(X, int(E.max()), cheb, deriv)
    G = np.ones((len(X), len(E)))
    for j in range(1, X.shape[1]): G *= T[E[:, j], :, j].T
    F = G * T[E[:, 0], :, 0].T
    return (F, G * dT[E[:, 0]].T) if deriv else F

# ---------- 3. Training ----------
def delay_matrix(Z, k, s, h):
    """r(t) = [Z(t), Z(t-tau), ...] (Eq. 1) and D(t) = (Z(t+h) - Z(t)) / h."""
    nw = (k - 1) * s; L = len(Z)
    return np.stack([Z[nw - j * s: L - 1 - j * s] for j in range(k)], 1), (Z[nw + 1:] - Z[nw:-1]) / h

def gram(XX, D, E, cheb, deriv=False, pointwise=False, chunk=4000):
    d = len(E); A = np.zeros((d, d)); b = np.zeros(d); C = np.zeros(d); GG = np.zeros((d, d)) if pointwise else None
    for i in range(0, len(XX), chunk):
        if deriv:
            F, G = features(XX[i:i + chunk], E, cheb, True); C += G.sum(0)
            if pointwise: GG += G.T @ G
        else: F = features(XX[i:i + chunk], E, cheb)
        A += F.T @ F; b += F.T @ D[i:i + chunk]
    return A, b, C / len(XX), GG

def solve_ridge(A, b, beta):
    return np.linalg.solve(A + beta * np.eye(len(b)), b)                           # Eqs. 6-7

def solve_constrained(A, b, C, beta, lam):
    """Ridge + Lagrange constraint  W.C = lambda_perp  (Eqs. 15-18)."""
    d = len(b); Al = np.zeros((d + 1, d + 1))
    Al[:d, :d] = A + beta * np.eye(d); Al[:d, d] = C; Al[d, :d] = C
    return np.linalg.solve(Al, np.append(b, lam))[:d]

def solve_pointwise(A, b, C, GG, n, beta, lam):
    """MAPS ONLY (not in the paper): push the multiplier 1 + W.O' to exp(lambda) at every training point."""
    q = np.exp(lam)
    return np.linalg.solve(A + beta * np.eye(len(b)) + GG, b + (q - 1) * C * n)

# ---------- 4. Fast evaluation of W.O and the two prediction modes ----------
def build_program(W, E):
    """Order the terms as a prefix tree so that products are reused (same value as features(X) @ W)."""
    k = E.shape[1]; order = np.lexsort(E.T[::-1]); lev, ex, cf = [], [], []; prev = None
    for q in order:
        e = tuple(E[q]); s = 0
        if prev is not None:
            while e[s] == prev[s]: s += 1
        for l in range(s, k): lev.append(l); ex.append(e[l]); cf.append(W[q] if l == k - 1 else 0.0)
        prev = e
    return np.array(lev), np.array(ex), np.array(cf, float)

@nb.njit
def eval_poly(x, m, cheb, lev, ex, cf, T, P):
    k = len(x)
    for j in range(k):
        T[j, 0] = 1.0; T[j, 1] = x[j]
        for e in range(2, m + 1): T[j, e] = 2 * x[j] * T[j, e - 1] - T[j, e - 2] if cheb else x[j] * T[j, e - 1]
    acc = 0.0
    for q in range(len(lev)):
        l = lev[q]; v = T[l, ex[q]]
        if l > 0: v *= P[l - 1]
        P[l] = v
        if l == k - 1: acc += cf[q] * v
    return acc

@nb.njit(parallel=True)
def run_autonomous(U0, n_steps, k, s, h, m, cheb, lev, ex, cf, nu_th):
    """Closed loop: nu(t+h) = nu(t) + h W.O[nu(t), nu(t-tau), ...] (Eqs. 8-9).
    A run that leaves |nu| <= nu_th is frozen at +-nu_th, so later errors stay large and finite."""
    nT, w = U0.shape; nu = np.empty((nT, w + n_steps)); esc = -np.ones(nT)
    for t in nb.prange(nT):
        T = np.empty((k, m + 1)); P = np.empty(k); x = np.empty(k)
        nu[t, :w] = U0[t]
        for i in range(w - 1, w - 1 + n_steps):
            if esc[t] >= 0: nu[t, i + 1] = nu[t, i]; continue
            for j in range(k): x[j] = nu[t, i - j * s]
            v = x[0] + h * eval_poly(x, m, cheb, lev, ex, cf, T, P)
            if not (abs(v) <= nu_th):
                esc[t] = (i + 2 - w) * h; v = nu_th if not (v < 0) else -nu_th
            nu[t, i + 1] = v
    return nu, esc

@nb.njit
def run_as_chain(u, n_chain, k, s, h, m, cheb, lev, ex, cf, nu_th):
    """Driven slaves in series (Eq. 11). Slave j gets nothing newer than u(t - j tau): it predicts j tau ahead."""
    L = len(u); nw = (k - 1) * s; nu = np.empty((n_chain, L)); start = n_chain * nw
    T = np.empty((k, m + 1)); P = np.empty(k); x = np.empty(k)
    for c in range(n_chain): nu[c, :start + 1] = u[:start + 1]
    for i in range(start, L - 1):
        for c in range(n_chain):
            x[0] = nu[c, i]
            for j in range(1, k): x[j] = u[i - j * s] if c == 0 else nu[c - 1, i - j * s]
            nu[c, i + 1] = min(max(x[0] + h * eval_poly(x, m, cheb, lev, ex, cf, T, P), -nu_th), nu_th)
    return nu

class Model:
    def __init__(self, W, E, cheb, P):
        self.W, self.E, self.cheb, self.P = W, E, cheb, P
        self.m = int(E.max()); self.prog = build_program(W, E)
    def free_run(self, U0, n):
        P = self.P; return run_autonomous(np.ascontiguousarray(U0), n, P["k"], P["s"], P["h"], self.m, self.cheb, *self.prog, 2.0)
    def driven(self, u, n_chain=3):
        P = self.P; return run_as_chain(u, n_chain, P["k"], P["s"], P["h"], self.m, self.cheb, *self.prog, 2.0)

# ---------- 5. Data and errors ----------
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

# ---------- 6. One experiment: four methods on one system ----------
@nb.njit(parallel=True)
def readout_runs(nu, k, s, w, m, cheb, lev, ex, cf):
    """y or z at every forecast step from the delay vector of the PREDICTED x."""
    nT, L = nu.shape; out = np.empty((nT, L - w))
    for t in nb.prange(nT):
        T = np.empty((k, m + 1)); P = np.empty(k); x = np.empty(k)
        for i in range(w, L):
            for j in range(k): x[j] = nu[t, i - j * s]
            out[t, i - w] = eval_poly(x, m, cheb, lev, ex, cf, T, P)
    return out

@nb.njit
def readout_chain(nu, u, c, k, s, m, cheb, lev, ex, cf, i0):
    """Same for slave c, whose delay vector is [nu_c(t), nu_(c-1)(t-tau), ...] (nu_0 = data)."""
    L = len(u); out = np.empty(L - i0); T = np.empty((k, m + 1)); P = np.empty(k); x = np.empty(k)
    for i in range(i0, L):
        x[0] = nu[c, i]
        for j in range(1, k): x[j] = u[i - j * s] if c == 0 else nu[c - 1, i - j * s]
        out[i - i0] = eval_poly(x, m, cheb, lev, ex, cf, T, P)
    return out

def run_system(name, S):
    """Train and test NGRC, NGRC-Ch, AS-NGRC-Ch and Hybrid NGRC-Ch. Input data: x only.
    y and z are used only as training targets of a linear readout of the same features."""
    t0 = time.time(); k, s, h, beta = S["k"], S["s"], S["h"], S["beta"]; w = (k - 1) * s + 1
    comps = S["comps"]; train, test = make_data(S)
    norms = [Normaliser(train[:, c], S["sym"][c]) for c in range(len(comps))]
    Z = [norms[c](train[:, c]) for c in range(len(comps))]; V = [norms[c](test[:, c]) for c in range(len(comps))]
    n = int(round(S["t_pred"] / h)); g = int(round(S["gap"] / h)); nv = S["n_val"]; nt = S["n_test"]
    seg = [np.stack([v[i * g:i * g + w + n] for i in range(nv + nt)]) for v in V]     # first nv = validation, rest = test
    XX, D = delay_matrix(Z[0], k, s, h); E = exponent_table(k, S["degrees"]); is_map = S["which"] < 0

    def train_readouts(cheb):
        R = {}
        for c in range(1, len(comps)):
            Er = exponent_table(k, S["degrees_read"][c]); y = Z[c][w - 1:-1]
            A, b, _, _ = gram(XX, y, Er, cheb); R[c] = Model(solve_ridge(A, b, beta), Er, cheb, S)
        return R
    def score(M, sel):
        nu, esc = M.free_run(seg[0][sel][:, :w], n); return nu, esc, errors(nu, esc, seg[0][sel], w, S)
    val, tst = slice(0, nv), slice(nv, nv + nt); rows, pred = [], {}
    def report(method, M, R, lam):
        nu, esc, e = score(M, tst); pred[method] = [nu[:, w:]]; vals = [e]
        for c in R:
            p = np.clip(readout_runs(nu, k, s, w, R[c].m, R[c].cheb, *R[c].prog), -2, 2)
            full = np.hstack([seg[c][tst][:, :w], p]); pred[method].append(p); vals.append(errors(full, esc, seg[c][tst], w, S))
        for c, e in enumerate(vals):
            rows.append(dict(system=name, method=method, component=comps[c], lambda_perp=lam, median_Tvp=np.median(e["Tvp"]),
                             Tvp_q1=np.percentile(e["Tvp"], 25), Tvp_q3=np.percentile(e["Tvp"], 75),
                             median_NRMSE=np.median(e["nrmse"]), escaped_pct=100 * np.mean(esc >= 0), Tvp_all=e["Tvp"]))
    # --- 1. NGRC (monomials)
    A, b, _, _ = gram(XX, D, E, False); report("NGRC", Model(solve_ridge(A, b, beta), E, False, S), train_readouts(False), np.nan)
    # --- 2. NGRC-Ch (Chebyshev)
    A, b, C, GG = gram(XX, D, E, True, True, is_map); R = train_readouts(True)
    report("NGRC-Ch", Model(solve_ridge(A, b, beta), E, True, S), R, np.nan)
    # --- 4. Hybrid: constrained weights, autonomous. lambda chosen on VALIDATION starts only.
    tgt = (lambda l: np.exp(l) - 1) if is_map else (lambda l: l)       # map: mean multiplier 1 + W.C = exp(lambda)
    best = None
    for lam in S["lambdas"]:
        M = Model(solve_constrained(A, b, C, beta, tgt(lam)), E, True, S); _, esc, e = score(M, val)
        sc = (-np.mean(esc >= 0), np.median(e["Tvp"]))
        print(f"   validation lambda = {lam:6.2f}: median T_vp(x) = {sc[1]:8.2f}, escaped {-100 * sc[0]:.0f}%")
        if best is None or sc > best[0]: best = (sc, lam, M)
    report("Hybrid NGRC-Ch", best[2], R, best[1])
    # --- 3. AS-NGRC-Ch: constrained weights, driven by data, slaves in series
    lam = S["lam_as"]; W = solve_pointwise(A, b, C, GG, len(XX), beta, lam) if is_map else solve_constrained(A, b, C, beta, lam)
    M = Model(W, E, True, S); L = int(round(S["t_drive"] / h)); off = int(round(S.get("drive_from", 0) / h)); Vd = [v[off:off + L] for v in V]; u = Vd[0].copy(); nu = M.driven(u, 3); i0 = L // 5
    rows_as = []; pred["AS-NGRC-Ch"] = []
    for c in range(3):
        for q in range(len(comps)):
            p = nu[c, i0:] if q == 0 else readout_chain(nu, u, c, k, s, R[q].m, True, *R[q].prog, i0)
            t = Vd[q][i0:]; er = np.abs(p - t) / 2
            rows_as.append(dict(system=name, method="AS-NGRC-Ch", component=comps[q], horizon=(c + 1) * s * h, lambda_perp=lam,
                                NRMSE=np.sqrt(np.mean((p - t) ** 2)) / np.std(t), max_error=er.max(), pct_time_below_0p01=100 * np.mean(er < 0.01)))
            if c == 0: pred["AS-NGRC-Ch"].append(p)
    print(f"{name}: done in {time.time() - t0:.0f} s")
    return dict(S=S, name=name, rows=rows, rows_as=rows_as, pred=pred, truth=[x[tst][:, w:] for x in seg],
                truth_as=[v[i0:] for v in Vd], norms=norms)

# ---------- 7. Figure: components in rows, methods in columns ----------
COL = {"NGRC": "#9C5B00", "NGRC-Ch": "#0072B2", "AS-NGRC-Ch": "#00785A", "Hybrid NGRC-Ch": "#B3288A"}
METHODS = list(COL)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
def plot_system(r):
    S = r["S"]; nc = len(S["comps"]); h = S["h"]; n = int(S["t_show"] / h); t = np.arange(1, n + 1) * h
    ref = [q for q in r["rows"] if q["method"] == "Hybrid NGRC-Ch" and q["component"] == "x"][0]["Tvp_all"]
    i = int(np.argsort(ref)[len(ref) // 2])                             # test start with the median hybrid T_vp
    fig, ax = plt.subplots(nc, 4, figsize=(13, 1.2 + 1.8 * nc), sharex=True, sharey="row", squeeze=False, layout="constrained")
    st = dict(marker=".", ms=4, lw=0.6) if S["which"] < 0 else dict(lw=1.0)
    for a, m in enumerate(METHODS):
        for c in range(nc):
            driven = m == "AS-NGRC-Ch"; inv = r["norms"][c].inverse
            u = r["truth_as"][c][:n] if driven else r["truth"][c][i, :n]; p = r["pred"][m][c][:n] if driven else r["pred"][m][c][i, :n]
            ax[c, a].plot(t, inv(u), color="0.15", label="true", **st); ax[c, a].plot(t, inv(p), color=COL[m], ls="--", label="predicted", **st)
            if not driven:
                T = [q for q in r["rows"] if q["method"] == m and q["component"] == S["comps"][c]][0]["Tvp_all"][i]
                if T < S["t_show"]: ax[c, a].axvline(T, color="0.45", lw=1, ls=":")
            lo, hi = inv(np.array([-1.0, 1.0])); ax[c, a].set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
            if a == 0: ax[c, a].set_ylabel(S["comps"][c])
        ax[0, a].set_title(m + (f"\ndriven by data, {S['s'] * h:g} ahead" if m == "AS-NGRC-Ch" else "\nfree run, only x history given"), fontsize=9, loc="left", color=COL[m])
    fig.supxlabel("iterates" if S["which"] < 0 else "time after forecast start", fontsize=9)
    fig.suptitle(f"{S['title']}: true (dark) and predicted (dashed colour); dotted line = end of valid forecast", fontsize=10, x=0.01, ha="left")
    fig.savefig(f"{OUT}/{r['name']}.png"); plt.show()

def plot_long(r):
    """Long window: one wide figure per component (x, y, z), one row per method."""
    S = r["S"]; h = S["h"]; n = int(round(S["t_show"] / h)); t = np.arange(1, n + 1) * h
    row = lambda m, q: [d for d in r["rows"] if d["method"] == m and d["component"] == q][0]
    ref = row("Hybrid NGRC-Ch", "x")["Tvp_all"]; i = int(np.argsort(ref)[len(ref) // 2])   # start with the median hybrid T_vp
    for c, q in enumerate(S["comps"]):
        fig, ax = plt.subplots(4, 1, figsize=(15, 9), sharex=True, sharey=True, layout="constrained"); inv = r["norms"][c].inverse
        for a, m in zip(ax, METHODS):
            driven = m == "AS-NGRC-Ch"
            u = r["truth_as"][c][:n] if driven else r["truth"][c][i, :n]; p = r["pred"][m][c][:n] if driven else r["pred"][m][c][i, :n]
            a.plot(t, inv(u), color="0.15", lw=0.9, label="true"); a.plot(t, inv(p), color=COL[m], lw=0.9, ls="--", label="predicted")
            note = f"driven by data, {S['s'] * h:g} ahead"
            if not driven:
                T = row(m, q)["Tvp_all"][i]; note = f"free run, valid until t = {T:.0f}"
                if T < S["t_show"]: a.axvline(T, color="0.45", lw=1.2, ls=":")
            a.set_title(f"{m} ({note})", fontsize=10, loc="left", color=COL[m]); a.set_ylabel(q)
            a.legend(loc="lower left", bbox_to_anchor=(0.84, 1.0), ncol=2, frameon=False, fontsize=8, borderaxespad=0)
        lo, hi = inv(np.array([-1.0, 1.0])); ax[0].set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo)); ax[0].set_xlim(0, S["t_show"])
        ax[-1].set_xlabel("time after forecast start"); fig.suptitle(f"{S['title']}: component {q}", fontsize=11, x=0.01, ha="left")
        fig.savefig(f"{OUT}/{r['name']}_{q}_0_{S['t_show']:g}.png"); plt.show()

def z_maxima(z):
    """Maxima of a sampled z(t), refined with a parabola (peaks() of All_five_models.ipynb)."""
    i = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1; a, b, c = z[i - 1], z[i], z[i + 1]
    return b - (a - c) ** 2 / (8 * (a - 2 * b + c))

def plot_lorenz_map(r, n_show=40):
    """Lorenz map from the PREDICTED z(t): return map (top) and the sequence z_max(n) (bottom)."""
    S = r["S"]; inv = r["norms"][2].inverse; ref = [q for q in r["rows"] if q["method"] == "Hybrid NGRC-Ch" and q["component"] == "x"][0]["Tvp_all"]
    i = int(np.argsort(ref)[len(ref) // 2]); fig, ax = plt.subplots(2, 4, figsize=(14, 7), layout="constrained", sharey=True)
    for a, m in enumerate(METHODS):
        driven = m == "AS-NGRC-Ch"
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

# ---------- 8. Settings of the five models ----------
from pathlib import Path
OUT = Path('.')
QUICK = False                       # True: fast check with smaller features (not for results)
T_SHOW = 2000                       # HR forecasts and plots run from 0 to T_SHOW
def hr(title, p, v0, comps="xyz", **kw):
    m = kw.pop("m", 8); degs = list(range(1, m + 1)); comps = list(comps) if isinstance(comps, str) else comps
    S = dict(title=title, which=HR, p=p, v0=v0, dt=0.01, h=0.05, comps=comps, sym=[False] * len(comps),
             t_trans=2000, t_train=2000, t_pred=T_SHOW, t_err=100, t_drive=1.3 * T_SHOW, t_show=T_SHOW, gap=150, n_val=10, n_test=30,
             k=6, s=20, degrees=degs, degrees_read={c: degs for c in range(1, len(comps))}, beta=1e-6, lambdas=[-0.2, -0.5, -1, -2, -3], lam_as=-1.0)
    S.update(kw); return S
SYSTEMS = {
    "hr_classical": hr("1. Classical HR", hr_par(), [-1.6, -10, 2, 0]),
    # Periodic bursts with a long silent phase: with the paper's beta = 1e-6 the free runs escaped. beta = 1e-4, m = 7 were chosen on validation data.
    "hr_bluesky":   hr("2. HR + blue-sky", hr_par(c=-3.0, xR=-1.4, r=0.002, I=5.0, alpha=0.0083, z0=0.9, w=0.03), [-1, -5, 1, 0], beta=1e-4, m=7, t_train=3000, t_trans=5000, drive_from=1500),
    "hr_magnetic":  hr("3. HR + magnetic flux", hr_par(m_alpha=0.1, m_beta=0.02, k1=0.4, k=0.9, k2=0.5), [-1.6, -10, 2, 0], comps=["x", "y", "z", "phi"]),
    # Lorenz is symmetric under (x, y, z) -> (-x, -y, z): x and y need odd degrees, z needs even degrees.
    "lorenz": dict(title="4. Lorenz system", which=LORENZ, p=LORENZ_PAR, v0=[1, 1, 1, 0], dt=0.005, h=0.01, comps=["x", "y", "z"], sym=[True, True, False],
                   t_trans=100, t_train=300, t_pred=500, t_err=1 / 0.906, t_drive=300, t_show=20, gap=20, n_val=10, n_test=30,
                   k=6, s=15, degrees=[1, 3, 5, 7], degrees_read={1: [1, 3, 5, 7], 2: [2, 4, 6]}, beta=1e-7, lambdas=[-12, -10, -9, -8, -7, -5, -3], lam_as=-9.0),
    "logistic": dict(title="5. Logistic map, r = 3.9", which=LOGISTIC, p=np.array([3.9]), v0=[0.2, 0, 0, 0], dt=1.0, h=1.0, comps=["x"], sym=[False],
                     t_trans=1000, t_train=2000, t_pred=200, t_err=10, t_drive=2000, t_show=100, gap=50, n_val=10, n_test=30,
                     k=2, s=1, degrees=[1, 2, 3, 4], degrees_read={}, beta=1e-10, lambdas=[-0.5, -1, -2, -3], lam_as=-1.2),
}
if QUICK:
    for S in SYSTEMS.values():
        if S["which"] == HR: S.update(k=4, degrees=[1, 2, 3, 4, 5], degrees_read={c: [1, 2, 3, 4, 5] for c in S["degrees_read"]}, n_val=4, n_test=6)

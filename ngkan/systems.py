"""Test systems: Lorenz-63, double scroll, three Hindmarsh-Rose neurons, logistic map, Ikeda map."""
import numpy as np
import numba as nb

LORENZ, DOUBLE_SCROLL, HR = 0, 1, 2


def lorenz_par(sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    return np.array([sigma, rho, beta])


def double_scroll_par(R1=1.2, R2=3.44, R4=0.193, beta=11.6, Ir=2.25e-5):
    return np.array([R1, R2, R4, beta, Ir])


def hr_par(a=1.0, b=3.0, c=1.0, d=5.0, s=4.0, x0=-1.6, r=0.006, I=3.25,
           eta=0.0, z0=0.9, w=0.03, alpha=0.1, beta=0.02, k1=0.0, k=0.9, k2=0.5):
    """eta = 0 removes the blue-sky term; k1 = 0 removes the magnetic-flux coupling."""
    return np.array([a, b, c, d, s, x0, r, I, eta, z0, w, alpha, beta, k1, k, k2])


@nb.njit(cache=True, fastmath=False)
def _rhs(which, v, p, o):
    if which == 0:
        o[0] = p[0] * (v[1] - v[0])
        o[1] = v[0] * (p[1] - v[2]) - v[1]
        o[2] = v[0] * v[1] - p[2] * v[2]
        o[3] = 0.0
    elif which == 1:
        dV = v[0] - v[1]
        g = dV / p[1] + 2 * p[4] * np.sinh(p[3] * dV)
        o[0] = v[0] / p[0] - g
        o[1] = g - v[2]
        o[2] = v[1] - p[2] * v[2]
        o[3] = 0.0
    else:
        x, y, z, f = v[0], v[1], v[2], v[3]
        o[0] = y - p[0] * x**3 + p[1] * x * x - z + p[7] - p[13] * (p[11] + 3 * p[12] * f * f) * x
        o[1] = p[2] - p[3] * x * x - y
        o[2] = p[6] * (p[4] * (x - p[5]) - z - p[8] / ((z - p[9]) ** 2 + p[10]))
        o[3] = p[14] * x - p[15] * f


@nb.njit(cache=True)
def _rk4(which, v, p, dt, a, b, c, d, w):
    _rhs(which, v, p, a)
    for i in range(4): w[i] = v[i] + 0.5 * dt * a[i]
    _rhs(which, w, p, b)
    for i in range(4): w[i] = v[i] + 0.5 * dt * b[i]
    _rhs(which, w, p, c)
    for i in range(4): w[i] = v[i] + dt * c[i]
    _rhs(which, w, p, d)
    for i in range(4): v[i] += dt / 6 * (a[i] + 2 * b[i] + 2 * c[i] + d[i])


@nb.njit(cache=True)
def integrate(which, v0, p, dt, every, n_out, n_skip=0):
    """RK4 trajectory: n_out samples, one every `every` steps, after n_skip discarded samples."""
    out = np.empty((n_out, 4))
    v = np.zeros(4); v[:len(v0)] = v0
    a, b, c, d, w = np.empty(4), np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    for i in range(-n_skip, n_out):
        if i >= 0: out[i] = v
        for _ in range(every): _rk4(which, v, p, dt, a, b, c, d, w)
    return out


@nb.njit(cache=True)
def largest_lyapunov(which, v0, p, dt, n_skip, n, m=50, eps=1e-8):
    """Benettin's two-trajectory estimate of the largest Lyapunov exponent."""
    a, b, c, d, t = np.empty(4), np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    v = np.zeros(4); v[:len(v0)] = v0
    for _ in range(n_skip): _rk4(which, v, p, dt, a, b, c, d, t)
    u = v.copy(); u[0] += eps; s = 0.0
    for i in range(n):
        _rk4(which, v, p, dt, a, b, c, d, t); _rk4(which, u, p, dt, a, b, c, d, t)
        if (i + 1) % m == 0:
            r = np.sqrt(((u - v) ** 2).sum()); s += np.log(r / eps); u = v + (u - v) * eps / r
    return s / (n * dt)


@nb.njit(cache=True)
def logistic(x0, r, n, n_skip=1000):
    x = x0; out = np.empty(n)
    for i in range(-n_skip, n):
        if i >= 0: out[i] = x
        x = r * x * (1 - x)
    return out


@nb.njit(cache=True)
def ikeda(v0, mu, n, n_skip=1000):
    x, y = v0; out = np.empty((n, 2))
    for i in range(-n_skip, n):
        if i >= 0: out[i, 0] = x; out[i, 1] = y
        f = 0.4 - 6.0 / (1.0 + x * x + y * y); c, s = np.cos(f), np.sin(f)
        x, y = 1 + mu * (x * c - y * s), mu * (x * s + y * c)
    return out


@nb.njit(cache=True)
def spike_intervals(which, v0, p, dt, n_skip, n, nmax, comp=0, thr=0.0, amplitude=False):
    """Intervals between maxima of one component above thr (or the maxima themselves)."""
    a, b, c, d, w = np.empty(4), np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    v = np.zeros(4); v[:len(v0)] = v0
    for _ in range(n_skip): _rk4(which, v, p, dt, a, b, c, d, w)
    q2 = v[comp]; q1 = q2; last = -1.0; out = np.empty(nmax); j = 0
    for i in range(n):
        _rk4(which, v, p, dt, a, b, c, d, w); q = v[comp]
        if q1 > q2 and q1 >= q and q1 > thr and j < nmax:
            if amplitude: out[j] = q1; j += 1
            elif last >= 0: out[j] = i * dt - last; j += 1
            last = i * dt
        q2 = q1; q1 = q
    return out[:j]


# name: (system, parameters, initial state, integration step, sampling step h, transient, components seen)
SYSTEMS = {
    "lorenz_x": dict(title="Lorenz-63, x only", which=LORENZ, p=lorenz_par(), v0=[1.0, 1, 1], dt=0.005, h=0.01, trans=100, comps=[0], odd=True),
    "hr_classical": dict(title="Hindmarsh-Rose", which=HR, p=hr_par(), v0=[-1.6, -10, 2, 0], dt=0.01, h=0.05, trans=2000, comps=[0], odd=False),
    "hr_bluesky": dict(title="HR + blue-sky term", which=HR, p=hr_par(c=-3.0, x0=-1.4, r=0.002, I=5.0, eta=0.0083), v0=[-1, -5, 1, 0], dt=0.01, h=0.05, trans=5000, comps=[0], odd=False),
    "hr_bluesky_chaotic": dict(title="HR + blue-sky term, chaotic", which=HR, p=hr_par(c=-3.0, x0=-1.4, r=0.0078, I=5.0, eta=0.079), v0=[0.1, 0, 0, 0], dt=0.01, h=0.05, trans=5000, comps=[0], odd=False),
    "hr_magnetic_strong": dict(title="HR + magnetic flux, I = 3.5, k1 = 1", which=HR, p=hr_par(I=3.5, k1=1.0), v0=[0.1, 0, 0, 0], dt=0.01, h=0.05, trans=5000, comps=[0], odd=False),
    "hr_magnetic": dict(title="HR + magnetic flux", which=HR, p=hr_par(k1=0.4), v0=[-1.6, -10, 2, 0], dt=0.01, h=0.05, trans=2000, comps=[0], odd=False),
    "lorenz_full": dict(title="Lorenz-63, full state", which=LORENZ, p=lorenz_par(), v0=[1.0, 1, 1], dt=0.005, h=0.025, trans=100, comps=[0, 1, 2], odd=False),
    "double_scroll": dict(title="Double scroll, full state", which=DOUBLE_SCROLL, p=double_scroll_par(), v0=[0.37926545, 0.058339, -0.08167691], dt=0.01, h=0.25, trans=500, comps=[0, 1, 2], odd=True),
}


def sample(name, n, n_skip=0):
    S = SYSTEMS[name]; every = int(round(S["h"] / S["dt"]))
    X = integrate(S["which"], np.array(S["v0"], float), S["p"], S["dt"], every, n, int(S["trans"] / S["h"]) + n_skip)
    return X[:, S["comps"]]

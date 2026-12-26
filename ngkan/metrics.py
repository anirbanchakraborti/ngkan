"""Forecast measures shared by all methods: trajectory accuracy, uncertainty, and long-term statistics."""
import numpy as np


def valid_time(P, U, h, thr=0.01):
    """First time the rms error over components, divided by 2 (signal range is about 2), exceeds thr."""
    bad = np.sqrt(np.mean((P - U) ** 2, axis=2)) / 2 > thr
    return np.where(bad.any(1), (bad.argmax(1) + 1) * h, P.shape[1] * h)


def median_ci(x, n_boot=2000, seed=0):
    """Median with a 95 % bootstrap interval."""
    x = np.asarray(x); g = np.random.default_rng(seed)
    b = np.median(x[g.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wasserstein(a, b, q=2001):
    """1-Wasserstein distance of two samples in units of the standard deviation of b."""
    p = (np.arange(q) + 0.5) / q
    return float(np.mean(np.abs(np.quantile(a, p) - np.quantile(b, p))) / np.std(b))


def joint_histogram(x, lag, bins=30):
    """Histogram of the pairs (x(t), x(t - lag)): a projection of the attractor in delay space."""
    H = np.histogram2d(x[..., lag:].ravel(), x[..., :-lag].ravel(), bins, range=((-1.3, 1.3), (-1.3, 1.3)))[0]; return H / H.sum()


def spectrum(x, seg=4096):
    """Normalised power spectrum, averaged over half-overlapping Hann windows of all runs in x (runs, time)."""
    seg = min(seg, x.shape[1]); w = np.hanning(seg); S = 0
    for i in range(0, x.shape[1] - seg + 1, seg // 2): y = x[:, i:i + seg]; S = S + (np.abs(np.fft.rfft((y - y.mean(1, keepdims=True)) * w, axis=1)) ** 2).sum(0)
    return S[1:] / S[1:].sum()


def spike_intervals(x, h, thr=0.0):
    """Times between successive upward crossings of thr, all runs of x (runs, time) together."""
    out = []
    for r in x: i = np.where((r[1:] > thr) & (r[:-1] <= thr))[0]; out.append(np.diff(i) * h)
    return np.concatenate(out) if out else np.empty(0)


class Climate:
    """Compares long forecasts with the true system.  All distances are 0 for identical statistics.

    w1        1-Wasserstein distance of the marginal distribution (standard deviations)
    joint     total-variation distance of the joint histogram of (x(t), x(t - lag)), 0 to 1
    psd       Hellinger distance of the normalised power spectra, 0 to 1
    isi       1-Wasserstein distance of the interval distribution (standard deviations)
    A single run is on a 'wrong attractor' if its joint distance exceeds that of every true run of equal length."""

    def __init__(self, truth, lag, h, half):
        self.lag, self.h = lag, h; self.x = truth; self.H = joint_histogram(truth, lag); self.S = spectrum(truth); self.I = spike_intervals(truth, h)
        self.limit = max(0.5 * np.abs(joint_histogram(r, lag) - self.H).sum() for r in truth); self.floor = self(half, single=False)

    def __call__(self, P, single=True):
        if len(P) == 0: return dict(w1=None, joint=None, psd=None, isi=None, wrong=0.0)
        I = spike_intervals(P, self.h); H = joint_histogram(P, self.lag); S = spectrum(P)
        r = dict(w1=wasserstein(P.ravel(), self.x.ravel()), joint=float(0.5 * np.abs(H - self.H).sum()), psd=float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(S * self.S))))),
                 isi=wasserstein(I, self.I) if len(I) > 20 else None)
        if single: r["wrong"] = float(sum(0.5 * np.abs(joint_histogram(q, self.lag) - self.H).sum() > self.limit for q in P))
        return r

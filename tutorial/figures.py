"""Tutorial figures (Appendix D of the article).   usage: python figures.py [output folder] [figure ...]

Figures S1-S3 explain the steps on the smallest possible examples.  Figures S4-S10 show eight methods on five models;
they need results.pkl.gz, which run.py computes with the functions of the two notebooks."""
import os, sys, pickle, gzip
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.argv, ARGS = [sys.argv[0], *sys.argv[1:2]], sys.argv[1:]
from make_figures import plt, BLUE, ORANGE, AQUA, VIOLET, INK, GREY
from ngkan import systems as S
from ngkan.features import TotalDegree, KARC
from ngkan.models import Regression, Scaler, delay_matrix
OUT = ARGS[0] if ARGS else os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
METHODS = ["NGRC", "NGRC-Ch", "AS-NGRC-Ch", "Hybrid NGRC-Ch", "KARC", "Hybrid KARC", "RCKAN", "Hybrid RCKAN"]
SHOW = {"NGRC": "NGRC", "NGRC-Ch": "NGRC-Ch", "AS-NGRC-Ch": "AS-NGRC-Ch (driven)", "Hybrid NGRC-Ch": "ESP-NGRC-Ch", "KARC": "KARC", "Hybrid KARC": "ESP-KARC", "RCKAN": "RC + KAN layer", "Hybrid RCKAN": "ESP-RC + KAN layer"}
col = lambda m: ORANGE if "KARC" in m else AQUA if "RCKAN" in m else BLUE
def finish(fig, name): fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02, dpi=300); plt.close(fig); print(name)


def fig_t1_delay():
    """From a signal to delay vectors to the attractor."""
    X = S.sample("lorenz_x", 4000)[:, 0]; Y = S.sample("lorenz_full", 1600); fig = plt.figure(figsize=(7, 4.1)); g = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35, height_ratios=[0.8, 1]); a = fig.add_subplot(g[0, :]); t = np.arange(900) * 0.01; a.plot(t, X[:900], color=INK, lw=0.9)
    i = 700; lab = ["$u(t)$", r"$u(t-\tau)$", r"$u(t-2\tau)$", r"$u(t-3\tau)$", r"$u(t-4\tau)$", r"$u(t-5\tau)$"]
    for j in range(6): a.plot(t[i - 15 * j], X[i - 15 * j], "o", color=ORANGE, ms=5, zorder=5)
    a.plot(t[i + 1:i + 40], X[i + 1:i + 40], color=BLUE, lw=2.6, alpha=0.6); a.annotate(lab[0], (t[i], X[i]), xytext=(9, -10), textcoords="offset points"); a.annotate(lab[5], (t[i - 75], X[i - 75]), xytext=(-42, 4), textcoords="offset points"); a.axvspan(t[i - 75], t[i], color=ORANGE, alpha=0.08); a.set_xlabel("time $t$"); a.set_ylabel("$u=x$"); a.set_title("(a) one observed variable; six delayed values (orange) form the input, the next values (blue) are the target", loc="left", fontsize=8.5)
    b = fig.add_subplot(g[1, 0]); b.plot(Y[:, 0], Y[:, 2], color=INK, lw=0.5); b.set_xlabel("$x$"); b.set_ylabel("$z$"); b.set_title("(b) true attractor", loc="left", fontsize=8.5)
    for q, (d, ti) in enumerate(((2, r"(c) too short: $\tau=0.02$"), (15, r"(d) useful: $\tau=0.15$"))): c = fig.add_subplot(g[1, 1 + q]); c.plot(X[d:], X[:-d], color=ORANGE, lw=0.5); c.set_xlabel("$u(t)$"); c.set_ylabel(r"$u(t-\tau)$"); c.set_title(ti, loc="left", fontsize=8.5)
    finish(fig, "fig_t1_delay")


def fig_t2_features():
    """The four families of univariate functions, and the regression they lead to."""
    x = np.linspace(-1, 1, 400)[:, None]; fig, ax = plt.subplots(1, 4, figsize=(7, 1.95), sharey=True, gridspec_kw=dict(wspace=0.08)); C = [BLUE, ORANGE, AQUA, VIOLET, INK]
    for a, (f, t) in zip(ax, ((TotalDegree(1, 5, "monomial"), "(a) monomials $x^q$"), (TotalDegree(1, 5), "(b) Chebyshev $T_q$"), (KARC(1, 1, 5 - 1, "fourier", 4.0), "(c) Fourier"), (KARC(1, 1, 8, "bspline"), "(d) cubic B-splines"))):
        F = f.matrix(x)[:, 1:]; [a.plot(x, F[:, j], color=C[j % 5], lw=1.1) for j in range(F.shape[1])]; a.set_title(t, loc="left", fontsize=8.5); a.set_xlabel("$x$"); a.axhline(0, color="#dddddd", lw=0.6, zorder=0)
    finish(fig, "fig_t2_features")


def fig_t3_logistic():
    """The whole method on the logistic map: fit, closed loop, growth of the error, and a wrong ridge parameter."""
    u = S.logistic(0.2, 3.9, 260); s = lambda v: 2 * v - 1; U = s(u)[:, None]; f = TotalDegree(1, 2, "monomial"); fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.05), gridspec_kw=dict(wspace=0.42)); g = np.linspace(-1, 1, 200); n = 30; X, Y = U[:n], U[1:n + 1]
    ax[0].plot(X, Y, "o", ms=3.5, mfc="none", mec=INK, mew=0.8, label="data")
    P = {}
    for b, c, l, ls in ((1e-10, BLUE, r"$\beta=10^{-10}$", "-"), (1.0, ORANGE, r"$\beta=1$", "--")):
        F = f.matrix(X); W = np.linalg.solve(F.T @ F + b * np.eye(3), F.T @ Y); ax[0].plot(g, f.matrix(g[:, None]) @ W, color=c, lw=1.1, ls=ls, label=l); v = [U[200, 0]]
        for _ in range(59): v.append(float(np.clip(f.matrix(np.array([[v[-1]]])) @ W, -1.5, 1.5)[0, 0]))
        P[b] = np.array(v)
    ax[0].set_xlabel("$u_i$"); ax[0].set_ylabel("$u_{i+1}$", labelpad=0); ax[0].legend(fontsize=6.3, loc="lower center", borderaxespad=0); ax[0].set_title("(a) fit", loc="left"); T = U[200:260, 0]; k = np.arange(60)
    v = P[1e-10] + 0; e0 = 1e-10; w = [T[0] + e0]
    for _ in range(59): w.append(s(3.9 * (w[-1] + 1) / 2 * (1 - (w[-1] + 1) / 2)))
    w = np.array(w); ax[1].plot(k[:36], T[24:60], "o-", color=GREY, ms=2.5, lw=0.8, label="true"); ax[1].plot(k[:36], w[24:60], ".--", color=BLUE, ms=3, lw=0.8, label="forecast"); ax[1].set_xticks([0, 12, 24, 36]); ax[1].set_xticklabels(["24", "36", "48", "60"]); ax[1].set_xlabel("iterate"); ax[1].set_title("(b) closed loop", loc="left"); ax[1].legend(fontsize=6.3, loc="lower left", borderaxespad=0); ax[1].set_ylim(-1.5, 1.1)
    ax[2].semilogy(k, np.abs(w - T) + 1e-17, color=BLUE, lw=1); ax[2].semilogy(k[:46], e0 * np.exp(0.497 * k[:46]), color=INK, lw=0.8, ls=":"); ax[2].axhline(0.02, color=GREY, lw=0.8); ax[2].set_xlabel("iterate"); ax[2].set_title("(c) error", loc="left"); ax[2].set_ylim(1e-12, 5)
    o = P[1e-10]; q = P[1.0]; ax[3].plot(T[:-1], T[1:], "o", ms=4, color="#cccccc"); ax[3].plot(q[5:-1], q[6:], ".", ms=4, color=ORANGE); ax[3].set_xlabel("$u_i$"); ax[3].set_title(r"(d) $\beta=1$: attractor", loc="left"); ax[3].set_xlim(-1.1, 1.1); ax[3].set_ylim(-1.1, 1.1); finish(fig, "fig_t3_logistic")


def results():
    with gzip.open(os.path.join(HERE, "results.pkl.gz"), "rb") as f: return pickle.load(f)


def flow(name, out, tshow):
    """Left: x; middle: slow variable z (read out, never measured in the forecast); right: phase portrait."""
    r = results()[name]; h, comps = r["h"], r["comps"]; fig, ax = plt.subplots(8, 3, figsize=(7, 8.6), gridspec_kw=dict(width_ratios=[2.1, 1.7, 1], wspace=0.24, hspace=0.42)); n = int(tshow / h); nph = int((r["t_phase"] or 200) / h)
    for i, m in enumerate(METHODS):
        q = r["runs"][m]; c = col(m); u, p = q["true"], q["pred"]; k = max(1, n // 6000)
        for a, j in ((ax[i, 0], 0), (ax[i, 1], 2)):
            pad = 0.12 * np.ptp(u[j]); a.plot((np.arange(n) * h)[::k], u[j][:n:k], color="#9a9a9a", lw=1.1); v = p[j][:n:k]; a.plot((np.arange(len(v)) * h * k), v, color=c, lw=0.7); a.set_xlim(0, tshow); a.set_ylim(u[j].min() - pad, u[j].max() + pad)
            if q["T"] is not None and j == 0 and q["T"] < tshow: a.axvline(q["T"], color=INK, lw=0.8, ls=":")
            if i < 7: a.set_xticklabels([])
        ax[i, 0].set_title(SHOW[m] + (f"   (escapes at {q['escape']:.3g})" if q["escape"] else ""), loc="left", fontsize=8, pad=2); a = ax[i, 2]; st = max(1, nph // 12000)
        z, x = np.array(u[2][:nph:st]), np.array(u[0][:nph:st]); a.plot(z, x, color="#c9c9c9", lw=1.0, rasterized=True); a.plot(p[2][:nph:st], p[0][:nph:st], color=c, lw=0.35, rasterized=True); a.set_xlim(z.min() - 0.06 * np.ptp(z), z.max() + 0.06 * np.ptp(z)); a.set_ylim(x.min() - 0.1 * np.ptp(x), x.max() + 0.1 * np.ptp(x))
        if i < 7: a.set_xticklabels([])
        ax[i, 0].set_ylabel("$x$", labelpad=1); ax[i, 1].set_ylabel("$z$", labelpad=1); a.set_ylabel("$x$", labelpad=1); [q_.tick_params(labelsize=6.5) for q_ in ax[i]]
    ax[-1, 0].set_xlabel("time after forecast start"); ax[-1, 1].set_xlabel("time after forecast start"); ax[-1, 2].set_xlabel("$z$"); finish(fig, out)


def fig_t4_lorenz(): flow("lorenz", "fig_t4_lorenz", 20)
def fig_t5_hr_classical(): flow("hr_classical", "fig_t5_hr_classical", 1000)
def fig_t6_hr_magnetic(): flow("hr_magnetic", "fig_t6_hr_magnetic", 1000)
def fig_t7_hr_bluesky(): flow("hr_bluesky", "fig_t7_hr_bluesky", 1000)


def maxima(z): i = np.where((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:]))[0] + 1; a, b, c = (z[i + d].astype(float) for d in (-1, 0, 1)); return b - (a - c) ** 2 / (8 * (a - 2 * b + c) - 1e-12)


def fig_t8_lorenz_map():
    r = results()["lorenz"]; fig, ax = plt.subplots(2, 4, figsize=(7, 3.7), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.28))
    for a, m in zip(ax.ravel(), METHODS):
        q = r["runs"][m]; zu, zp = maxima(q["true"][2]), maxima(q["pred"][2][: max(len(q["pred"][2]) - 2, 5)]); a.plot(zu[:-1], zu[1:], ".", color="#c4c4c4", ms=5, rasterized=True); a.plot(zp[:-1], zp[1:], ".", color=col(m), ms=1.8, rasterized=True); a.set_title(SHOW[m], loc="left", fontsize=8); a.set_xlim(27, 50); a.set_ylim(27, 50)
    [a.set_xlabel(r"$z_{\max}(n)$") for a in ax[1]]; [a.set_ylabel(r"$z_{\max}(n+1)$") for a in ax[:, 0]]; finish(fig, "fig_t8_lorenz_map")


def fig_t9_logistic():
    r = results()["logistic"]; fig, ax = plt.subplots(8, 3, figsize=(7, 8.6), gridspec_kw=dict(width_ratios=[2.6, 1, 1], wspace=0.24, hspace=0.45)); g = np.linspace(0, 1, 300)
    for i, m in enumerate(METHODS):
        q = r["runs"][m]; u, p = q["true"][0][:80], q["pred"][0][:80]; c = col(m); ax[i, 0].plot(u, "o-", color="#9a9a9a", ms=2.4, lw=0.7); ax[i, 0].plot(p, ".--", color=c, ms=3, lw=0.6); ax[i, 0].set_title(SHOW[m], loc="left", fontsize=8, pad=2); ax[i, 0].set_ylabel("$x$", labelpad=1)
        if q["T"]: ax[i, 0].axvline(q["T"], color=INK, lw=0.8, ls=":")
        a = ax[i, 1]; a.plot(g, 3.9 * g * (1 - g), color=INK, lw=0.7); a.plot(g, g, color=GREY, lw=0.6); z = np.repeat(p[:50], 2); a.plot(z[:-1], z[1:], color=c, lw=0.45); a.set_ylabel("$x_{n+1}$", labelpad=1); b = ax[i, 2]; P, T = q["pred"][0], q["true"][0]; b.plot(T[:-1], T[1:], "o", color="#cccccc", ms=4); b.plot(P[:-1], P[1:], ".", color=c, ms=2); [w.tick_params(labelsize=6.5) for w in ax[i]]
        if i < 7: [w.set_xticklabels([]) for w in ax[i]]
    ax[-1, 0].set_xlabel("iterate"); ax[-1, 1].set_xlabel("$x_n$ (cobweb)"); ax[-1, 2].set_xlabel("$x_n$ (return map)"); finish(fig, "fig_t9_logistic")


def fig_t10_summary():
    D = results(); N = [("lorenz", "Lorenz"), ("hr_classical", "HR classical"), ("hr_magnetic", "HR + magnetic flux"), ("hr_bluesky", "HR + blue-sky, periodic"), ("logistic", "Logistic map")]; M = [m for m in METHODS if not m.startswith("AS")]; fig, ax = plt.subplots(1, 5, figsize=(7.1, 2.4), sharey=True, gridspec_kw=dict(wspace=0.12)); g = np.random.default_rng(0)
    for a, (s, t) in zip(ax, N):
        for i, m in enumerate(M[::-1]): q = next(z for z in D[s]["rows"] if z["method"] == m and z["component"] == "x"); T = q["Tvp_all"]; a.plot(T, i + g.uniform(-0.2, 0.2, len(T)), "o", ms=2.4, mfc="none", mec=col(m), mew=0.6, alpha=0.7); a.plot([np.median(T)] * 2, [i - 0.33, i + 0.33], color=INK, lw=1.4)
        a.set_title(t, loc="left", fontsize=7.8); a.set_xlabel("iterates" if s == "logistic" else "time units"); a.set_yticks(range(len(M))); a.set_yticklabels([SHOW[m] for m in M[::-1]]); a.tick_params(axis="y", length=0); a.set_xlim(0)
    finish(fig, "fig_t10_summary")


if __name__ == "__main__":
    for k in ARGS[1:] or [k for k in list(globals()) if k.startswith("fig_t")]: globals()[k]()

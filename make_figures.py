"""Draw every data figure of the article from results/.   usage: python make_figures.py [output folder] [figure ...]"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
load = lambda n: json.load(open(os.path.join(RES, n + ".json")))
BLUE, ORANGE, AQUA, VIOLET, INK, GREY = "#257de0", "#f47230", "#00a888", "#6a4ce2", "#191919", "#8a8a8a"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "axes.edgecolor": "#555555", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})
ORDER = ["RC, 300 nodes", "RC, 1000 nodes", "RC + KAN layer", "ESP-RC + KAN layer", "NGRC", "NGRC-Ch", "ESP-NGRC-Ch", "KARC-1", "KARC", "ESP-KARC", "KAN", "ESP-KAN"]
NAME = {"KARC-1": "KARC, order 1", "KARC": "KARC, order 2-3", "KAN": "KAN, trained", "ESP-KAN": "ESP-KAN, trained"}
BENCH = [("lorenz_x", "Lorenz, $x$ only"), ("hr_classical", "HR classical"), ("hr_magnetic", "HR + magnetic flux"), ("hr_bluesky_chaotic", "HR + blue-sky, chaotic"), ("hr_bluesky", "HR + blue-sky, periodic")]
col = lambda m: AQUA if "RC" in m and "KARC" not in m and "NGRC" not in m else ORANGE if "KARC" in m else VIOLET if "KAN" in m else BLUE
full = lambda m: m.startswith("ESP")
have = lambda n: os.path.exists(os.path.join(RES, n + ".json"))


def letter(ax, s, x=-0.02, y=1.03): ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, va="bottom", ha="right")
def finish(fig, name): fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig); print(name)


def fig_systems():
    d = np.load(os.path.join(RES, "test_systems.npz")); fig, ax = plt.subplots(6, 2, figsize=(7, 9.0), gridspec_kw=dict(width_ratios=[1, 1.15], hspace=0.85, wspace=0.2))
    rows = [("logistic", None, r"$r$", "$x$", 3.9, "Logistic map"), ("lorenz", "traj_lorenz_x", r"$\rho$", r"maxima of $z$", 28, "Lorenz"), ("hr_classical", "traj_hr_classical", "$I$", "spike interval", 3.25, "Hindmarsh-Rose"),
            ("hr_magnetic", "traj_hr_magnetic", "$k_1$", "spike interval", 0.4, "HR + magnetic flux"), ("hr_bluesky_chaotic", "traj_hr_bluesky_chaotic", "$r$", "spike interval", 0.0078, r"HR + blue-sky term, $\eta=0.079$"), ("hr_bluesky", "traj_hr_bluesky", r"$\eta$", "spike interval", 0.0083, "HR + blue-sky term, $r=0.002$")]
    for i, (n, t, p, yl, v, ti) in enumerate(rows):
        a, b = ax[i]
        if t is None:
            x = [0.2]; [x.append(3.9 * x[-1] * (1 - x[-1])) for _ in range(1080)]; a.plot(x[1000:], "o-", color=INK, ms=2, lw=0.5)
            a.set_xlabel("iterate", labelpad=1)
        else:
            X = d[t][:, 0]; h = 0.01 if "lorenz" in t else 0.05; k = 3000 if "lorenz" in t else 30000; a.plot(np.arange(k) * h, X[:k], color=INK, lw=0.6); a.set_xlabel("time", labelpad=1)
        a.set_ylabel("$x$"); a.set_title(ti, loc="left"); P = np.repeat(d[n + "_p"][:, None], d[n].shape[1], 1)
        b.plot(P.ravel(), d[n].ravel(), ",", color=INK, alpha=0.5, rasterized=True); b.axvline(v, color=ORANGE, lw=1)
        if n.startswith("hr"): b.set_yscale("log")
        b.set_xlim(P.min(), P.max()); b.set_xlabel(p, labelpad=1); b.set_ylabel(yl)
    finish(fig, "fig_systems")


def fig_logistic():
    d = load("logistic"); fig, ax = plt.subplots(figsize=(3.4, 2.7)); L = d["lyap"]; e = np.logspace(-16, -1.8, 50); ax.plot(e, np.log(0.02 / e) / L, color=GREY, lw=1, label=r"$\Lambda^{-1}\ln(\theta/\varepsilon_0)$")
    for m, mk, c in (("NGRC-Ch, degree 2", "o", BLUE), ("NGRC-Ch, degree 8", "s", BLUE), ("KARC, Fourier m=8", "^", ORANGE), ("KARC, Fourier m=16", "v", ORANGE), ("KARC, B-spline m=23", "D", ORANGE)):
        r = [q for q in d["rows"] if q["model"] == m]; ax.plot([q["eps0"] for q in r], [q["median"] for q in r], mk, ms=4.5, mfc="none", mec=c, mew=1, label=m.replace("m=", "$b=$").replace("KARC", "KARC-1"))
    ax.set_xscale("log"); ax.set_xlabel(r"one-step error $\varepsilon_0$"); ax.set_ylabel(r"median $T_{\rm vp}$ (iterates)"); ax.set_ylim(0, 72); ax.legend(loc="upper right", fontsize=7, handletextpad=0.4, labelspacing=0.3); finish(fig, "fig_logistic")


def fig_ikeda():
    d = load("ikeda"); fig, ax = plt.subplots(1, 4, figsize=(7, 2.05), gridspec_kw=dict(width_ratios=[1.45, 1, 1, 1], wspace=0.35)); a = ax[0]
    for pre, c, mk, lab in (("NGRC-Ch", BLUE, "o", "NGRC-Ch"), ("KARC order 1", ORANGE, "^", "KARC, order 1"), ("KARC order 2", ORANGE, "s", "KARC, order 2"), ("KAN", VIOLET, "D", "KAN")):
        g = {}
        for r in d["rows"]:
            if r["model"].startswith(pre): g.setdefault(r["params"], []).append(r["rmse"])
        k = sorted(g); md = [np.median(g[q]) for q in k]; a.plot(k, md, mk + "-", color=c, ms=4, lw=1, mfc="none" if "order 1" in pre else c, label=lab)
        for q in k: a.plot([q, q], [min(g[q]), max(g[q])], color=c, lw=0.8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("parameters"); a.set_ylabel("one-step error"); a.legend(fontsize=6.5, loc="lower left", handlelength=1.4, labelspacing=0.25, borderaxespad=0.1); letter(a, "(a)")
    P = [("(b)", "Ikeda map", np.array(d["truth"]), INK), ("(c)", "KARC, order 2", d["orbits"].get("KARC order 2, Fourier 16"), ORANGE), ("(d)", "KAN [2,6,2]", d["orbits"].get("KAN [2,6,2], G=16"), VIOLET)]
    for q, (l, t, o, c) in zip(ax[1:], P):
        if o is not None: o = np.array(o); q.plot(o[:, 0], o[:, 1], ",", color=c, rasterized=True)
        q.set_title(t, loc="left"); q.set_xlim(-0.6, 2); q.set_ylim(-2.4, 1.1); q.set_xlabel("$x$", labelpad=1); letter(q, l, 0.0, 1.16 if False else 1.12)
    ax[1].set_ylabel("$y$", labelpad=0); finish(fig, "fig_ikeda")


def fig_benchmark():
    fig, ax = plt.subplots(1, 5, figsize=(7.1, 3.5), sharey=True, gridspec_kw=dict(wspace=0.12))
    for a, (s, t), l in zip(ax, BENCH, "abcde"):
        d = load("benchmark_" + s); f = d["lyap"] if d["lyap"] > 0.001 else 1.0; mx = max(q["T"]["0.01"]["q3"] for q in d["methods"].values()) * f
        for i, m in enumerate(ORDER[::-1]):
            r = d["methods"][m]; T = r["T"]["0.01"]; c = col(m); a.plot([T["q1"] * f, T["q3"] * f], [i, i], color=c, lw=1.2, alpha=0.45); a.plot([T["lo"] * f, T["hi"] * f], [i, i], color=c, lw=3.2, solid_capstyle="butt")
            a.plot(np.array(r["per_segment"]) * f, [i - 0.3] * 3, "|", ms=4, color=c, mew=0.9); a.plot(T["median"] * f, i, "o", ms=5.5, mfc=c if full(m) else "white", mec=c, mew=1.3)
            if r["escaped"] >= 0.005: a.text(max(T["q3"], T["hi"], *r["per_segment"]) * f + 0.05 * mx, i, f"{100 * r['escaped']:.0f}%", fontsize=6.5, va="center", color="#444444")
        a.set_xlim(-0.03 * mx, 1.25 * mx); a.set_title(f"({l}) " + t.replace("HR + ", "+ "), loc="left", fontsize=7.6); a.set_xlabel(r"$T_{\rm vp}\,\Lambda$" if f != 1 else r"$T_{\rm vp}$"); a.set_yticks(range(len(ORDER))); a.set_yticklabels([NAME.get(m, m) for m in ORDER[::-1]]); a.tick_params(axis="y", length=0); a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    finish(fig, "fig_benchmark")


def fig_climate():
    """Four distances between free runs and truth, for methods whose runs do not (nearly) all escape."""
    Q = [("w1", "marginal, $W_1$"), ("joint", "joint histogram"), ("psd", "power spectrum"), ("isi", "intervals, $W_1$")]; fig, ax = plt.subplots(1, 4, figsize=(7.1, 3.1), sharey=True, gridspec_kw=dict(wspace=0.1)); SS = BENCH[:4]; mk = "osD^"
    for a, (q, t), l in zip(ax, Q, "abcd"):
        for j, (s, n) in enumerate(SS):
            d = load("benchmark_" + s)
            for i, m in enumerate(ORDER[::-1]):
                r = d["methods"][m]; v = r["climate"][q]
                if v is None or r["escaped"] > 0.5: continue
                a.plot(max(v, 1e-3), i + 0.18 * (1.5 - j), mk[j], ms=4, mfc="white" if j % 2 else col(m), mec=col(m), mew=1)
        fl = [load("benchmark_" + s)["climate_floor"][q] for s, _ in SS]; a.axvspan(min(fl), max(fl), color="#dddddd", alpha=0.7, lw=0); a.set_xscale("log"); a.set_title(f"({l}) {t}", loc="left", fontsize=8); a.set_yticks(range(len(ORDER))); a.set_yticklabels([NAME.get(m, m) for m in ORDER[::-1]]); a.tick_params(axis="y", length=0); a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True); a.set_xlabel("distance from truth")
    h = [plt.Line2D([], [], marker=mk[j], ls="", ms=4.5, mfc="white" if j % 2 else INK, mec=INK, label=n) for j, (_, n) in enumerate(SS)]; fig.legend(handles=h, ncol=4, loc="lower center", bbox_to_anchor=(0.52, -0.09), fontsize=7.5); finish(fig, "fig_climate")


def fig_forecasts():
    M = ["RC, 1000 nodes", "ESP-RC + KAN layer", "NGRC-Ch", "ESP-NGRC-Ch", "ESP-KARC", "KAN"]; fig, ax = plt.subplots(len(M), 2, figsize=(7, 6), sharex="col", gridspec_kw=dict(hspace=0.32, wspace=0.12))
    for j, (s, t, lim) in enumerate((("lorenz_x", "Lorenz", 18), ("hr_classical", "Hindmarsh-Rose", 10.7))):
        d = load("benchmark_" + s); h, L = d["h"], d["lyap"]
        for a, m in zip(ax[:, j], M):
            r = d["methods"][m]; p, u = np.array(r["show"]["pred"]), np.array(r["show"]["true"]); x = np.arange(1, len(p) + 1) * h * L; a.plot(x, u, color="#9a9a9a", lw=1.3); a.plot(x, p, color=col(m), lw=0.8)
            bad = np.abs(p - u) / 2 > 0.01; a.axvline((bad.argmax() + 1) * h * L if bad.any() else x[-1], color=INK, lw=0.8, ls=":"); a.set_ylim(-1.35, 1.35); a.set_yticks([-1, 0, 1]); a.set_title(NAME.get(m, m), loc="left", fontsize=8, pad=2); a.set_xlim(0, min(lim, x[-1]))
            if j == 0: a.set_ylabel("$u$")
        ax[-1, j].set_xlabel(f"time after forecast start (Lyapunov times), {t}")
    finish(fig, "fig_forecasts")


def fig_stability():
    d = load("stability_scan"); fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=0.36)); LAM = 0.9055
    for m, c in (("NGRC-Ch", BLUE), ("KARC", ORANGE)):
        r = [q for q in d[m]["scan"] if q["lam"] is not None]; x = [q["lam"] for q in r]; o = np.argsort(x); x = np.array(x)[o]; r = [r[i] for i in o]; z = d[m]["scan"][0]
        ax[0].fill_between(x, [q["q"][0] * LAM for q in r], [q["q"][1] * LAM for q in r], color=c, alpha=0.15, lw=0); ax[0].plot(x, [q["median"] * LAM for q in r], "o-", ms=3.5, color=c, lw=1.1, label=m)
        ax[0].axhline(z["median"] * LAM, color=c, lw=0.9, ls="--"); ax[1].plot(x, [100 * q["escaped"] for q in r], "o-", ms=3.5, color=c, lw=1.1)
        ax[1].plot(x, [100 * (q["escaped"] + q["wrong_climate"]) for q in r], ":", color=c, lw=1.4)
    ax[0].set_xlabel(r"prescribed $\lambda_\perp$"); ax[0].set_ylabel(r"$T_{\rm vp}$ (Lyapunov times)"); ax[0].set_ylim(0); ax[0].text(-8, 9.7, "NGRC-Ch", color=INK, fontsize=7.5, ha="center"); ax[0].text(-24, 6.6, "KARC", color=INK, fontsize=7.5, ha="center"); letter(ax[0], "(a)"); ax[1].set_xlabel(r"prescribed $\lambda_\perp$"); ax[1].set_ylabel("runs lost (%)"); letter(ax[1], "(b)")
    a = ax[2]; labs = [("ridge", "ridge"), ("lam=-3", "$-3$"), ("lam=-9", "$-9$"), ("lam=-20", "$-20$")]
    for q, (m, c, mk) in enumerate((("NGRC-Ch", BLUE, "o"), ("KARC", ORANGE, "s"))):
        for i, (k, _) in enumerate(labs):
            y = d[m]["spectra"][k]
            if y is None or any(v is None or v != v for v in y): a.text(i + (q - 0.5) * 0.42, 1.15, "esc.", ha="center", fontsize=6.5, color=c); continue
            a.plot([i + (q - 0.5) * 0.34] * len(y), y, mk, ms=4, mfc="none", mec=c, mew=1)
    a.axhline(LAM, color=GREY, lw=0.8); a.axhline(0, color=GREY, lw=0.8, ls=":"); a.set_xticks(range(4)); a.set_xticklabels([l for _, l in labs]); a.set_xlabel(r"training: ridge, or prescribed $\lambda_\perp$"); a.set_ylabel("closed-loop exponents"); letter(a, "(c)"); a.set_xlim(-0.5, 3.5); a.set_ylim(-2.7, 1.45); finish(fig, "fig_stability")


def fig_fullstate():
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (s, t) in zip(ax, (("lorenz_full", "(a) Lorenz, full state"), ("double_scroll", "(b) Double scroll, full state"))):
        d = load("full_" + s); keys = list(d["runs"]["400"]); keys = [k for k in keys if k.startswith("RC")] + [k for k in keys if not k.startswith("RC")]; mx = 0
        for i, k in enumerate(keys[::-1]):
            for n, dy in (("400", 0.17), ("4000", -0.17)):
                r = d["runs"][n][k]; c = AQUA if k.startswith("RC") else ORANGE if "KARC" in k else BLUE; a.plot(r["ci_LT"], [i + dy] * 2, color=c, lw=2.6); a.plot(r["median_LT"], i + dy, "o", ms=5.5, mfc="white" if n == "400" else c, mec=c, mew=1.3); mx = max(mx, r["ci_LT"][1])
                if r["escaped"] >= 0.005: a.text(r["ci_LT"][1], i + dy, f"  {100 * r['escaped']:.0f}%", fontsize=6.5, va="center", color="#444444")
        a.set_yticks(range(len(keys))); a.set_yticklabels([k.replace("RC (N=1000)", "RC, 1000 nodes").replace("degree 2, literature", "fixed degree").replace("degree 3, literature", "fixed degree").replace("KARC-1 (additive)", "KARC, order 1").replace("KARC (order 2)", "KARC, order 2").replace("degree tuned", "tuned degree") for k in keys[::-1]])
        a.set_title(t, loc="left"); a.set_xlabel(r"$T_{\rm vp}$ (Lyapunov times)"); a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True); a.tick_params(axis="y", length=0); a.set_xlim(0, mx * 1.12)
    ax[1].plot([], [], "o", mfc="white", mec=INK, label="400 training points"); ax[1].plot([], [], "o", color=INK, label="4000 training points"); ax[1].legend(loc="upper right", fontsize=7.5); finish(fig, "fig_fullstate")


def fig_noise():
    R = load("noise"); LAM = 0.9055; fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.3)); M = [("RC, 1000 nodes", "^"), ("NGRC-Ch", "o"), ("ESP-NGRC-Ch", "o"), ("KARC", "s"), ("ESP-KARC", "s")]
    g = lambda k, v, m, st="noisy": next(q for q in R if q["kind"] == k and q["sigma"] == v and q["method"] == m and q["start"] == st); s = [0, 1e-4, 1e-3, 1e-2, 3e-2]
    eb = lambda a, x, r, m, mk, ls: a.errorbar(x, [q["T"][0] * LAM for q in r], yerr=[[(q["T"][0] - q["T"][1]) * LAM for q in r], [(q["T"][2] - q["T"][0]) * LAM for q in r]], fmt=mk + ls, color=col(m), mfc=col(m) if full(m) or m.startswith("RC") else "white", ms=4.5, lw=1, label=m)
    for i, (m, mk) in enumerate(M): eb(ax[0], np.arange(5) + 0.06 * (i - 2), [g("gaussian", v, m) for v in s], m, mk, "-" if full(m) or m.startswith("RC") else "--")
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels(["0", "$10^{-4}$", "$10^{-3}$", "0.01", "0.03"]); ax[0].set_xlabel("noise level (standard deviations)"); ax[0].set_ylabel(r"median $T_{0.05}$ (Lyapunov times)"); ax[0].legend(fontsize=6.5, loc="upper right", labelspacing=0.3); ax[0].set_title("(a) white Gaussian noise", loc="left", fontsize=8)
    for i, (m, mk) in enumerate(M): eb(ax[1], np.arange(3) + 0.09 * (i - 2), [g(k, 1e-2, m) for k in ("gaussian", "student", "coloured")], m, mk, "")
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["Gaussian", "Student $t_3$", "coloured"]); ax[1].set_title("(b) type of noise, level 0.01", loc="left", fontsize=8)
    for i, (m, mk) in enumerate(M):
        a, b = g("gaussian", 1e-2, m), g("gaussian", 1e-2, m, "clean"); eb(ax[2], np.array([0, 1]) + 0.06 * (i - 2), [a, b], m, mk, "-")
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["noisy start", "clean start"]); ax[2].set_xlim(-0.4, 1.4); ax[2].set_title("(c) trained at level 0.01", loc="left", fontsize=8); [a.set_ylim(0) for a in ax]; finish(fig, "fig_noise")


def fig_exponents():
    """Prescribed, actual and closed-loop exponents on twelve training segments."""
    import math; R = load("exponents"); fig, ax = plt.subplots(2, 4, figsize=(7.1, 4.4), gridspec_kw=dict(wspace=0.42, hspace=0.55)); TR = {"lorenz_x": (0.9055, r"$T_{\rm vp}\Lambda$"), "hr_classical": (0.0134, r"$T_{\rm vp}\Lambda$")}; g = np.random.default_rng(0)
    for i, (s, ti) in enumerate((("lorenz_x", "Lorenz"), ("hr_classical", "Hindmarsh-Rose"))):
        lams = sorted({r["lam"] for r in R if r["system"] == s and r["lam"] is not None}, reverse=True); X = [None] + lams
        for q, (m, c) in enumerate((("NGRC-Ch", BLUE), ("KARC", ORANGE))):
            for j, l in enumerate(X):
                r = [z for z in R if z["system"] == s and z["method"] == m and z["lam"] == l]; x = j + (q - 0.5) * 0.36 + g.uniform(-0.09, 0.09, len(r)); k = dict(ms=3, mfc="none", mec=c, mew=0.7)
                ax[i, 0].plot(x, [z["exact"] for z in r], "o", **k); ok = lambda v: isinstance(v, (int, float)) and v == v
                for a, e in ((ax[i, 1], 0), (ax[i, 2], 2)): a.plot([u for u, z in zip(x, r) if ok(z["spectrum"][e])], [z["spectrum"][e] for z in r if ok(z["spectrum"][e])], "o", **k)
                ax[i, 3].plot(x, [100 * z["escaped"] for z in r], "o", **k)
        ax[i, 0].plot([j - 0.4 for j in range(1, len(X))], lams, "_", ms=1); [ax[i, 0].plot([j - 0.42, j + 0.42], [l, l], color=GREY, lw=0.8) for j, l in enumerate(X) if l is not None]
        ax[i, 1].axhline(TR[s][0], color=INK, lw=0.8); ax[i, 2].axhline(0, color=INK, lw=0.8, ls=":")
        for a, t in zip(ax[i], ("driven exponent", "closed loop, 1st", "closed loop, 3rd", "runs that escape (%)")): a.set_title(t, loc="left", fontsize=8); a.set_xticks(range(len(X))); a.set_xticklabels(["ridge"] + [f"{l:g}" for l in lams], rotation=60, fontsize=7); a.axvline(0.5, color="#dddddd", lw=0.7)
        ax[i, 0].set_ylabel(ti, fontsize=9); ax[i, 3].set_ylim(-4, 104)
    fig.text(0.5, -0.03, r"training: ridge, or prescribed $\lambda_\perp$", ha="center", fontsize=9); finish(fig, "fig_exponents")


def fig_ridge():
    """Escapes and valid time against beta for models trained on twelve segments, lambda = -9 (Lorenz)."""
    R = load("ridge_segments"); fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True, gridspec_kw=dict(hspace=0.12)); B = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]; g = np.random.default_rng(1)
    for j, (m, c, mk) in enumerate((("NGRC-Ch", BLUE, "o"), ("KARC", ORANGE, "s"))):
        for i, b in enumerate(B):
            r = [q for q in R if q["method"] == m and q["beta"] == b]; x = i + 0.3 * (j - 0.5) + g.uniform(-0.08, 0.08, len(r)); ax[0].plot(x, [100 * q["escaped"] for q in r], mk, ms=3.2, mfc="none", mec=c, mew=0.8, label="ESP-" + m if i == 0 else None); ax[1].plot(x, [q["T"] * 0.9055 for q in r], mk, ms=3.2, mfc="none", mec=c, mew=0.8)
    ax[0].set_ylabel("runs that escape (%)"); ax[1].set_ylabel(r"$T_{\rm vp}$ (Lyapunov times)"); ax[1].set_ylim(0); ax[1].set_xticks(range(5)); ax[1].set_xticklabels([f"$10^{{{k}}}$" for k in range(-8, -3)]); ax[1].set_xlabel(r"ridge parameter $\beta$"); ax[0].legend(fontsize=7, loc="center right"); finish(fig, "fig_ridge")


def fig_interaction():
    """(a) error by interaction order on real inputs; (b), (c) sensitivity to delay and number of delays."""
    R = load("interaction"); D = load("delays"); LAM = 0.9055; fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.4), gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1, 1, 1]))
    for s, t, mk, c in (("lorenz_x", "Lorenz, $x$", "o", BLUE), ("hr_classical", "HR classical", "s", ORANGE), ("hr_magnetic", "HR magnetic", "D", AQUA), ("hr_bluesky_chaotic", "HR blue-sky", "^", VIOLET)):
        r = [q for q in R if q["system"] == s and q["order"] > 0]; ax[0].plot([q["order"] for q in r], [q["error"][0] for q in r], mk + "-", color=c, ms=4, lw=1, mfc="none", label=t)
    ax[0].set_yscale("log"); ax[0].set_xticks([1, 2, 3, 4]); ax[0].set_xlabel("interaction order $R$"); ax[0].set_ylabel("error of the increment"); ax[0].legend(fontsize=6.5); ax[0].set_title("(a)", loc="left")
    for a, (sc, x, l), n in zip(ax[1:], (("tau", "tau", r"delay $\tau$"), ("k", "k", "number of delays $k$"), ("h", "h", "sampling step $h$")), "bcd"):
        for m, c, mk in (("NGRC-Ch", BLUE, "o"), ("KARC", ORANGE, "s")):
            r = [q for q in D if q["scan"] == sc and q["method"] == m]; a.errorbar([q[x] for q in r], [q["T"][0] * LAM for q in r], yerr=[[(q["T"][0] - q["T"][1]) * LAM for q in r], [(q["T"][2] - q["T"][0]) * LAM for q in r]], fmt=mk + "-", color=c, ms=4, lw=1, label="ESP-" + m)
        a.set_xlabel(l); a.set_ylim(0); a.set_title(f"({n})", loc="left")
    ax[1].set_ylabel(r"$T_{\rm vp}\,\Lambda$", labelpad=1); ax[3].legend(fontsize=6.5, loc="lower center"); ax[3].set_xscale("log"); ax[3].set_xticks([0.005, 0.01, 0.025, 0.05]); ax[3].set_xticklabels(["0.005", "0.01", "0.025", "0.05"], fontsize=6.5); ax[3].minorticks_off(); finish(fig, "fig_interaction")


def fig_neurons():
    R = load("neuron_parameters"); S = list(dict.fromkeys(r["set"] for r in R if r["T_LT"])); M = [("NGRC", "o"), ("NGRC-Ch", "o"), ("ESP-NGRC-Ch", "o"), ("KARC", "s"), ("ESP-KARC", "s")]; fig, ax = plt.subplots(figsize=(3.4, 3.6))
    for i, s in enumerate(S[::-1]):
        for j, (m, mk) in enumerate(M):
            r = next(q for q in R if q["set"] == s and q["method"] == m); y = i + 0.15 * (2 - j); c = GREY if m == "NGRC" else col(m); ax.plot(r["T_LT"][1:], [y, y], color=c, lw=1); ax.plot(r["T_LT"][0], y, mk, ms=4, mfc=c if full(m) else "white", mec=c, mew=1, label=m if i == 0 else None)
    ax.set_yticks(range(len(S))); ax.set_yticklabels([s.replace("k1", "$k_1$").replace("eta", r"$\eta$").replace(", r = 0.0078", ",\nr = 0.0078").replace(", I = 3.5", ",\nI = 3.5") for s in S[::-1]], fontsize=7); ax.set_xlabel(r"$T_{\rm vp}$ (Lyapunov times)"); ax.set_xlim(0); ax.legend(fontsize=6.5, loc="best"); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); finish(fig, "fig_neurons")


def fig_spatiotemporal():
    """Space-time plots: truth, additive KARC, quadratic NGRC, and their errors."""
    fig, ax = plt.subplots(2, 5, figsize=(7.1, 4.6), gridspec_kw=dict(wspace=0.12, hspace=0.42)); M = ["KARC, order 1", "NGRC, degree 2"]
    for i, (s, t, lim) in enumerate((("lorenz96", "Lorenz-96, 40 sites", 9), ("ks", "Kuramoto-Sivashinsky, $L=22$", 7))):
        R = {r["method"]: r for r in load(s)}; first = True
        for j, m in enumerate(M):
            r = R[m]; u, p = np.array(r["show"]["true"]), np.array(r["show"]["pred"]); bad = np.abs(p).max(1) > 2; p[bad.argmax() if bad.any() else len(p):] = np.nan; T = np.arange(len(u)) * r["show"]["dt"] * r["lyap"]; k = int(np.searchsorted(T, lim)); ext = [0, u.shape[1], 0, T[k - 1]]; kw = dict(aspect="auto", origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True, interpolation="nearest")
            if first: ax[i, 0].imshow(u[:k], **kw); ax[i, 0].set_title("truth", loc="left", fontsize=8); first = False
            ax[i, 1 + 2 * j].imshow(p[:k], **kw); ax[i, 2 + 2 * j].imshow((p - u)[:k], **kw); ax[i, 1 + 2 * j].set_title(m, loc="left", fontsize=8); ax[i, 2 + 2 * j].set_title("minus truth", loc="left", fontsize=8); [ax[i, z + 2 * j].axhline(r["T"]["0.4"][0], color=INK, lw=0.9, ls=":") for z in (1, 2)]
        ax[i, 0].set_ylabel(t + "\ntime (Lyapunov times)", fontsize=8); [a.set_yticklabels([]) for a in ax[i, 1:]]; [a.set_xlabel("site", labelpad=1) for a in ax[i]]
    finish(fig, "fig_spatiotemporal")


def fig_dimension():
    R = load("dimension"); fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=0.5)); M = [("local NGRC, degree 2, k = 1", BLUE, "o", "local quadratic, $k=1$"), ("local NGRC, degree 2, k = 2", BLUE, "s", "local quadratic, $k=2$"), ("global NGRC, degree 2", VIOLET, "D", "global quadratic, $k=1$"), ("global KARC, order 1", ORANGE, "^", "global additive, $k=1$")]
    for m, c, mk, l in M:
        r = [q for q in R if q["method"] == m]; N = [q["N"] for q in r]; ax[0].plot(N, [q["T"]["0.4"][0] for q in r], mk + "-", color=c, ms=4, lw=1, mfc="white" if mk == "o" else c, label=l); ax[1].plot(N, [q["d"] for q in r], mk + "-", color=c, ms=4, lw=1, mfc="white" if mk == "o" else c)
        if m.startswith("global"): ax[2].plot(N, [q["t_solve"] + q["t_gram"] for q in r], mk + "-", color=c, ms=4, lw=1); ax[2].plot(N, [1000 * q["t_step"] for q in r], mk + ":", color=c, ms=4, lw=1, mfc="white")
        else: ax[2].plot(N, [1000 * q["t_step"] for q in r], mk + ":", color=c, ms=4, lw=1, mfc="white")
    for a in ax: a.set_xscale("log", base=2); a.set_xticks([8, 16, 32, 64, 128]); a.set_xticklabels(["8", "16", "32", "64", "128"]); a.set_xlabel("number of sites $N$")
    ax[1].set_yscale("log"); ax[2].set_yscale("log"); ax[0].set_ylabel(r"$T_{0.4}$ (Lyapunov times)"); ax[1].set_ylabel("features"); ax[2].set_ylabel("training (s, solid)\nstep (ms, dotted)"); ax[0].set_ylim(0, 10); ax[0].legend(fontsize=6.3, loc="upper left"); [a.set_title(l, loc="left") for a, l in zip(ax, ("(a)", "(b)", "(c)"))]; finish(fig, "fig_dimension")


def fig_conditioning():
    R = load("conditioning"); fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m, c, mk, l in (("monomial", BLUE, "o", "NGRC (monomials)"), ("chebyshev", BLUE, "s", "NGRC-Ch"), ("fourier-1", ORANGE, "^", "KARC, order 1")):
        for src in ("lorenz", "uniform"):
            r = [q for q in R if q["map"] == m and q["data"] == src]
            ax.plot([q["d"] for q in r], [q["cond_scaled"] for q in r], mk + ("-" if src == "lorenz" else ":"), color=c, ms=4.5, lw=1, mfc="white" if m == "monomial" else c, label=l if src == "lorenz" else None)
    ax.text(300, 3e10, "Lorenz delay\nvectors", fontsize=7.5, ha="right", color=INK); ax.text(1100, 2e3, "independent\ninputs", fontsize=7.5, ha="right", color=INK)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of features"); ax.set_ylabel("condition number"); ax.legend(fontsize=7.5, loc="upper left"); finish(fig, "fig_conditioning")


def fig_finance():
    R = load("finance"); M = ["linear", "linear, signed", "linear, 7 markets", "GARCH", "EGARCH", "NGRC", "NGRC, signed", "NGRC, 7 markets", "KARC, order 1", "KARC, order 2", "KARC, order 2, signed"]; mk = {1: "o", 5: "s", 20: "^"}
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 3.5), sharey=True, gridspec_kw=dict(wspace=0.08)); c = lambda m: GREY if "linear" in m or "GARCH" in m else ORANGE if "KARC" in m else BLUE
    for a, (t, l) in zip(ax, (("return", "(a) returns"), ("absolute return", "(b) absolute returns"), ("squared return", "(c) squared returns"))):
        for i, m in enumerate(M[::-1]):
            for j, H in enumerate((1, 5, 20)):
                v = [r["rel_rmse"] for r in R if r["task"] == t and r["method"] == m and r["H"] == H and r["window"] == "expanding"]; y = i + 0.24 * (1 - j)
                if not v or (t != "return" and m == "linear"): continue
                a.plot(v, [y] * len(v), "|", ms=4, color=c(m), mew=0.7, alpha=0.7); a.plot(np.mean(v), y, mk[H], ms=4, mfc="white", mec=c(m), mew=1.1)
        a.axvline(1, color=INK, lw=0.8); a.set_title(l, loc="left"); a.set_xlabel("RMSE / RMSE of the reference"); a.set_yticks(range(len(M))); a.set_yticklabels(M[::-1]); a.tick_params(axis="y", length=0); a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    ax[0].set_xlim(0.965, 1.06); ax[1].set_xlim(0.85, 1.2); ax[2].set_xlim(0.78, 1.22); fig.legend(handles=[plt.Line2D([], [], marker=mk[H], ls="", mfc="white", mec=INK, ms=4.5, label=f"{H} day" + "s" * (H > 1)) for H in mk], ncol=3, loc="lower center", bbox_to_anchor=(0.52, -0.08)); finish(fig, "fig_finance")


if __name__ == "__main__":
    want = sys.argv[2:] or [k for k in list(globals()) if k.startswith("fig_")]
    for k in want:
        try: globals()[k]()
        except FileNotFoundError as e: print(k, "skipped, run the experiment first:", e.filename)

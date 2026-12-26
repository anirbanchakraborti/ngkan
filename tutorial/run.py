"""Run the two tutorial modules on all five models (about 10 minutes on two cores) and store what the figures need."""
import os, sys, pickle, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
import karc_rckan as K, ngrc_four_methods as N
HERE = os.path.dirname(os.path.abspath(__file__))


def compact(r, maps):
    """Keep one test start (median valid time of x for the constrained model) in original units, and all scores."""
    S, inv = r["S"], [q.inverse for q in r["norms"]]; ref = next(q for q in r["rows"] if q["method"].startswith("Hybrid") and q["component"] == "x")["Tvp_all"]; i = int(np.argsort(ref)[len(ref) // 2]); out = {}
    for m, p in r["pred"].items():
        if m == "AS-NGRC-Ch": out[m] = dict(pred=[inv[c](q)[:40000].astype("f4") for c, q in enumerate(p)], true=[inv[c](q)[:40000].astype("f4") for c, q in enumerate(r["truth_as"])], T=None, escape=None); continue
        bad = np.abs(p[0][i]) >= 2; end = int(bad.argmax()) if bad.any() else len(bad)
        out[m] = dict(pred=[inv[c](q[i][:end]).astype("f4") for c, q in enumerate(p)], true=[inv[c](q[i]).astype("f4") for c, q in enumerate(r["truth"])], T=float(next(q for q in r["rows"] if q["method"] == m and q["component"] == "x")["Tvp_all"][i]), escape=end * S["h"] if bad.any() else None)
    return dict(title=S["title"], comps=S["comps"], h=S["h"], t_show=S["t_show"], t_phase=S.get("t_phase"), rows=r["rows"], runs=out)


def trim(r, n_max=20000):
    """Keep only what the figures show: the plotted time span, thinned to at most n_max samples, without y."""
    n = int(round(max(r["t_show"], r["t_phase"] or 0) / r["h"])); k = max(1, n // n_max); k = 4 if k > 1 else 1; r["h"] *= k
    for q in r["runs"].values():
        for w in ("pred", "true"): q[w] = [np.round(v[:n:k], 3).astype("f4") if j != 1 else None for j, v in enumerate(q[w])]
    return r


D = {}
for name in ["hr_classical", "hr_bluesky", "hr_magnetic", "lorenz", "logistic"]:
    a, b = compact(N.run_system(name, N.SYSTEMS[name]), N), compact(K.run_system(name, K.SYSTEMS[name]), K); a["runs"].update(b["runs"]); a["rows"] = a["rows"] + b["rows"]; a.update(t_show=b["t_show"], t_phase=b["t_phase"]); D[name] = trim(a)
    with gzip.open(os.path.join(HERE, "results.pkl.gz"), "wb") as f: pickle.dump(D, f)

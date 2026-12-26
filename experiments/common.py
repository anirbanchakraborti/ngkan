"""Shared protocol: tuning segments | validation starts | test segments | test starts, all disjoint."""
import json, os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from ngkan.features import TotalDegree, KARC
from ngkan.models import Regression, Scaler, delay_matrix
from ngkan.reservoir import Reservoir
from ngkan.metrics import valid_time, median_ci, wasserstein, Climate, joint_histogram
from ngkan import systems as S
RES = os.path.join(ROOT, "results"); os.makedirs(RES, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w") as f:
        json.dump(obj, f, separators=(',', ':'), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load(name):
    with open(os.path.join(RES, name + ".json")) as f: return json.load(f)


def segments(U, n_runs, warm, n, gap):
    """n_runs windows of warm + n samples, successive starts `gap` samples apart."""
    return np.stack([U[i * gap:i * gap + warm + n] for i in range(n_runs)])


def score(model, seg, warm, n, h, bound=2.0):
    P, esc = model.rollout(seg[:, :warm], n, bound)
    return P, esc, valid_time(P, seg[:, warm:], h)


def key(esc, T):
    """Selection rule used for every method: fewest escapes first, then longest median valid time."""
    return (-float(np.mean(np.isfinite(esc))), float(np.median(T)))

"""Cost at the settings chosen in the main benchmark: weights, training time, time per forecast step, memory of the normal equations.  One thread."""
import os
for v in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "1"
from common import *
import importlib; B = importlib.import_module("01_benchmark_scalar"); from ngkan.kan import LastLayer


def main():
    out = []
    for name in ("lorenz_x", "hr_classical"):
        R0 = load("benchmark_" + name); c = B.CFG[name]; Sy = S.SYSTEMS[name]; h, odd, k, s = Sy["h"], Sy["odd"], c["k"], c["s"]; ntr = int(c["t_train"] / h); X = S.sample(name, ntr + 3000); U = Scaler(X, odd)(X); MAPS = B.dictionaries(k, odd, c["degs"]); st = U[None, -3000:]
        for m, r in R0["methods"].items():
            q = r["config"]

            def train():
                if m.startswith("RC") or m.startswith("ESP-RC"): return Reservoir(1, odd=odd, seed=100, **{z: q[z] for z in ("N", "G", "rho", "leak", "sigma", "bias")}).fit(U[:ntr], h).solve(q["beta"], q.get("lam"))
                if "KAN" in m: net, _ = B.train_kan(U[:ntr], k, s, h, odd, q["hidden"], q["G"], seed=50); return Regression(LastLayer(net, odd), U[:ntr], k, s, h).model(q["beta"], q.get("lam"))
                return Regression(MAPS[m.replace("ESP-", "")][q["map"]](), U[:ntr], k, s, h).model(q["beta"], q.get("lam"))
            M = train(); t0 = time.time(); M = train(); tt = time.time() - t0; runs = np.repeat(st[:, -500:], 400, 0); M.rollout(runs, 100); t0 = time.time()       # 100 steps: before any model escapes
            for _ in range(5): M.rollout(runs, 100)
            ti = (time.time() - t0) / 5 / 400 / (100 + (500 if hasattr(M, "Win") else 0)); d = q["d"] if "KAN" not in m or "RC" in m else M.fmap.d
            out.append(dict(system=name, method=m, parameters=q["d"], d_ridge=d, train=tt, step=ti, gram_MB=d * d * 8 / 1e6, T=r["T"]["0.01"]["median"] * R0["lyap"])); print(out[-1], flush=True)
    save("cost", out)


if __name__ == "__main__": main()

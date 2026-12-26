"""Data for the figure of the test systems: trajectories, bifurcation diagrams, Lyapunov exponents."""
from common import *
import numba as nb


@nb.njit(parallel=True, cache=True)
def sweep(which, v0, P, dt, n_skip, n, nmax, comp, thr, amp):
    out = np.full((len(P), nmax), np.nan)
    for i in nb.prange(len(P)):
        q = S.spike_intervals(which, v0, P[i], dt, n_skip, n, nmax, comp, thr, amp); out[i, :len(q)] = q
    return out


def main():
    out = {}
    def go(name, which, v0, base, idx, vals, dt, skip, n, comp, thr, amp):
        P = np.repeat(base[None], len(vals), 0); P[:, idx] = vals
        out[name] = sweep(which, np.array(v0, float), P, dt, int(skip / dt), int(n / dt), 60, comp, thr, amp); out[name + "_p"] = vals; print(name, flush=True)
    go("hr_classical", S.HR, [-1.6, -10, 2, 0], S.hr_par(), 7, np.linspace(1.2, 4, 1200), 0.02, 1500, 3000, 0, 0.0, False)
    go("hr_bluesky", S.HR, [-1, -5, 1, 0], S.hr_par(c=-3.0, x0=-1.4, r=0.002, I=5.0), 8, np.linspace(0, 0.1, 1200), 0.02, 4000, 5000, 0, 0.0, False)
    go("hr_bluesky_chaotic", S.HR, [0.1, 0, 0, 0], S.hr_par(c=-3.0, x0=-1.4, I=5.0, eta=0.079), 6, np.linspace(0.002, 0.012, 1200), 0.02, 4000, 3000, 0, 0.0, False)
    go("hr_magnetic", S.HR, [-1.6, -10, 2, 0], S.hr_par(), 13, np.linspace(0, 1.2, 1200), 0.02, 1500, 3000, 0, 0.0, False)
    go("lorenz", S.LORENZ, [1, 1, 1, 0], S.lorenz_par(), 1, np.linspace(25, 320, 1200), 0.002, 60, 60, 2, -1e9, True)
    r = np.linspace(2.5, 4, 1500); out["logistic_p"] = r; out["logistic"] = np.array([S.logistic(0.2, q, 100) for q in r])
    for n in ("hr_classical", "hr_bluesky", "hr_bluesky_chaotic", "hr_magnetic", "lorenz_x"):
        Sy = S.SYSTEMS[n]; out["traj_" + n] = S.integrate(Sy["which"], np.array(Sy["v0"], float), Sy["p"], Sy["dt"], int(Sy["h"] / Sy["dt"]), 30000 if n != "lorenz_x" else 5000, int(Sy["trans"] / Sy["h"]))
        out["lyap_" + n] = S.largest_lyapunov(Sy["which"], np.array(Sy["v0"], float), Sy["p"], Sy["dt"], int(Sy["trans"] / Sy["dt"]), 6_000_000); print(n, out["lyap_" + n])
    # does chaos survive a change of one constant by 5 %?
    sens = {}
    for n, names in (("hr_classical", "a b c d s x0 r I".split()), ("lorenz_x", "sigma rho beta".split())):
        Sy = S.SYSTEMS[n]; T = 20000 if n != "lorenz_x" else 5000; sens[n] = {}
        for i, q in enumerate(names):
            for f in (0.95, 1.05): p = Sy["p"].copy(); p[i] *= f; sens[n][f"{q} x {f}"] = S.largest_lyapunov(Sy["which"], np.array(Sy["v0"], float), p, Sy["dt"], int(5000 / Sy["dt"]), int(T / Sy["dt"]))
        print(n, "still chaotic:", sum(v > 0.003 for v in sens[n].values()), "of", len(sens[n]), {k: round(v, 4) for k, v in sens[n].items()})
    save("sensitivity", sens); np.savez_compressed(os.path.join(RES, "test_systems.npz"), **out)


if __name__ == "__main__": main()

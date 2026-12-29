"""Step 1. Strength of the single synapse that makes one cell model fire at the target rate, without a field.

    python tune_presynaptic.py --cell 16 --cores 4

It replaces the search of tuning/main_surrogate_opt2.py (five parameters, 50 to about 1,300 simulations of 5 s per
cell and rate, full axon) for this study. Only one number is unknown here, and most of the work runs on a cell with
a short axon, which is 5 to 13 times faster:
  1. short axon: find roughly where the cell starts to fire (a few seconds per strength);
  2. short axon: longer runs from 0.7 to 4 times the target rate, then fit rate against strength and read off the
     target. Higher rates give more spikes per second of computing, so they carry the fit;
  3. full axon: two runs correct the strength for the missing axon;
  4. full axon: check with input the tuning never saw (--check_seconds 0 leaves it out).
Writes tuning/cell_<id>.json. An exact 1 Hz is not needed: the surrogate sets the rate of its trains itself."""
import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings as S
from common import save_json, tuning_file
from presynaptic import PresynapticCell, rate_hz
from spikes import input_times
from tuning import find_strength, fit_curve, fit_shift, strength_for

_cell = None


def _init(cell_id, dt, cut):
    global _cell
    _cell = PresynapticCell(cell_id, dt=dt, cut_axon_um=cut)


def _count(job):
    """(spikes, seconds counted, computing seconds) for (strength, seconds, purpose, segment)."""
    weight, seconds, purpose, segment = job
    ms, t0 = seconds * 1000 + S.DISCARD_MS, time.process_time()
    x = input_times(S.INPUT_RATE_HZ, ms, _cell.cell_id, 0, segment, purpose)
    r = _cell.run(weight, x, total_ms=ms)
    s = (r["stop_ms"] - S.DISCARD_MS) / 1000
    return round(rate_hz(r["spikes_ms"], r["stop_ms"]) * s), s, time.process_time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=int, required=True)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--rough_seconds", type=float, default=5.0)
    p.add_argument("--fit_seconds", type=float, default=20.0)
    p.add_argument("--full_seconds", type=float, default=10.0)
    p.add_argument("--check_seconds", type=float, default=10.0, help="per core")
    p.add_argument("--dt", type=float, default=0.025, help="ms; the study runs use a finer step for the 2 kHz field")
    p.add_argument("--axon", type=float, default=S.AXON_CUT_UM, help="um of axon kept in the fast runs")
    a = p.parse_args()
    target, log, cost = S.TARGET_RATE_HZ, [], {"short_axon": 0.0, "full_axon": 0.0}

    def ask(pool, axon, jobs):
        out = list(pool.map(_count, jobs))
        for j, (n, s, c) in zip(jobs, out):
            log.append({"axon": axon, "strength_uS": j[0], "spikes": n, "seconds": s, "purpose": j[2]})
            cost[axon] += c
        return out

    spawn = mp.get_context("spawn")          # an executor stops when a cell cannot be built; mp.Pool would retry for ever
    with ProcessPoolExecutor(a.cores, spawn, _init, (a.cell, a.dt, a.axon)) as pool:
        n, s, _ = ask(pool, "short_axon", [(0.0, 3.0, 1, 0)])[0]
        if n / s >= target:
            raise SystemExit(f"cell {a.cell} fires at {n / s:.1f} Hz without any input, so one excitatory synapse cannot "
                             f"bring it to {target} Hz")
        rough, _ = find_strength(lambda w: [n / s for n, s, _ in ask(pool, "short_axon", [(x, a.rough_seconds, 1, 0) for x in w])],
                                 2 * target, 1e-4, 1e-2, rounds=0, points=max(a.cores, 3), width=2)
        ask(pool, "short_axon", [(rough * f, a.fit_seconds, 1, 1) for f in np.geomspace(0.5, 2.0, max(a.cores, 4))])
        use = [r for r in log if 0 < r["strength_uS"] <= 4 * rough]
        A, K = fit_curve([r["strength_uS"] for r in use], [r["spikes"] for r in use], [r["seconds"] for r in use])
        w_short = strength_for(target, A, K)
    with ProcessPoolExecutor(a.cores, spawn, _init, (a.cell, a.dt, None)) as pool:
        w3 = strength_for(min(3 * target, 0.8 * np.exp(A)), A, K)
        jobs = [(w, a.full_seconds / 2, 1, seg) for w in (w3, w_short) for seg in (2, 3)]
        full = ask(pool, "full_axon", jobs)
        shift = fit_shift([j[0] for j in jobs], [f[0] for f in full], [f[1] for f in full], A, K)
        weight, tuning_cost = w_short * shift, dict(cost)
        check = ask(pool, "full_axon", [(weight, a.check_seconds, 2, k) for k in range(a.cores)]) if a.check_seconds else []
    n, s = sum(c[0] for c in check), sum(c[1] for c in check)
    save_json(tuning_file(a.cell), {
        "cell_id": a.cell, "weight_uS": weight, "target_hz": target, "input_rate_hz": S.INPUT_RATE_HZ,
        "weight_short_axon_uS": w_short, "full_axon_factor": shift, "curve_a_k": [A, K],
        "check_rate_hz": n / s if s else None, "check_spikes": n, "check_seconds": s,
        "tuning_core_hours": {k: v / 3600 for k, v in tuning_cost.items()},
        "check_core_hours": (sum(cost.values()) - sum(tuning_cost.values())) / 3600, "dt_ms": a.dt, "runs": log})
    print(f"cell {a.cell}: {weight:.3g} uS (short axon {w_short:.3g}, factor {shift:.2f}), tuning took "
          f"{sum(tuning_cost.values()) / 3600:.2f} core-hours" + (f"; check {n / s:.2f} Hz from {n} spikes" if s else ""))


if __name__ == "__main__":
    main()

"""Step 1. Strength of the single synapse that makes one cell model fire at the target rate, without a field.

    python tune_presynaptic.py --cell 16 --cores 4

It replaces the search of tuning/main_surrogate_opt2.py (five parameters, 50 to about 1,300 simulations of 5 s per
cell and rate) for this study. Only one number is unknown here, and the cell is built without the parts that only the
field needs, which makes runs 5 to 7 times faster. The full axon is kept: a shortened one gives wrong strengths, by
a factor of 4 for a large and 24 for a nest basket cell. Even after a correction they fired at 9 and 13 Hz.
  1. a run without input has to stay silent;
  2. find roughly where the cell starts to fire (a few seconds per strength);
  3. longer runs around that strength, then fit rate against strength and read off the target;
  4. check with input the tuning never saw (--check_seconds 0 leaves it out). Too far from the target: nothing is saved.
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
from tuning import find_strength, fit_curve, strength_for

_cell = None


def _init(cell_id, dt):
    global _cell
    _cell = PresynapticCell(cell_id, dt=dt, field=False)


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
    p.add_argument("--rough_seconds", type=float, default=4.0)
    p.add_argument("--fit_seconds", type=float, default=10.0, help="per run, four runs or one per core")
    p.add_argument("--check_seconds", type=float, default=10.0, help="per core")
    p.add_argument("--dt", type=float, default=0.025, help="ms; the study runs use a finer step for the 2 kHz field")
    a = p.parse_args()
    target, log, cost = S.TARGET_RATE_HZ, [], [0.0]

    def ask(pool, jobs):
        out = list(pool.map(_count, jobs))
        for j, (n, s, c) in zip(jobs, out):
            log.append({"strength_uS": j[0], "spikes": n, "seconds": s, "purpose": j[2]})
            cost[0] += c
        return out

    # an executor stops when a cell cannot be built; mp.Pool would retry for ever
    with ProcessPoolExecutor(a.cores, mp.get_context("spawn"), _init, (a.cell, a.dt)) as pool:
        n, s, _ = ask(pool, [(0.0, 2.0, 1, 0)])[0]
        if n / s >= target:
            raise SystemExit(f"cell {a.cell} fires {n} times in {s:.0f} s without any input, so it cannot be tuned. "
                             "See the holding current in cell_list.py")
        points = max(a.cores, 4)
        rough, _ = find_strength(lambda w: [n / s for n, s, _ in ask(pool, [(x, a.rough_seconds, 1, 0) for x in w])],
                                 target, 1e-5, 1e-2, rounds=0, points=points, width=1.5)
        ask(pool, [(rough * f, a.fit_seconds, 1, 1 + i) for i, f in enumerate(np.geomspace(0.8, 1.4, points))])
        use = [r for r in log if rough / 2 <= r["strength_uS"] <= 2 * rough]
        A, K = fit_curve([r["strength_uS"] for r in use], [r["spikes"] for r in use], [r["seconds"] for r in use])
        weight, tuning_cost = strength_for(target, A, K), cost[0]
        check = ask(pool, [(weight, a.check_seconds, 2, k) for k in range(a.cores)]) if a.check_seconds else []
    n, s = sum(c[0] for c in check), sum(c[1] for c in check)
    if s and not target / 3 <= n / s <= 3 * target:
        raise SystemExit(f"cell {a.cell}: the check gave {n / s:.2f} Hz for a target of {target} Hz. Nothing saved")
    save_json(tuning_file(a.cell), {
        "cell_id": a.cell, "weight_uS": weight, "target_hz": target, "input_rate_hz": S.INPUT_RATE_HZ, "curve_a_k": [A, K],
        "check_rate_hz": n / s if s else None, "check_spikes": n, "check_seconds": s, "tuning_core_hours": tuning_cost / 3600,
        "check_core_hours": (cost[0] - tuning_cost) / 3600, "dt_ms": a.dt, "runs": log})
    print(f"cell {a.cell}: {weight:.3g} uS, tuning took {tuning_cost / 3600:.2f} core-hours"
          + (f"; check {n / s:.2f} Hz from {n} spikes" if s else ""))


if __name__ == "__main__":
    main()

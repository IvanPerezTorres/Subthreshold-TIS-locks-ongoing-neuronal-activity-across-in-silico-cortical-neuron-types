"""Step 4. Excitatory strength that makes one postsynaptic cell fire at 1 Hz with no field anywhere.

python tune_postsynaptic.py --cell 6 --inputs 500 --cores 4
Repeated for every total number of inputs, so that a larger network is not simply a more active one."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings as S
from common import post_tuning_file, save_json
from network_inputs import trains
from postsynaptic import PostsynapticCell
from surrogate import Surrogate, load, placeholder_model
from tuning import find_strength

_cell = _sur = None


def _init(cell_id, n_inputs, placeholder):
    global _cell, _sur
    _cell = PostsynapticCell(cell_id, 0, n_inputs)
    _sur = Surrogate(placeholder_model()) if placeholder else load()


def _rate(job):
    scale, seconds, seed = job
    ms = seconds * 1000 + S.DISCARD_MS
    _cell.drive(trains(_sur, _cell.inputs, 0, seed, "baseline", 0.0, 0, ms), scale)
    s = _cell.run(ms)["spikes_ms"]
    return float(np.sum(s >= S.DISCARD_MS) / seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", type=int, required=True)
    p.add_argument("--inputs", type=int, default=S.N_INPUTS)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--placeholder", action="store_true", help="use Poisson trains instead of the fitted surrogate")
    a = p.parse_args()
    # an executor stops when a cell cannot be built; mp.Pool would retry for ever
    with ProcessPoolExecutor(a.cores, mp.get_context("spawn"), _init, (a.cell, a.inputs, a.placeholder)) as pool:
        def rates_of(xs):
            return list(pool.map(_rate, [(x, a.seconds, 900001) for x in xs]))
        scale, history = find_strength(rates_of, S.TARGET_RATE_HZ, 0.3, 3.0, points=max(a.cores, 3), limits=(1e-3, 100))
        check = list(pool.map(_rate, [(scale, a.seconds, 910000 + k) for k in range(a.cores)]))
    save_json(post_tuning_file(a.cell, a.inputs), {
        "cell_id": a.cell, "inputs": a.inputs, "excitatory_scale": scale, "check_rate_hz": float(np.mean(check)),
        "check_spikes": round(sum(check) * a.seconds), "placeholder_trains": a.placeholder, "history_scale_hz": history})
    print(f"cell {a.cell}, {a.inputs} inputs: scale {scale:.3g}, check {np.mean(check):.2f} Hz")


if __name__ == "__main__":
    main()

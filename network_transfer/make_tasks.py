"""Write the task list of one stage: one command per line, finished ones left out.

python make_tasks.py STAGE > tasks.txt     stages: tune, presynaptic, tune_post, network, larger, connected,
tune_baskets, presynaptic_baskets"""
import sys

import settings as S
from common import net_file, network_cells, post_tuning_file, pre_file, tuning_file

CORES = "${SLURM_CPUS_PER_TASK:-1}"


def _tune(cells):
    for c in cells:
        if not tuning_file(c).exists():
            yield f"tune_presynaptic.py --cell {c} --cores {CORES}"


def _presynaptic(cells):
    for (cond, e), copies in S.PRE_COPIES.items():
        for c in cells:
            for k in range(copies):
                if not pre_file(c, k, 0, cond, e).exists():
                    yield f"run_presynaptic.py --cell {c} --copy {k} --condition {cond} --peak {e:g}"


def _tune_post():
    for n in [S.N_INPUTS] + S.LARGER_TOTALS:
        for c in sorted({c for c, _ in S.NETWORK}):
            if not post_tuning_file(c, n).exists():
                yield f"tune_postsynaptic.py --cell {c} --inputs {n} --cores {CORES}"


CONTROLS = [("HFS", e, m) for e, m in S.HFS_RUNS] + [("SHIFTED", e, m) for e, m in S.SHIFTED_RUNS]


def _runs(connected, inputs, stims, controls):
    conditions = ([("baseline", 0.0, 0)] + [("TIS", e, m) for e in S.STUDY_PEAKS for m in stims]
                  + controls)
    neurons = range(len(network_cells(S.NETWORK)))
    for seed in range(S.NET_SEEDS):
        for cond, e, m in conditions:
            args = f"--condition {cond} --peak {e:g} --inputs {inputs} --stimulated {m} --seed {seed}"
            missing = [i for i in neurons if not net_file(connected, cond, e, inputs, m, seed, i).exists()]
            if connected and missing:
                yield f"run_network.py --connected {args}"
            elif not connected:
                yield from (f"run_network.py --neuron {i} {args}" for i in missing)


STAGES = {
    "tune": lambda: _tune(S.PRESYNAPTIC_CELLS), "presynaptic": lambda: _presynaptic(S.PRESYNAPTIC_CELLS),
    "tune_baskets": lambda: _tune(S.BASKET_CELLS), "presynaptic_baskets": lambda: _presynaptic(S.BASKET_CELLS),
    "tune_post": _tune_post,
    "network": lambda: _runs(False, S.N_INPUTS, S.N_STIMULATED, CONTROLS),
    "larger": lambda: (x for n in S.LARGER_TOTALS for x in _runs(False, n, [n], [])),
    "connected": lambda: _runs(True, S.N_INPUTS, S.N_STIMULATED, CONTROLS),
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(__doc__)
    for line in STAGES[sys.argv[1]]():
        print(line)

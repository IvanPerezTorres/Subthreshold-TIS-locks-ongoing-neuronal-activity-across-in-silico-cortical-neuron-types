"""File layout shared by all steps."""
import json
import os
from pathlib import Path

import numpy as np

RESULTS = Path(os.environ.get("TRANSFER_RESULTS", Path(__file__).resolve().parent.parent / "results" / "network_transfer")).resolve()


def condition_label(condition, peak):
    return "baseline" if condition == "baseline" or peak == 0 else f"{condition}_{peak:g}Vm"


def tuning_file(cell_id):
    return RESULTS / "tuning" / f"cell_{cell_id}.json"


def pre_file(cell_id, copy, segment, condition, peak, angle=0.0, turn=0.0):
    """Runs with the field turned away from the axon are kept apart, so that the surrogate never reads them."""
    label = condition_label(condition, peak)
    folder = RESULTS / "orientations" / f"{label}_angle_{angle:g}_turn_{turn:g}" if angle else RESULTS / "presynaptic" / label
    return folder / f"cell_{cell_id}_copy_{copy}_seg_{segment}.npz"


def post_tuning_file(cell_id, n_inputs):
    return RESULTS / "tuning_post" / f"cell_{cell_id}_inputs_{n_inputs}.json"


SURROGATE_FILE = RESULTS / "surrogate.json"


def net_file(connected, condition, peak, n_inputs, n_stim, seed, neuron):
    folder = "connected" if connected else "unconnected"
    return RESULTS / "network" / folder / f"{condition_label(condition, peak)}_inputs_{n_inputs}_stim_{n_stim}" / f"seed_{seed}_neuron_{neuron}.npz"


def save_npz(path, meta, **arrays):
    """Write through a temporary file, so an interrupted job never leaves a file that looks complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path) as z:
        return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}


def network_cells(network):
    """[(cell_id, copy), ...] of the postsynaptic network, in neuron order."""
    return [(c, k) for c, n in network for k in range(n)]

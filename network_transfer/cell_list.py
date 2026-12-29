"""Cells of this study: the 41 of paper 1 (config.CELL_NAMES, unchanged) and L5 basket cells kept in cells/."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
import config                                                                         # noqa: E402

EXTRA_DIR = Path(__file__).resolve().parent / "cells"
EXTRA_CELLS = {42: ("L5_LBC_cNAC187_1", "L5 LBC"), 43: ("L5_LBC_cNAC187_5", "L5 LBC"),
               44: ("L5_NBC_cNAC187_1", "L5 NBC"), 45: ("L5_NBC_cNAC187_2", "L5 NBC"), 46: ("L5_NBC_cNAC187_3", "L5 NBC")}
ALL_CELLS = list(range(1, len(config.CELL_NAMES) + 1)) + list(EXTRA_CELLS)


def cell_name(cell_id):
    return EXTRA_CELLS[cell_id][0] if cell_id in EXTRA_CELLS else config.cell_name(cell_id)


def cell_type(cell_id):
    return EXTRA_CELLS[cell_id][1] if cell_id in EXTRA_CELLS else config.cell_type(cell_id)


def cell_folder(cell_id, sim_dir):
    return (EXTRA_DIR if cell_id in EXTRA_CELLS else Path(sim_dir) / "cells") / cell_name(cell_id)


def holding_current_nA(cell_id):
    """Constant current into the soma. Zero for the cells of paper 1, as there. The basket cells of cells/ need it: with
    the full axon they fire at 11 to 23 Hz without any input. The value is the one Blue Brain gives with each model."""
    if cell_id not in EXTRA_CELLS:
        return 0.0
    return float((EXTRA_DIR / cell_name(cell_id) / "current_amps.dat").read_text().split()[0])

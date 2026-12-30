"""Loading NEURON and building a cell, with a check that the cell was built correctly.

Importing this module switches NEURON's graphical interface off, so it must come before any import of neuron. The cell
model of paper 1 imports neuron.gui, which starts a background thread that processes window events. That thread runs while
the hoc files build the cell: builds crash, hang, or finish with a wrong cell and no error. The -nogui option is enough on
Linux, but on Windows the thread still did this in 14 of 42 runs. So the thread is never started (no_window_thread), and
every build is also compared with cell_reference.json.

    python neuron_setup.py --check 16 37      build these cells and compare (no number: all cells)
    python neuron_setup.py --write            make cell_reference.json again, after a change to the cell models"""
import argparse
import contextlib
import faulthandler
import io
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM_DIR = Path(os.environ.get("TIS_SIM_DIR", ROOT / "simulation")).resolve()
REFERENCE = HERE / "cell_reference.json"
TOLERANCE = 1e-6                              # relative, for the sums; counts must be equal
BUILD_LIMIT_S = 900                           # a build takes seconds; one that is stuck ends the process, so that it cannot hold a cluster job


def no_gui():
    options = os.environ.get("NEURON_MODULE_OPTIONS", "")
    if "-nogui" in options.split():
        return
    if "neuron" in sys.modules:
        raise RuntimeError("NEURON was imported with its graphical interface on, so cells may be built wrongly. "
                           "Import neuron_setup first, or set NEURON_MODULE_OPTIONS=-nogui")
    os.environ["NEURON_MODULE_OPTIONS"] = f"-nogui {options}".strip()


no_gui()


def no_window_thread():
    """Put an empty module in the place of neuron.gui, so that paper 1's 'from neuron import h, gui, rxd' starts no thread."""
    import neuron
    loaded = sys.modules.get("neuron.gui")
    if hasattr(loaded, "timer"):
        loaded.timer.stop()                   # someone imported the real one before
    neuron.gui = sys.modules["neuron.gui"] = types.ModuleType("neuron.gui", "Empty on purpose: see neuron_setup.py")


def fingerprint(h):
    """Counts and sums that change when the shape, the channels, the wiring or the field positions of the cell change."""
    f = {"sections": 0, "segments": 0, "length_um": 0.0, "area_um2": 0.0, "axial_resistance_Mohm": 0.0,
         "capacitance": 0.0, "field_position_um": 0.0, "mechanisms": {}, "conductances": {}}
    for sec in h.allsec():
        f["sections"] += 1
        f["segments"] += sec.nseg
        f["length_um"] += sec.L
        for seg in sec:
            area, ri = seg.area(), seg.ri()
            f["area_um2"] += area
            f["capacitance"] += seg.cm * area
            f["axial_resistance_Mohm"] += ri if ri < 1e20 else 0.0
            for mech in seg:
                name = mech.name()
                f["mechanisms"][name] = f["mechanisms"].get(name, 0) + 1
                if name == "xtra":
                    f["field_position_um"] += abs(mech.x) + 2 * abs(mech.y) + 3 * abs(mech.z)
                for var in mech:
                    key = var.name()
                    if key.startswith("g") and ("bar" in key.lower() or key == "g_pas"):
                        f["conductances"][key] = f["conductances"].get(key, 0.0) + var[0] * area
    return f


def differences(found, expected, name=""):
    """List of what differs, as text."""
    if isinstance(expected, dict):
        return [d for k in sorted(set(found) | set(expected))
                for d in differences(found.get(k, 0), expected.get(k, 0), f"{name} {k}".strip())]
    same = found == expected if isinstance(expected, int) else math.isclose(found, expected, rel_tol=TOLERANCE, abs_tol=1e-12)
    return [] if same else [f"{name}: {found:.10g} instead of {expected:.10g}"]


def check_build(cell_id, found, field=True):
    reference = json.loads(REFERENCE.read_text())
    if str(cell_id) not in reference:
        raise RuntimeError(f"cell {cell_id} is not in {REFERENCE.name}: add it with python neuron_setup.py --write")
    expected = reference[str(cell_id)]
    if not field:
        expected["mechanisms"].pop("extracellular")
    wrong = differences(found, expected)
    if wrong:
        raise RuntimeError(f"cell {cell_id} was built wrongly, nothing was simulated. " + "; ".join(wrong[:5]))


def _load_hoc(h):
    for f in ("stdrun", "nrngui", "import3d", "interpCoordinates", "setPointers", "cellChooser_myelin"):
        h.load_file(f"{f}.hoc")               # same order as NeuronSim_myelin, which then finds them loaded


def hoc_proc(text, name):
    """The source of one hoc procedure."""
    start = text.index(f"proc {name}()")
    depth, i = 0, start
    while True:
        if text.startswith("//", i):
            i = text.index("\n", i)
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
        if text[i - 1] == "}" and depth == 0:
            return text[start:i]


def _leave_out_extracellular(h):
    """Redefine two procedures of paper 1 in memory, so that the cell has no 'extracellular' mechanism. Only the field
    needs it, and without it a run is 5 to 7 times faster. The files stay unchanged. xtra then writes its zero into itself."""
    chooser = hoc_proc(Path("cellChooser_myelin.hoc").read_text(encoding="utf-8"), "cell_chooser")
    pointers = hoc_proc(Path("setPointers.hoc").read_text(encoding="utf-8"), "setpointers")
    if chooser.count("insert extracellular\n") != 2:
        raise RuntimeError("cellChooser_myelin.hoc has changed: check _leave_out_extracellular()")
    chooser = chooser.replace("insert extracellular\n", "\n")
    changed = pointers.replace(' && ismembrane("extracellular")', "").replace("e_extracellular(x)", "es2_xtra(x)")
    if "extracellular" in changed or changed == pointers:
        raise RuntimeError("setPointers.hoc has changed: check _leave_out_extracellular()")
    if not (h(changed) and h(chooser)):
        raise RuntimeError("the changed hoc procedures could not be loaded")


def _add_extra_cells(h):
    """Append the cells of this study to paper 1's list, so that cell_chooser() finds them. Its files stay unchanged."""
    from cell_list import EXTRA_CELLS, cell_folder
    for cell_id in sorted(EXTRA_CELLS):       # cell_chooser() looks in simulation/cells/<name>
        path = os.path.relpath(cell_folder(cell_id, SIM_DIR), SIM_DIR / "cells").replace(os.sep, "/")
        h.cell_names.append(h.String(path))
        if int(h.cell_names.count()) != cell_id:
            raise RuntimeError(f"cell {cell_id} would become number {int(h.cell_names.count())}")


def build_cell(cell_id, dt, temp, verbose=False, check=True, field=True):
    """(h, NeuronSim_myelin) for a cell of paper 1 or of cells/, checked. Stops if the cell is not the expected one.
    field=False gives a faster cell with the same voltages, to which no field can be applied."""
    if not any((SIM_DIR / d).exists() for d in ("x86_64", "arm64", "nrnmech.dll")):
        raise SystemExit(f"Compile the mechanisms in {SIM_DIR} first. network_transfer/README.md gives the commands.")
    os.chdir(SIM_DIR)                         # the hoc files load each other by relative path
    sys.path.insert(0, str(SIM_DIR))
    import matplotlib
    matplotlib.use("Agg")
    faulthandler.dump_traceback_later(BUILD_LIMIT_S, exit=True, file=sys.__stderr__)
    with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
        from neuron import h
        no_window_thread()
        from Neuron_model_metrics_complete_axon import NeuronSim_myelin
        if cell_id > 41 or not field:
            _load_hoc(h)
        if not field:
            _leave_out_extracellular(h)
        if cell_id > 41:
            _add_extra_cells(h)
        sim = NeuronSim_myelin(human_or_mice=1, cell_id=cell_id, temp=temp, dt=dt, myelin=True)
    faulthandler.cancel_dump_traceback_later()
    if check:
        check_build(cell_id, fingerprint(h), field)
    return h, sim


def main():
    sys.path.insert(0, str(ROOT))
    import settings as S
    from cell_list import ALL_CELLS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", type=int, nargs="*")
    p.add_argument("--write", action="store_true")
    p.add_argument("--one", type=int, help=argparse.SUPPRESS)
    p.add_argument("--jobs", type=int, default=2, help="builds at the same time")
    a = p.parse_args()
    if a.one:
        h, _ = build_cell(a.one, S.DT_MS, S.TEMP_C, check=False)
        print("FINGERPRINT", json.dumps(fingerprint(h)))
        return
    if not a.write and a.check is None:
        p.error("give --check or --write")
    from concurrent.futures import ThreadPoolExecutor
    cells = a.check or ALL_CELLS

    def one(c):                               # a process of its own for every cell
        r = subprocess.run([sys.executable, __file__, "--one", str(c)], capture_output=True, text=True)
        lines = [x for x in r.stdout.splitlines() if x.startswith("FINGERPRINT ")]
        return json.loads(lines[0][12:]) if r.returncode == 0 and lines else None
    with ThreadPoolExecutor(a.jobs) as pool:
        found = dict(zip(cells, pool.map(one, cells)))
    failed = [c for c, f in found.items() if f is None]
    if a.write:
        if failed:
            raise SystemExit(f"cells {failed} could not be built, so nothing was written")
        REFERENCE.write_text(json.dumps({str(c): f for c, f in found.items()}, indent=1) + "\n")
        return print(f"wrote {len(found)} cells to {REFERENCE.name}")
    reference = json.loads(REFERENCE.read_text())
    wrong = {c: differences(f, reference[str(c)]) for c, f in found.items() if f}
    wrong = {c: d for c, d in wrong.items() if d}
    for c, d in wrong.items():
        print(f"cell {c}: " + "; ".join(d[:5]))
    print(f"{len(found) - len(failed) - len(wrong)} of {len(found)} cells are correct"
          + (f"; could not be built: {failed}" if failed else ""))
    sys.exit(bool(failed or wrong))


if __name__ == "__main__":
    main()

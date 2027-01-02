"""Checks that need NEURON and compiled mechanisms. Slow (minutes), so run by hand: python tests/check_neuron.py [part]
Parts: paper1, repeat, nofield, fastfield. None of them measures locking or its transfer."""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CODE = str(Path(__file__).resolve().parents[1])
sys.path[:0] = [CODE]
import settings as S                                                                  # noqa: E402
from presynaptic import PresynapticCell, find_spikes, waveform                        # noqa: E402
from spikes import input_times                                                        # noqa: E402

CELL, MS = 34, 30.0


def paper1():
    """The field and the integration give the voltage trace that paper 1's own stimulate() gives."""
    c = PresynapticCell(CELL, fast_field=False)
    mine = c.run(0.0, [], "TIS", amp=40.0, total_ms=MS, trace=True)
    t, w = waveform("TIS", 40.0, MS)
    c.sim.cell.save_path_plots = tempfile.mkdtemp()
    c.sim.cell.plot_sim_result = lambda *a, **k: None
    v, _, tt = c.sim.cell.stimulate(time_array=t, amp_array=w, sampling_rate=S.SAMPLING_RATE_HZ, delay_init=1, delay_final=1, use_savestate=False)
    n = np.searchsorted(tt, S.ONSET_MS + MS - 1)
    d = np.max(np.abs(v[:n] - mine["v"][:n]))
    print(f"paper1: largest difference {d:.2e} mV over {tt[n]:.0f} ms, {len(find_spikes(tt[:n], v[:n]))} spikes, field angle {c.field_angle_deg()[0]:.2f} deg")
    assert d < 1e-6


def repeat():
    """A second run in the same process equals the first, and input arrives when no field is applied too."""
    c = PresynapticCell(CELL, dt=0.025, field=False)
    x = input_times(S.INPUT_RATE_HZ, 1000, CELL, 0, 0)
    a, b, q = (c.run(w, x, total_ms=1000, trace=True) for w in (2e-3, 2e-3, 0.0))
    print(f"repeat: {len(a['spikes_ms'])} and {len(b['spikes_ms'])} spikes, {len(q['spikes_ms'])} without input")
    assert np.array_equal(a["v"], b["v"]) and not np.array_equal(a["v"], q["v"])


def nofield():
    """The faster cell without 'extracellular' gives the same voltages. NEURON holds one cell, so each has its own process."""
    def run(field):
        code = (f"import sys; sys.path[:0] = [{CODE!r}]\nfrom presynaptic import PresynapticCell\nimport numpy as np\n"
                f"r = PresynapticCell({CELL}, dt=0.025, field={field}, fast_field=False).run(2e-3, np.arange(10., 60., 5.), total_ms=80, trace=True)\n"
                f"np.save({str(Path(folder) / str(field))!r}, r['v'])")
        subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.DEVNULL)
        return np.load(Path(folder) / f"{field}.npy")
    with tempfile.TemporaryDirectory() as folder:
        a, b = run(True), run(False)
    print(f"nofield: largest difference {np.max(np.abs(a - b)):.1e} mV over 80 ms, peak {a.max():.0f} mV")
    assert np.max(np.abs(a - b)) < 1e-4 and a.max() > 0


def fastfield():
    """The field as a membrane current gives the voltages of paper 1's method: strong TIS, input that fires the cell, and
    voltages compared at the soma and at every 7th segment, for the field along the axon and at an angle."""
    def run(cell, angle, fast):
        out = str(Path(folder) / f"{cell}_{angle}_{fast}.npy")
        code = (f"import sys; sys.path[:0] = [{CODE!r}]\nfrom presynaptic import PresynapticCell\nimport numpy as np\n"
                f"c = PresynapticCell({cell}, angle_deg={angle}, turn_deg=30, fast_field={fast})\n"
                "rec = [c.h.Vector().record(s._ref_v, 0.1) for s in [s for sec in c.h.allsec() for s in sec][::7]]\n"
                "r = c.run(5e-3, [5., 6., 7., 8.], 'TIS', amp=20.0, total_ms=25.0)\n"
                f"assert len(r['spikes_ms'])\nnp.save({out!r}, np.array([np.array(x) for x in rec]))")
        t0 = time.time()
        subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.DEVNULL)
        return np.load(out), time.time() - t0
    with tempfile.TemporaryDirectory() as folder:
        for cell, angle in ((16, 0), (43, 60)):
            (a, ta), (b, tb) = run(cell, angle, False), run(cell, angle, True)
            print(f"fastfield: cell {cell}, {angle} deg: largest difference {np.max(np.abs(a - b)):.1e} mV in {len(a)} segments over "
                  f"25 ms at 40 V/m peak; {ta:.0f} s and {tb:.0f} s with building")
            assert np.max(np.abs(a - b)) < 1e-5


if __name__ == "__main__":
    for name in sys.argv[1:] or ["paper1", "repeat", "nofield", "fastfield"]:
        globals()[name]()

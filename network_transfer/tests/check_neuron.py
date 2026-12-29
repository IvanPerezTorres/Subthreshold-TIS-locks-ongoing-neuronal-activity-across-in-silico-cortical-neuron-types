"""Checks that need NEURON and compiled mechanisms. Slow (minutes), so run by hand: python tests/check_neuron.py [part]
Parts: paper1, repeat, nofield. None of them measures locking or its transfer."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import settings as S                                                                  # noqa: E402
from presynaptic import PresynapticCell, find_spikes, waveform                        # noqa: E402
from spikes import input_times                                                        # noqa: E402

CELL, MS = 34, 30.0


def paper1():
    """The field and the integration give the voltage trace that paper 1's own stimulate() gives."""
    c = PresynapticCell(CELL)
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
        code = (f"import sys; sys.path[:0] = {sys.path[:1]!r}\nfrom presynaptic import PresynapticCell\nimport numpy as np\n"
                f"r = PresynapticCell({CELL}, dt=0.025, field={field}).run(2e-3, np.arange(10., 60., 5.), total_ms=80, trace=True)\n"
                f"np.save({str(Path(folder) / str(field))!r}, r['v'])")
        subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.DEVNULL)
        return np.load(Path(folder) / f"{field}.npy")
    with tempfile.TemporaryDirectory() as folder:
        a, b = run(True), run(False)
    print(f"nofield: largest difference {np.max(np.abs(a - b)):.1e} mV over 80 ms, peak {a.max():.0f} mV")
    assert np.max(np.abs(a - b)) < 1e-4 and a.max() > 0


if __name__ == "__main__":
    for name in sys.argv[1:] or ["paper1", "repeat", "nofield"]:
        globals()[name]()

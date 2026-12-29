"""Checks that need NEURON and compiled mechanisms. Slow (minutes), so run by hand: python tests/check_neuron.py [part]
Parts: paper1, repeat. None of them measures locking or its transfer."""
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
    c = PresynapticCell(CELL, dt=0.025, cut_axon_um=S.AXON_CUT_UM)
    x = input_times(S.INPUT_RATE_HZ, 1000, CELL, 0, 0)
    a, b, q = (c.run(w, x, total_ms=1000, trace=True) for w in (2e-3, 2e-3, 0.0))
    print(f"repeat: {len(a['spikes_ms'])} and {len(b['spikes_ms'])} spikes, {len(q['spikes_ms'])} without input")
    assert np.array_equal(a["v"], b["v"]) and not np.array_equal(a["v"], q["v"])


if __name__ == "__main__":
    for name in sys.argv[1:] or ["paper1", "repeat"]:
        globals()[name]()

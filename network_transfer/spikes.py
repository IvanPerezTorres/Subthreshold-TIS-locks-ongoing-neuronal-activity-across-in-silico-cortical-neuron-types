"""Input spike trains, beat phase and phase-locking measures. NumPy only, no NEURON."""
import numpy as np

F_BEAT_HZ = 20.0


def input_times(rate_hz, t_stop_ms, cell_id, copy, segment, purpose=0):
    """Poisson arrival times (ms) at the single synapse of one neuron.

    The train depends only on (cell_id, copy, segment, purpose), never on the field, so baseline, TIS and
    HFS runs of the same neuron receive identical input. purpose: 0 = study runs, 1 = tuning, 2 = check of
    the tuned weight; the three never share a train.
    """
    rng = np.random.default_rng([int(purpose), int(cell_id), int(copy), int(segment)])
    n = rng.poisson(rate_hz * t_stop_ms / 1000.0)
    return np.sort(rng.uniform(0.0, t_stop_ms, n))


def beat_phase(t_since_onset_ms, f_beat=F_BEAT_HZ):
    """Beat phase (rad, 0..2pi), advancing evenly in time; 0 is the peak of the TIS envelope.

    Two sines that start together at 2000 and 2020 Hz have the envelope 2A|cos(pi 20 t)|, whose peak is at
    t = 0. Paper 1 used the Hilbert phase, which is uneven in time and gives unrelated spikes a PLV of ~0.10.
    """
    return np.mod(2 * np.pi * f_beat * np.asarray(t_since_onset_ms, float) / 1000.0, 2 * np.pi)


def plv(phases):
    phases = np.asarray(phases, float)
    return float(np.abs(np.mean(np.exp(1j * phases)))) if phases.size else float("nan")


def ppc(phases):
    """Pairwise phase consistency: PLV^2 without the bias from a small number of spikes."""
    n = np.size(phases)
    return float((n * plv(phases) ** 2 - 1) / (n - 1)) if n > 1 else float("nan")

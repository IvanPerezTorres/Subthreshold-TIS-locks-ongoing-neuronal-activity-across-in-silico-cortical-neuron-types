"""Spike trains of the presynaptic neurons of one postsynaptic neuron, and the connections inside the network."""
import numpy as np

import settings as S
from postsynaptic import stimulation_order
from cell_list import cell_name
from spikes import beat_phase


def trains(sur, inputs, neuron, seed, condition, peak, n_stim, ms):
    """One train per input. n_stim excitatory inputs are stimulated; all others, and inhibition, fire without a field.
    An input keeps its random numbers whatever the field or n_stim, so all conditions are paired.
    SHIFTED = TIS with a random delay within one beat for each stimulated input, which removes their common phase."""
    on = set(stimulation_order(inputs)[:n_stim])
    field = "TIS" if condition == "SHIFTED" else condition
    turn = np.random.default_rng([22, seed, neuron]).uniform(0, 2 * np.pi, len(inputs)) * (condition == "SHIFTED")
    return [sur.train(S.surrogate_type(mtype), field if k in on else "baseline", peak if k in on else 0.0, ms,
                      seed=[21, seed, neuron, k], rate_hz=S.TARGET_RATE_HZ, phase_shift=turn[k]) for k, (_, mtype, _) in enumerate(inputs)]


def input_locking(stimulated_trains, discard_ms):
    """Sum of unit phase vectors and number of spikes of the stimulated inputs, as they really occurred."""
    t = [x[x >= discard_ms] for x in stimulated_trains]
    t = np.concatenate(t) if t else np.zeros(0)
    z = np.exp(1j * beat_phase(t)).sum()
    return [float(z.real), float(z.imag), int(t.size)]


def connections(neurons, inputs, seed):
    """Connections inside the network: {target: {input index: source neuron}}.

    neurons = [(cell id, copy)]; inputs[target] = its input list. Each connection takes the place of one input of the
    same Blue Brain type as the source, with that input's contacts, delays and strength. The number of inputs, and so
    the total drive, stays the same with and without connections. The inputs stimulated last are replaced first."""
    if not S.CONNECT_PROB:
        raise SystemExit("set CONNECT_PROB in settings.py before running the network with connections")
    names = [cell_name(c) for c, _ in neurons]

    def prob(src, tgt):
        return next((p for (a, b), p in S.CONNECT_PROB.items() if names[src].startswith(a) and names[tgt].startswith(b)), 0.0)

    out = {}
    for tgt in range(len(neurons)):
        rng = np.random.default_rng([31, seed, tgt])
        e = stimulation_order(inputs[tgt])
        order = e + [k for k in range(len(inputs[tgt])) if k not in set(e)]
        out[tgt] = {}
        for src in range(len(neurons)):
            hit = rng.random() < prob(src, tgt)
            slots = [k for k in order if k not in out[tgt] and names[src].startswith(inputs[tgt][k][1])]
            if src != tgt and hit and slots:
                out[tgt][slots[-1]] = src
    return out

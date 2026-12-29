"""The field as an equivalent membrane current: the same voltages as NEURON's 'extracellular', several times faster.

Used when FAST_FIELD in settings.py is True. It holds for what paper 1 simulates, a field that the cell does not disturb,
with one waveform for the whole cell. python tests/check_neuron.py fastfield compares it with 'extracellular'."""
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
LIBRARIES = ("x86_64/libnrnmech.so", "x86_64/.libs/libnrnmech.so", "arm64/libnrnmech.dylib", "arm64/.libs/libnrnmech.dylib",
             "nrnmech.dll")


def load_mechanism(h):
    """Load fieldcur.mod, compiled in network_transfer/ so that the first study's mechanisms stay as they are."""
    if hasattr(h, "s_fieldcur"):
        return
    library = next((FOLDER / x for x in LIBRARIES if (FOLDER / x).exists()), None)
    if library is None:
        raise SystemExit(f"Compile the mechanism in {FOLDER} first (README.md gives the commands), or set FAST_FIELD = False "
                         "in settings.py to use the slower method of the first study.")
    if not h.nrn_load_dll(library.as_posix()) or not hasattr(h, "s_fieldcur"):
        raise RuntimeError(f"{library} could not be loaded. Delete it and compile again.")


def axial_network(sections):
    """(segments, number of nodes, edges). An edge is (node, node, axial resistance in Mohm). The first nodes are the
    segments; the others are the ends of sections, which have no membrane."""
    index, segments = {}, []
    for sec in sections:
        for seg in sec:
            index[(sec, seg.x)] = len(segments)
            segments.append(seg)

    def node(sec, x):
        if 0 < x < 1:
            return index[(sec, sec(x).x)]
        parent = sec.parentseg() if x == 0 else None
        if parent is not None:
            return node(parent.sec, parent.x)
        return index.setdefault((sec, x), len(index))

    edges = []
    for sec in sections:
        if sec.orientation() != 0:
            raise RuntimeError(f"{sec.name()} is connected by its far end, which fast_field.py does not handle")
        before = node(sec, 0)
        for seg in sec:
            edges.append((before, node(sec, seg.x), seg.ri()))
            before = node(sec, seg.x)
        edges.append((before, node(sec, 1), sec(1).ri()))
    return segments, len(index), [e for e in edges if e[2] < 1e20]


def axial_currents(n_segments, n_nodes, edges, ve):
    """Current (nA) that the outside potential ve (mV, one per segment) drives into each segment. The section ends have no
    membrane, so no current can leave there, which sets their potential."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    i, j, r = (np.array(x) for x in zip(*edges))
    g = 1.0 / r
    L = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n_nodes, n_nodes)).tocsr()
    a, b = slice(0, n_segments), slice(n_segments, n_nodes)
    ends = spsolve(L[b, b].tocsc(), -(L[b, a] @ ve))
    return -(L[a, a] @ ve + L[a, b] @ ends)


def insert_field(h):
    """Turn the potentials in xtra.es (mV at 1 V/m, set by paper 1's _set_xtra_param) into membrane currents."""
    sections = list(h.allsec())
    segments, n_nodes, edges = axial_network(sections)
    ve = np.array([seg.xtra.es for seg in segments])
    current = axial_currents(len(segments), n_nodes, edges, ve)
    for sec in sections:
        sec.insert("fieldcur")
    for seg, nA in zip(segments, current):
        seg.fieldcur.k = 100.0 * nA / seg.area()          # nA/um2 to mA/cm2

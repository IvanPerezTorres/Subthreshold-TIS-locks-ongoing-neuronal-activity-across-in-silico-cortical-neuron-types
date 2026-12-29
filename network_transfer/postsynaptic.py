"""One unstimulated postsynaptic neuron, driven only by presynaptic spikes at its Blue Brain synapses.

The map of a cell (cells/<name>/synapses/synapses.tsv) lists every contact: presynaptic neuron and type, place,
strength, delay and short-term dynamics. Excitatory neurons are added until there are n_inputs of them: an added
neuron copies the contacts of a mapped one and puts them at other mapped excitatory places. Inhibition stays as
mapped. No field and no baseline input reach this neuron."""
import re

import numpy as np

import settings as S
from cell_list import cell_folder, cell_type
from neuron_setup import SIM_DIR, build_cell
from presynaptic import cut_axon, find_spikes

COL = {"pre": 1, "mtype": 2, "list": 3, "sec": 4, "x": 5, "type": 6, "dep": 7, "fac": 8, "use": 9, "tau_d": 10, "delay": 11, "weight": 12,
       "nmda": 13, "gabab": 14, "e_gabaa": 15, "e_gabab": 16}                # 13 to 16 are added from synconf.txt
SECTION_LISTS = ("soma", "dend", "apic", "axon")


def receptor_settings(folder, n_contacts):
    """NMDA share, GABAB share and the two GABA reversal potentials of every contact, from synapses/synconf.txt: a line
    with the settings, then a line with the contacts they apply to. A later line overrides an earlier one."""
    out = np.tile([0.4, 0.0, -80.0, -97.0], (n_contacts, 1))
    column = {"NMDA_ratio": 0, "GABAB_ratio": 1, "e_GABAA": 2, "e_GABAB": 3}
    fixed = {"Use": 1.0, "mg": 1.0}               # lines that change nothing
    lines = (folder / "synconf.txt").read_text().splitlines()
    for what, contacts in zip(lines[::2], lines[1::2]):
        ids = np.array([int(x) for x in re.findall(r"(?<![\w.+-])\d+(?![\w.+])", contacts)], int)    # leaves out the end mark -1e+15
        for name, value in re.findall(r"%s\.(\w+)\s*\*?=\s*(-?[\d.]+)", what):
            if name in column:
                out[ids, column[name]] = float(value)
            elif fixed.get(name) != float(value):
                raise ValueError(f"{folder / 'synconf.txt'}: setting not handled: {what}")
    return out


def read_map(cell_id):
    """{'E': {presynaptic id: (type name, contact rows)}, 'I': {...}}"""
    folder = cell_folder(cell_id, SIM_DIR) / "synapses"
    names = dict(line.split()[:2] for line in (folder / "mtype_map.tsv").read_text().splitlines() if line.strip())
    out = {"E": {}, "I": {}}
    lines = [x for x in (folder / "synapses.tsv").read_text().splitlines()[1:] if x.strip()]
    receptors = receptor_settings(folder, len(lines))
    for line in lines:
        row = np.array(line.split(), float)
        row = np.concatenate((row, receptors[int(row[0])]))
        side = "E" if row[COL["type"]] >= 100 else "I"
        name = names[str(int(row[COL["mtype"]]))]
        out[side].setdefault(int(row[COL["pre"]]), (name, []))[1].append(row)
    return out


def choose_inputs(cell_id, copy, n_inputs):
    """[(side, type name, rows)], excitatory first, random but fixed for each neuron. A larger total keeps all
    inputs of a smaller one."""
    mapped = read_map(cell_id)
    rng = np.random.default_rng([11, cell_id, copy])
    E = [mapped["E"][k] for k in sorted(mapped["E"])]
    places = np.array([r[[COL["list"], COL["sec"], COL["x"]]] for _, rows in E for r in rows])
    order = rng.permutation(len(E))
    chosen = [("E", *E[i]) for i in order[:n_inputs]]
    while len(chosen) < n_inputs:
        name, rows = E[rng.integers(len(E))]
        new = []
        for r in rows:
            q = r.copy()
            q[[COL["list"], COL["sec"], COL["x"]]] = places[rng.integers(len(places))]
            new.append(q)
        chosen.append(("E", name, new))
    return chosen + [("I", *mapped["I"][k]) for k in sorted(mapped["I"])]


def stimulation_order(inputs):
    """Excitatory inputs in the order in which they are stimulated: first the types that are simulated in the field
    (S.STIMULATED_TYPES), then the rest, for which those types stand in."""
    e = [k for k, (side, _, _) in enumerate(inputs) if side == "E"]
    return sorted(e, key=lambda k: not inputs[k][1].startswith(tuple(S.STIMULATED_TYPES)))


class PostsynapticCell:
    def __init__(self, cell_id, copy, n_inputs, seed=0, verbose=False, field=False):          # never stimulated
        self.cell_id, self.copy, self.type = cell_id, copy, cell_type(cell_id)
        self.h, self.sim = build_cell(cell_id, S.POST_DT_MS, S.TEMP_C, verbose, field=field)
        h = self.h
        self.soma = self.sim.cell._get_soma_section()
        cut_axon(h, self.soma, S.AXON_CUT_UM)
        self.sections = {s.name().split(".")[-1]: s for s in h.allsec()}
        self.inputs = choose_inputs(cell_id, copy, n_inputs)
        self.synapses, self.sources = [], []          # sources: list of lists of (synapse, delay, weight), one per input
        for k, (side, _, rows) in enumerate(self.inputs):
            self.sources.append([self._synapse(r, side, k, j, seed) for j, r in enumerate(rows)])
        self.netcons, self.keep = [], []

    def _synapse(self, r, side, k, j, seed):
        h = self.h
        kind, index, x = SECTION_LISTS[int(r[COL["list"]])], int(r[COL["sec"]]), float(r[COL["x"]])
        if kind == "axon":                # the maps were made for an axon of two 30 um pieces; keep the distance
            x, index = min(30 * (index + x) / self.sections["axon[0]"].L, 1.0), 0
        sec = self.sections[f"{kind}[{index}]"]
        if side == "E":
            s = h.ProbAMPANMDA_EMS(sec(x))
            s.tau_d_AMPA, s.NMDA_ratio = r[COL["tau_d"]], r[COL["nmda"]]
        else:
            s = h.ProbGABAAB_EMS(sec(x))
            s.tau_d_GABAA, s.GABAB_ratio = r[COL["tau_d"]], r[COL["gabab"]]
            s.e_GABAA, s.e_GABAB = r[COL["e_gabaa"]], r[COL["e_gabab"]]
        s.Use, s.Dep, s.Fac = abs(r[COL["use"]]), abs(r[COL["dep"]]), abs(r[COL["fac"]])
        rng = h.Random()
        rng.Random123(1000 * self.cell_id + self.copy, 1000 * k + j, seed)
        rng.uniform(0, 1)
        s.setRNG(rng)
        self.synapses.append((s, rng, side))
        return s, max(float(r[COL["delay"]]), 0.1), float(r[COL["weight"]])

    def drive(self, trains, scale=1.0, skip=()):
        """trains[k] = spike times (ms) of input k. scale multiplies excitatory strength (tuned to hold 1 Hz).
        Inputs in skip get no train: a neuron of the network takes their place."""
        h = self.h
        self.netcons, self.keep = [], []
        for k, times in enumerate(trains):
            if k in skip or len(times) == 0:
                continue
            vec, stim = h.Vector(np.asarray(times, float)), h.VecStim()
            stim.play(vec)
            for syn, delay, w in self.sources[k]:
                nc = h.NetCon(stim, syn)
                nc.delay, nc.weight[0] = delay, w * (scale if self.inputs[k][0] == "E" else 1.0)
                self.netcons.append(nc)
            self.keep.append((vec, stim))

    def record(self):
        h = self.h
        self.rec_t, self.rec_v = h.Vector().record(h._ref_t), h.Vector().record(self.soma(0.5)._ref_v)

    def run(self, ms):
        """Run this neuron alone (no connections to other postsynaptic neurons)."""
        h = self.h
        self.record()
        h.dt = S.POST_DT_MS
        h.steps_per_ms = round(1 / S.POST_DT_MS)
        h.finitialize(-75)
        h.continuerun(ms)
        return self.result()

    def result(self):
        t, v = np.array(self.rec_t), np.array(self.rec_v)
        return {"spikes_ms": find_spikes(t, v), "vm_median_mV": float(np.median(v))}

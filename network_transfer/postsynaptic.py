"""One unstimulated postsynaptic neuron, driven only by presynaptic spikes at its Blue Brain synapses.

The map of a cell (cells/<name>/synapses/synapses.tsv) lists every contact: presynaptic neuron and type, place,
strength, delay and short-term dynamics. Excitatory neurons are added until there are n_inputs of them: an added
neuron copies the contacts of a mapped one and puts them at other mapped excitatory places. Inhibition stays as
mapped. No field and no baseline input reach this neuron."""
import contextlib
import io
import os
import sys

import numpy as np

import settings as S
from presynaptic import SIM_DIR, cut_axon, find_spikes
from config import cell_name, cell_type

COL = {"pre": 1, "mtype": 2, "list": 3, "sec": 4, "x": 5, "type": 6, "dep": 7, "fac": 8, "use": 9, "tau_d": 10, "delay": 11, "weight": 12}
SECTION_LISTS = ("soma", "dend", "apic", "axon")


def read_map(cell_id):
    """{'E': {presynaptic id: (type name, contact rows)}, 'I': {...}}"""
    folder = SIM_DIR / "cells" / cell_name(cell_id) / "synapses"
    names = dict(line.split()[:2] for line in (folder / "mtype_map.tsv").read_text().splitlines() if line.strip())
    out = {"E": {}, "I": {}}
    for line in (folder / "synapses.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        row = np.array(line.split(), float)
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
    def __init__(self, cell_id, copy, n_inputs, seed=0, verbose=False):
        if not any((SIM_DIR / d).exists() for d in ("x86_64", "arm64", "nrnmech.dll")):
            raise SystemExit(f"Compile the mechanisms first: cd {SIM_DIR} && nrnivmodl mechanisms")
        os.chdir(SIM_DIR)
        sys.path.insert(0, str(SIM_DIR))
        import matplotlib
        matplotlib.use("Agg")
        with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
            from neuron import h
            from Neuron_model_metrics_complete_axon import NeuronSim_myelin
            self.h, self.cell_id, self.copy, self.type = h, cell_id, copy, cell_type(cell_id)
            self.sim = NeuronSim_myelin(human_or_mice=1, cell_id=cell_id, temp=S.TEMP_C, dt=S.POST_DT_MS, myelin=True)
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
            s.tau_d_AMPA, s.NMDA_ratio = r[COL["tau_d"]], 0.4
        else:
            s = h.ProbGABAAB_EMS(sec(x))
            s.tau_d_GABAA, s.e_GABAA, s.GABAB_ratio = r[COL["tau_d"]], -80, 0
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

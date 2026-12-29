"""One stimulated presynaptic neuron: the cell and field of paper 1, driven by a single synapse.

The cell, field and spike detection come from simulation/ unchanged. What differs from
Simulation_TIS_parallel.py: one synapse in place of the tuned background, and only spikes are kept
(paper 1's stimulate() writes the full voltage trace of every run as text).
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM_DIR = Path(os.environ.get("TIS_SIM_DIR", ROOT / "simulation")).resolve()
sys.path[:0] = [str(HERE), str(ROOT)]

import settings as S                                             # noqa: E402
from config import F1_HZ, F2_HZ, HFS_AMPLITUDE_FACTOR, cell_type  # noqa: E402

CONDITIONS = ("baseline", "TIS", "HFS")


def axon_dir_in_model_frame(v):
    """Main-axon direction after the rotation of _set_xtra_param() (copy of Simulation_TIS_parallel.py)."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    theta, phi = np.arccos(v[2]), np.arctan2(v[1], v[0])
    x = v[0] * np.cos(-phi) - v[1] * np.sin(-phi)
    y = v[0] * np.sin(-phi) + v[1] * np.cos(-phi)
    a = -(np.pi - theta)
    out = np.array([v[2] * np.sin(a) + x * np.cos(a), y, v[2] * np.cos(a) - x * np.sin(a)])
    return out / np.linalg.norm(out)


def waveform(condition, amp, total_ms):
    """Stimulus (V/m) and its time axis (ms). amp = amplitude of ONE TIS carrier; the TIS peak is 2 x amp."""
    n = int(total_ms * S.SAMPLING_RATE_HZ * 1e-3)
    t = np.linspace(0, total_ms, n)
    if condition == "TIS":
        return t, amp * (np.sin(2 * np.pi * F1_HZ * t * 1e-3) + np.sin(2 * np.pi * F2_HZ * t * 1e-3))
    if condition == "HFS":
        return t, amp * HFS_AMPLITUDE_FACTOR * np.sin(2 * np.pi * F1_HZ * t * 1e-3)
    if condition == "baseline":
        return t, np.zeros(n)
    raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")


def find_spikes(t, v):
    """Spike times by the rule of paper 1 (get_voltage_metrics): peak above 0 mV, prominence 40 mV."""
    from scipy.signal import find_peaks
    return np.asarray(t)[find_peaks(v, height=0, prominence=40)[0]]


def cut_axon(h, soma, beyond_um):
    """Delete the axon beyond a path distance from the soma."""
    h.distance(0, soma(0.5))
    for s in list(h.allsec()):
        if s.name().split(".")[-1].split("[")[0] not in ("soma", "dend", "apic") and h.distance(s(0.5)) > beyond_um:
            h.delete_section(sec=s)


class PresynapticCell:
    """Build once, then call run() as often as needed; run() always starts from the same initial state."""

    def __init__(self, cell_id, dt=S.DT_MS, cut_axon_um=None, verbose=False):
        """cut_axon_um removes the axon beyond that path distance. About ten times faster, for tuning WITHOUT a
        field only: the field acts on the whole axon, so stimulated runs must keep it."""
        if not any((SIM_DIR / d).exists() for d in ("x86_64", "arm64", "nrnmech.dll")):
            raise SystemExit(f"Compile the mechanisms first: cd {SIM_DIR} && nrnivmodl mechanisms")
        os.chdir(SIM_DIR)                     # the hoc files load each other by relative path
        sys.path.insert(0, str(SIM_DIR))
        import matplotlib
        matplotlib.use("Agg")
        with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
            from neuron import h
            from Neuron_model_metrics_complete_axon import NeuronSim_myelin
            from elec_field import UniformField
            self.h = h
            self.cell_id, self.type, self.dt = cell_id, cell_type(cell_id), dt
            self.sim = NeuronSim_myelin(human_or_mice=1, cell_id=cell_id, temp=S.TEMP_C, dt=dt, myelin=True)
            self.cut_axon_um = cut_axon_um
            self.soma = self.sim.cell._get_soma_section()
            if cut_axon_um is not None:
                cut_axon(h, self.soma, cut_axon_um)
            else:
                self._apply_field_direction(UniformField)
            self.axon_sec, self.axon_x, self.axon_um = self.sim.cell._find_midpoint_axon()
        self._add_synapse()

    def _apply_field_direction(self, UniformField):
        """Field parallel to the main axon, as in paper 1."""
        self.axon_dir = np.asarray(self.sim.cell._get_reference_loc()[0], float)
        self.field_vec = axon_dir_in_model_frame(self.axon_dir)
        self.sim._reset_elec_field(UniformField(unit_vec=self.field_vec))
        self.sim._set_xtra_param(angle=np.array([0, 0]), pos_neuron=np.array([0, 0, 0]))

    def _add_synapse(self):
        h, (target_um, kind) = self.h, S.SYNAPSE_SITE[self.type]
        h.distance(0, self.soma(0.5))
        sites = [(abs(h.distance(seg) - target_um), sec.name(), seg.x, h.distance(seg), sec)
                 for sec in h.allsec() if kind in sec.name().lower() for seg in sec]
        if not sites:
            raise RuntimeError(f"cell {self.cell_id} has no '{kind}' section")
        _, name, x, dist, sec = min(sites, key=lambda s: s[:3])
        self.syn = h.Exp2Syn(sec(x))
        self.syn.tau1, self.syn.tau2, self.syn.e = S.SYN_TAU1_MS, S.SYN_TAU2_MS, S.SYN_E_MV
        self.site = {"section": name, "x": float(x), "path_um": float(dist), "target_um": target_um}
        self.nc = h.NetCon(None, self.syn)
        self.nc.delay = 0

    def field_angle_deg(self):
        """Angle between the applied field and the main axon, and |E| per unit amplitude (both measured)."""
        rows = [(seg.xtra.x, seg.xtra.y, seg.xtra.z, seg.xtra.es) for sec in self.h.allsec()
                if self.h.ismembrane("xtra", sec=sec) for seg in sec]
        a = np.array(rows)
        E = np.linalg.lstsq(np.c_[a[:, :3] * 1e-3, np.ones(len(a))], a[:, 3], rcond=None)[0][:3]
        c = abs(E @ self.axon_dir) / (np.linalg.norm(E) * np.linalg.norm(self.axon_dir))
        return float(np.degrees(np.arccos(min(c, 1.0)))), float(np.linalg.norm(E))

    def run(self, weight, inputs_ms, condition="baseline", amp=0.0, total_ms=1000.0, trace=False):
        """Simulate total_ms of stimulation. inputs_ms are in simulated time. Returns a dict; spike times are
        in simulated time, and the field starts at onset_ms."""
        h = self.h
        if amp and self.cut_axon_um is not None:
            raise ValueError("a stimulated neuron needs its full axon")
        t_wave, wave = waveform(condition, amp, total_ms)
        pad = np.linspace(0, S.ONSET_MS, int(S.SAMPLING_RATE_HZ * S.ONSET_MS * 1e-3))
        tv = h.Vector(np.hstack((pad, t_wave + S.ONSET_MS)))
        wv = h.Vector(np.hstack((np.zeros(len(pad)), wave)))
        zeros = h.Vector(2)
        wv.play(h._ref_stim_xtra, tv, 1)
        zeros.play(h._ref_stim2_xtra, h.Vector([0, 1e9]), 1)
        rec_t = h.Vector().record(h._ref_t)
        rec_v = h.Vector().record(self.soma(0.5)._ref_v)
        rec_a = h.Vector().record(self.axon_sec(self.axon_x)._ref_v)
        self.nc.weight[0] = weight

        def queue():
            for ti in inputs_ms:
                self.nc.event(float(ti))
        handler = h.FInitializeHandler(queue)
        h.dt = self.dt
        h.finitialize(S.V_INIT_MV)
        h.continuerun(S.ONSET_MS + total_ms)
        t, v, va = np.array(rec_t), np.array(rec_v), np.array(rec_a)
        wv.play_remove()
        zeros.play_remove()
        del handler
        spikes = find_spikes(t, v)
        out = {"spikes_ms": spikes, "axon_spikes_ms": find_spikes(t, va), "onset_ms": S.ONSET_MS,
               "stop_ms": float(t[-1]), "vm_median_mV": float(np.median(v[t > min(200, t[-1] / 2)]))}
        if trace:
            out.update(t=t, v=v)
        return out


def rate_hz(spikes_ms, stop_ms, discard_ms=S.DISCARD_MS):
    s = np.asarray(spikes_ms)
    return float(np.sum(s >= discard_ms) / ((stop_ms - discard_ms) / 1000.0))

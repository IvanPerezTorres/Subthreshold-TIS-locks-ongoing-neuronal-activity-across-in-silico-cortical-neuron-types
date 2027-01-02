"""One stimulated presynaptic neuron: the cell and field of paper 1, driven by a single synapse.

The cell, field and spike detection come from simulation/ unchanged. What differs from
Simulation_TIS_parallel.py: one synapse in place of the tuned background, and only spikes are kept
(paper 1's stimulate() writes the full voltage trace of every run as text).
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import settings as S                                             # noqa: E402
from neuron_setup import build_cell                              # noqa: E402
from cell_list import cell_type, holding_current_nA              # noqa: E402
from config import F1_HZ, F2_HZ, HFS_AMPLITUDE_FACTOR  # noqa: E402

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


def field_direction(axon, angle_deg, turn_deg=0.0):
    """Unit vector at angle_deg from the unit vector axon, turned by turn_deg around it. Angles a and 180 - a with the
    opposite turn give the same TIS up to its sign, so angles 0 to 90 with all turns cover every direction."""
    axon = np.asarray(axon, float)
    side = np.eye(3)[np.argmin(np.abs(axon))]              # turn 0: the coordinate axis farthest from the axon
    side = side - (side @ axon) * axon
    side /= np.linalg.norm(side)
    a, b = np.radians([angle_deg, turn_deg])
    return np.cos(a) * axon + np.sin(a) * (np.cos(b) * side + np.sin(b) * np.cross(axon, side))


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

    def __init__(self, cell_id, dt=S.DT_MS, field=True, verbose=False, angle_deg=0.0, turn_deg=0.0, fast_field=S.FAST_FIELD,
                 longer_axon_um=0.0):
        """field=False: the same cell without the parts that only the field needs. It gives the same voltages 5 to 7
        times faster, for tuning. angle_deg and turn_deg point the field away from the main axon (field_direction).
        fast_field=True: the field enters as a membrane current instead of through 'extracellular' (fast_field.py).
        longer_axon_um: length added to the main axon, along the field (long_axon.py); needs the fast field."""
        if longer_axon_um and not (field and fast_field):
            raise ValueError("a longer axon needs field=True and fast_field=True")
        self.cell_id, self.type, self.dt, self.field = cell_id, cell_type(cell_id), dt, field
        self.fast_field = field and fast_field
        self.h, self.sim = build_cell(cell_id, dt, S.TEMP_C, verbose, field=field and not fast_field)
        self.soma = self.sim.cell._get_soma_section()
        with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
            if field:
                from elec_field import UniformField
                self._apply_field_direction(UniformField, angle_deg, turn_deg)
            if longer_axon_um:
                from long_axon import lengthen
                self.added_axon = lengthen(self.h, self.soma, longer_axon_um)
            if self.fast_field:
                from fast_field import insert_field, load_mechanism
                load_mechanism(self.h)
                insert_field(self.h)
            self.axon_sec, self.axon_x, self.axon_um = self.sim.cell._find_midpoint_axon()
        self._add_synapse()
        self.holding_nA = holding_current_nA(cell_id)
        if self.holding_nA:
            self.holding = self.h.IClamp(self.soma(0.5))
            self.holding.delay, self.holding.dur, self.holding.amp = 0, 1e9, self.holding_nA

    def _apply_field_direction(self, UniformField, angle_deg, turn_deg):
        """Field parallel to the main axon, as in paper 1, unless an angle is given."""
        self.axon_dir = np.asarray(self.sim.cell._get_reference_loc()[0], float)
        self.field_vec = axon_dir_in_model_frame(self.axon_dir)
        if angle_deg:
            self.field_vec = field_direction(self.field_vec, angle_deg, turn_deg)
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
        if amp and not self.field:
            raise ValueError("this cell was built without the mechanism that carries the field")
        t_wave, wave = waveform(condition, amp, total_ms)
        pad = np.linspace(0, S.ONSET_MS, int(S.SAMPLING_RATE_HZ * S.ONSET_MS * 1e-3))
        tv = h.Vector(np.hstack((pad, t_wave + S.ONSET_MS)))
        wv = h.Vector(np.hstack((np.zeros(len(pad)), wave)))
        zeros = h.Vector(2)
        wv.play(h._ref_s_fieldcur if self.fast_field else h._ref_stim_xtra, tv, 1)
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

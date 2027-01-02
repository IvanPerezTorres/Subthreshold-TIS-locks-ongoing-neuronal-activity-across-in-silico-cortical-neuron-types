"""Step 2. One stimulated (or unstimulated) presynaptic neuron for one stretch of time; saves its spike times.

python run_presynaptic.py --cell 6 --copy 0 --segment 0 --condition TIS --peak 10
A copy is one neuron of the population (its own input), a segment is one stretch of its recording.
--peak is the peak of the TIS envelope in V/m; HFS at the same --peak has the same RMS field as TIS.
With --angle the field is turned away from the main axon; those runs go to orientations/ and the surrogate ignores them."""
import argparse
import json
import time

import settings as S
from common import pre_file, save_npz, tuning_file
from presynaptic import PresynapticCell, rate_hz
from spikes import beat_phase, input_times, plv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", type=int, required=True)
    p.add_argument("--copy", type=int, required=True)
    p.add_argument("--segment", type=int, default=0)
    p.add_argument("--condition", choices=("baseline", "TIS", "HFS"), required=True)
    p.add_argument("--peak", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=S.SEGMENT_S)
    p.add_argument("--dt", type=float, default=S.DT_MS)
    p.add_argument("--weight", type=float, help="skip the tuning file and use this weight (uS)")
    p.add_argument("--angle", type=float, default=0.0, help="degrees between the field and the main axon")
    p.add_argument("--turn", type=float, default=0.0, help="degrees around the main axon, with --angle")
    p.add_argument("--fast-field", action=argparse.BooleanOptionalAction, default=S.FAST_FIELD,
                   help="apply the field as a membrane current, or as in paper 1 (default: FAST_FIELD in settings.py)")
    a = p.parse_args()
    if (a.condition == "baseline") != (a.peak == 0):
        p.error("baseline goes with --peak 0, TIS and HFS with a positive --peak")
    out = pre_file(a.cell, a.copy, a.segment, a.condition, a.peak, a.angle, a.turn)
    if out.exists():
        return print(f"exists: {out}")
    weight = a.weight if a.weight is not None else json.loads(tuning_file(a.cell).read_text())["weight_uS"]
    ms = a.seconds * 1000
    cell = PresynapticCell(a.cell, dt=a.dt, angle_deg=a.angle, turn_deg=a.turn, fast_field=a.fast_field)
    inputs = input_times(S.INPUT_RATE_HZ, ms, a.cell, a.copy, a.segment)
    angle, unit = cell.field_angle_deg()
    t0 = time.process_time()
    r = cell.run(weight, inputs, a.condition, amp=a.peak / 2, total_ms=ms)
    took = time.process_time() - t0
    since = r["spikes_ms"] - r["onset_ms"]
    kept = since[since >= S.DISCARD_MS]
    save_npz(out, {
        "cell_id": a.cell, "cell_type": cell.type, "copy": a.copy, "segment": a.segment, "condition": a.condition,
        "tis_peak_V_per_m": a.peak, "amp_per_carrier_V_per_m": a.peak / 2, "weight_uS": weight,
        "input_rate_hz": S.INPUT_RATE_HZ, "synapse": cell.site, "field_axon_angle_deg": angle,
        "asked_angle_deg": a.angle, "asked_turn_deg": a.turn, "fast_field": a.fast_field,
        "field_per_unit_amp": unit, "seconds": a.seconds, "discard_ms": S.DISCARD_MS, "dt_ms": a.dt,
        "axon_spikes": len(r["axon_spikes_ms"]), "vm_median_mV": r["vm_median_mV"], "computing_s": took},
        spikes_ms=since)            # ms since the field started, so beat phase = 2 pi 20 t
    print(f"{out.name}: {len(since)} spikes, {rate_hz(since, ms):.2f} Hz, PLV {plv(beat_phase(kept)):.3f}, "
          f"{took / a.seconds:.0f} s of computing per simulated second")


if __name__ == "__main__":
    main()

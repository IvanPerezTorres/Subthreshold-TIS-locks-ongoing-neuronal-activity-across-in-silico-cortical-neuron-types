"""Step 6. Phase locking of the unstimulated neurons to the beat, against the number of stimulated inputs.

python analyse.py [--connected]      writes locking.csv and locking.png in analysis/

Locking is the change that the field makes: each neuron's sum of phase vectors minus that of the same neuron with
the same random numbers and no field. The unit is one neuron in one seed; with connections, neurons of a run are not
independent and the unit is the whole run. p comes from random sign flips of the paired differences; Holm's
correction is applied over the numbers of stimulated inputs within each field and condition. The firing rate is only
a check that activity stayed near 1 Hz."""
import argparse
import csv

import numpy as np

import settings as S
from common import RESULTS, load_npz
from spikes import beat_phase, ppc


def collect(connected):
    """{(condition, peak, inputs, stimulated): {(seed, neuron): record}}"""
    out = {}
    for f in sorted((RESULTS / "network" / ("connected" if connected else "unconnected")).glob("*/seed_*.npz")):
        m, d = load_npz(f)
        ph = beat_phase(d["spikes_ms"][d["spikes_ms"] >= m["discard_ms"]])
        re, im, n = m["input_phase_sum"]
        out.setdefault((m["condition"], m["tis_peak_V_per_m"], m["inputs"], m["stimulated"]), {})[(m["seed"], m["neuron"])] = {
            "z": np.exp(1j * ph).sum(), "ph": ph, "zin": re + 1j * im, "nin": n, "s": m["seconds"] - m["discard_ms"] / 1000,
            "placeholder": m["placeholder"]}
    return out


def paired(cond, base, connected, rng, reps=5000):
    """Locking caused by the field, its 95% interval and p. Units are neurons, or whole runs with connections."""
    keys = sorted(set(cond) & set(base))
    if not keys:
        return None
    unit = np.array([k[0] if connected else i for i, k in enumerate(keys)])
    d = np.array([cond[k]["z"] - base[k]["z"] for k in keys])
    n = np.array([len(cond[k]["ph"]) for k in keys], float)
    names = np.unique(unit)
    D = np.array([d[unit == u].sum() for u in names])
    N = np.array([n[unit == u].sum() for u in names])
    if N.sum() == 0:
        return None
    est = D.sum() / N.sum()
    pick = rng.integers(0, len(D), (reps, len(D)))
    boot = D[pick].sum(1) / np.maximum(N[pick].sum(1), 1)
    along = (boot * np.exp(-1j * np.angle(est))).real        # signed, so the interval can include zero
    flips = rng.choice([-1.0, 1.0], (reps, len(D)))
    p = (1 + np.sum(np.abs(flips @ D) >= abs(D.sum()) * (1 - 1e-12))) / (reps + 1)
    return {"locking": abs(est), "low": np.percentile(along, 2.5), "high": np.percentile(along, 97.5), "p": p,
            "phase_deg": np.degrees(np.angle(est)), "units": len(D), "keys": keys}


def holm(p):
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - i) * p[k]))
        out[k] = worst
    return out


def table(data, connected, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for (cond, peak, inputs, stim), recs in sorted(data.items()):
        if cond == "baseline":
            continue
        base = data.get(("baseline", 0.0, inputs, 0), {})
        r = paired(recs, base, connected, rng)
        if r is None:
            print(f"skipped {cond} {peak:g} V/m, {stim}/{inputs}: no matching run without a field, or no spikes")
            continue
        use = [recs[k] for k in r.pop("keys")]
        ph = np.concatenate([u["ph"] for u in use])
        nin = sum(u["nin"] for u in use)
        locked_in = abs(sum(u["zin"] for u in use)) / nin if nin else np.nan
        rows.append({"condition": cond, "peak_V_per_m": peak, "inputs": inputs, "stimulated": stim, **r,
                     "ppc_raw": ppc(ph), "spikes": ph.size, "rate_hz": ph.size / sum(u["s"] for u in use),
                     "input_plv_raw": locked_in, "input_spikes": nin,
                     "placeholder": any(u["placeholder"] for u in use)})
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["condition"], r["peak_V_per_m"], r["inputs"]), []).append(i)
    for idx in groups.values():
        for i, q in zip(idx, holm(np.array([rows[i]["p"] for i in idx]))):
            rows[i]["p_holm"] = q
    return rows


def inputs_needed(rows):
    """Smallest number of stimulated inputs from which every larger number also shows locking (p_holm < 0.05)."""
    out = {}
    for key in sorted({(r["condition"], r["peak_V_per_m"], r["inputs"]) for r in rows}):
        need = None
        for r in sorted((r for r in rows if (r["condition"], r["peak_V_per_m"], r["inputs"]) == key), key=lambda r: -r["stimulated"]):
            if r["p_holm"] >= 0.05:
                break
            need = r["stimulated"]
        out[key] = need
    return out


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    colors = dict(zip(S.STUDY_PEAKS, ("#9ecae1", "#4292c6", "#2171b5", "#08306b")))
    for cond, style, name in (("TIS", dict(marker="o", ms=4, lw=1.4), "{:g} V/m"),
                              ("HFS", dict(marker="s", ms=5, ls="", mfc="white"), "HFS, {:g} V/m"),
                              ("SHIFTED", dict(marker="^", ms=5, ls="", mfc="white"), "TIS without common phase, {:g} V/m")):
        for peak in S.STUDY_PEAKS:
            q = sorted((r for r in rows if (r["condition"], r["peak_V_per_m"], r["inputs"]) == (cond, peak, S.N_INPUTS)), key=lambda r: r["stimulated"])
            if q:
                x, y = np.array([r["stimulated"] for r in q]), np.array([r["locking"] for r in q])
                err = np.abs(np.array([[r["low"], r["high"]] for r in q]).T - y)
                ax.errorbar(x * {"TIS": 1, "HFS": 1.04, "SHIFTED": 0.96}[cond], y, err, color=colors[peak], label=name.format(peak), **style)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xscale="log", xlabel=f"Stimulated inputs (of {S.N_INPUTS})", ylabel="Locking caused by the field")
    ax.set_xticks(S.N_STIMULATED, S.N_STIMULATED)
    ax.minorticks_off()
    if ax.has_data():
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(path, dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--connected", action="store_true")
    a = p.parse_args()
    rows = table(collect(a.connected), a.connected)
    if not rows:
        raise SystemExit("no network runs to analyse")
    out = RESULTS / "analysis" / ("connected" if a.connected else "unconnected")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "locking.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure(rows, out / "locking.png")
    if any(r["placeholder"] for r in rows):
        print("WARNING: these runs used placeholder spike trains. They test the code and say nothing about TIS.")
    for (cond, peak, inputs), n in inputs_needed(rows).items():
        print(f"{cond} {peak:g} V/m, {inputs} inputs: " + (f"locking from {n} stimulated inputs" if n else "no detectable locking"))
    off = [r for r in rows if not 0.5 <= r["rate_hz"] <= 2]
    if off:
        print(f"check: {len(off)} conditions fire outside 0.5 to 2 Hz")


if __name__ == "__main__":
    main()

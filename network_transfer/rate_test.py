"""Small test, not a step of the study: does 1 V/m change the spikes at the end of the axon when the cell fires faster?

    python rate_test.py --cores 8              everything; run it again after an interruption, finished runs are kept
    python rate_test.py --cores 8 --quick      the same steps with fewer and much shorter runs, to see that they work

An L5 pyramidal (16) and an L5 large basket cell (43) fire at about 1, 5, 10 and 30 Hz, driven by the single synapse.
  1. rough: rate against synaptic strength, 3 s per strength, coarser time step, no field;
  2. baseline: 10 s without a field for each rate; the strength is corrected until the rate fits (at most 5 runs);
  3. field: the same 10 s of input with TIS at 1 V/m (peak) at five orientations to the main axon.
Every run is a process of its own, because NEURON holds one cell. The first 0.5 s of each run is left out. Results go to
rate_test/ in the results folder: one file per run, summary.csv, and rate_test.zip with all of it."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import settings as S
from common import RESULTS, load_npz, save_npz
from spikes import beat_phase, input_times, plv

CELLS = (16, 43)
TARGETS_HZ = (1, 5, 10, 30)
PEAK_V_PER_M = 1.0
ORIENTATIONS = {"0": (0, 0), "45": (45, 0), "90": (90, 0), "135": (135, 0), "90_depth": (90, 90)}      # angle, turn
START_US = {16: 2.562e-3, 43: 1.492e-4}                   # strengths that gave about 1 Hz (microsiemens)
FACTORS = (1, 1.3, 1.7, 2.3, 3.2, 4.5, 7, 12)             # strengths tried in the rough step, relative to START_US
SKIP_MS, SECONDS, ROUGH_SECONDS, ROUGH_DT_MS = 500.0, 10.0, 3.0, 0.025
CROSS_MV = -20.0
ATTEMPTS = 6                                              # a run that crashes or hangs is repeated
BUILD_LIMIT_S, RUN_LIMIT_S = 300, 600                     # the second is per simulated second
OUT = RESULTS / "rate_test"


def crossings(t, v):
    """Upward crossings of CROSS_MV, interpolated between time steps."""
    k = np.flatnonzero((v[1:] >= CROSS_MV) & (v[:-1] < CROSS_MV))
    return t[k] + (CROSS_MV - v[k]) / (v[k + 1] - v[k]) * (t[k + 1] - t[k])


def simulate(cell_id, weight, orientation, seconds, dt, out):
    """One run, in this process. Times are saved in ms since the field started."""
    from presynaptic import PresynapticCell
    t0 = time.time()
    rough = orientation == "rough"
    angle, turn = ORIENTATIONS.get(orientation, (0, 0))
    c = PresynapticCell(cell_id, dt=dt, field=not rough, angle_deg=angle, turn_deg=turn, fast_field=True)
    print("BUILT", flush=True)
    h = c.h
    h.distance(0, c.soma(0.5))
    main = list(h.main_ax_list)[-1]                       # last section of the main axon
    ends = [s for s in h.allsec() if not s.children() and s.name().split(".")[-1].split("[")[0] in ("Node", "Unmyelin", "Myelin", "axon")]
    if main.children() or main not in ends:
        raise RuntimeError("the end of the main axon was not found")
    last = [list(s)[-1] for s in ends]
    v_main = h.Vector().record(list(main)[-1]._ref_v)
    counters = []
    for seg in last:
        nc, times = h.NetCon(seg._ref_v, None, sec=seg.sec), h.Vector()
        nc.threshold = CROSS_MV
        nc.record(times)
        counters.append((nc, times))
    ms = SKIP_MS + seconds * 1000
    inputs = input_times(S.INPUT_RATE_HZ, SKIP_MS + SECONDS * 1000, cell_id, 0, 0)       # always the same input
    field = orientation in ORIENTATIONS
    r = c.run(weight, inputs[inputs < ms], "TIS" if field else "baseline", PEAK_V_PER_M / 2 if field else 0.0, ms, trace=True)
    t = r["t"] - S.ONSET_MS
    v = np.array(v_main)
    show = (t >= SKIP_MS) & (t < SKIP_MS + 200)
    end_times = [np.array(x) - S.ONSET_MS for _, x in counters]
    main_ms = crossings(t, v)
    rate = float(np.sum(main_ms >= SKIP_MS) / seconds)
    save_npz(out, {"cell_id": cell_id, "weight_uS": weight, "orientation": orientation, "seconds": seconds, "dt_ms": dt,
                   "rate_hz": rate, "main_end": main.name(), "main_end_um": h.distance(list(main)[-1]), "skip_ms": SKIP_MS,
                   "field_axon_angle_deg": None if rough else c.field_angle_deg()[0], "took_s": time.time() - t0},
             main_ms=main_ms, soma_ms=crossings(t, r["v"]), end_ms=np.concatenate(end_times).astype(np.float32),
             end_counts=np.array([len(x) for x in end_times]), end_um=np.array([h.distance(x) for x in last]),
             end_names=np.array([s.name() for s in ends]), trace_ms=t[show].astype(np.float32),
             trace_main_mV=v[show].astype(np.float32), trace_soma_mV=r["v"][show].astype(np.float32))


class Runner:
    def __init__(self, cores, quick):
        self.pool, self.quick, self.lock = ThreadPoolExecutor(cores), quick, threading.Lock()
        self.folder, self.t0, self.done = (OUT.with_name("rate_test_quick") if quick else OUT), time.time(), 0
        self.busy = {}
        self.factors, self.targets = (FACTORS[::3], (5, 30)) if quick else (FACTORS, TARGETS_HZ)

    def path(self, cell, weight, orientation):
        return self.folder / f"cell_{cell}_{orientation}_{weight:.4e}.npz"

    def one(self, cell, weight, orientation):
        """Rate of one run; it is simulated only if its file is missing."""
        weight, out = float(f"{weight:.4e}"), self.path(cell, weight, orientation)
        with self.lock:                                   # two rates can ask for the same run
            busy = self.busy.setdefault(out, threading.Lock())
        with busy:
            self._simulate(cell, weight, orientation, out)
        rate = load_npz(out)[0]["rate_hz"]
        with self.lock:
            self.done += 1
            print(f"[{(time.time() - self.t0) / 60:6.1f} min] run {self.done}: cell {cell}, {orientation}, {weight:.4e} uS: {rate:.1f} Hz", flush=True)
        return rate

    def _simulate(self, cell, weight, orientation, out):
        if not out.exists():
            seconds = 0.1 if self.quick else ROUGH_SECONDS if orientation == "rough" else SECONDS
            dt = ROUGH_DT_MS if orientation == "rough" else S.DT_MS
            job = json.dumps([cell, weight, orientation, seconds, dt, str(out)])
            low = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}
            for attempt in range(1, ATTEMPTS + 1):        # a cell that is built wrongly is refused before the run starts
                problem = run_with_limits([sys.executable, os.path.abspath(__file__), "--one", job], seconds, **low)
                if problem is None and out.exists():
                    return
                text = f"cell {cell}, {orientation}, {weight:g} uS: attempt {attempt} failed"
                with self.lock:
                    print(text, flush=True)
                    with open(self.folder / "failures.txt", "a", encoding="utf-8") as f:
                        f.write(f"{text}: {problem}\n\n")
            raise RuntimeError(f"{text}. See failures.txt")


def run_with_limits(command, seconds, **options):
    """Run a process; None if it went well, else what went wrong. A process that hangs is stopped: it has BUILD_LIMIT_S until
    it prints BUILT, then RUN_LIMIT_S per simulated second (about 5 to 10 times what a run needs)."""
    t0, stopped = time.time(), []
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err:
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                             errors="replace", env={**os.environ, "OMP_NUM_THREADS": "1"}, **options)

        def limit(after_s, what):
            def stop():
                stopped.append(what)
                p.kill()
            timer = threading.Timer(after_s, stop)
            timer.daemon = True
            timer.start()
            return timer
        timer = limit(BUILD_LIMIT_S, "building the cell")
        for line in p.stdout:
            if line.strip() == "BUILT":
                timer.cancel()
                timer = limit(RUN_LIMIT_S * (seconds + SKIP_MS / 1000), "running")
        code = p.wait()
        timer.cancel()
        if code == 0:
            return None
        err.seek(0)
        return (f"{'stopped, it took too long: ' + stopped[0] if stopped else f'exit code {code}'}, after {time.time() - t0:.0f} s\n"
                + err.read()[-1500:])


def next_strength(points, target):
    """Strength to try next, between the neighbours of the first crossing of the target; None if every rate is below it.
    points: {strength: rate}."""
    ws = sorted(points)
    above = [w for w in ws if points[w] >= target]
    if not above:
        return None
    hi = above[0]
    below = [w for w in ws if w < hi]
    if not below:
        return hi * 0.8
    lo = below[-1]
    share = 0.5 if points[lo] == 0 else np.log(target / points[lo]) / np.log(points[hi] / points[lo])
    return float(lo * (hi / lo) ** np.clip(share, 0.1, 0.9))


def close_enough(rate, target, seconds=SECONDS):
    return abs(rate - target) * seconds <= max(2.0, 0.1 * target * seconds)


def baseline(run, cell, target, rough):
    """(strength, rate) of the 10 s run without a field that comes closest to the target rate."""
    points, full = dict(rough), {}
    for _ in range(1 if run.quick else 5):
        w = next_strength(points, target) or max(points, key=points.get)
        w = float(f"{w:.4e}")
        if w in full:
            break
        full[w] = r = run.one(cell, w, "none")
        if close_enough(r, target):
            break
        ws = sorted(rough)                                # move the rough curve onto the 10 s run, then keep what agrees
        expected = np.interp(np.log(w), np.log(ws), [rough[x] for x in ws])
        scale = r / expected if r > 0 and expected > 0 else 1.0
        points = {x: y * scale for x, y in rough.items() if (x < w and y * scale < r) or (x > w and y * scale > r)} | full
    best = min(full, key=lambda x: abs(full[x] - target))
    return best, full[best]


def summary(run, chosen):
    rows = []
    for (cell, target), (w, _) in chosen.items():
        m0, base = load_npz(run.path(cell, w, "none"))
        for o in ("none", *ORIENTATIONS):
            m, d = load_npz(run.path(cell, w, o))
            a, b = base["main_ms"][base["main_ms"] >= SKIP_MS], d["main_ms"][d["main_ms"] >= SKIP_MS]
            near = np.array([b[np.argmin(np.abs(b - x))] - x for x in a]) if len(b) else np.full(len(a), np.nan)
            kept = np.abs(near) < 2.0
            rows.append({"cell": cell, "target_hz": target, "weight_uS": w, "orientation": o, "spikes": len(b),
                         "rate_hz": m["rate_hz"], "plv_20hz": plv(beat_phase(b)), "spikes_without_partner": int(np.sum(~kept)),
                         "median_shift_us": 1000 * float(np.median(np.abs(near[kept]))) if kept.any() else np.nan,
                         "minutes": m["took_s"] / 60})
    with open(run.folder / "summary.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)
    with zipfile.ZipFile(run.folder / "rate_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run.folder.glob("*")):
            if f.suffix in (".npz", ".csv", ".json", ".txt") and not f.name.startswith("."):
                z.write(f, f.name)
    print(f"finished: {run.folder / 'summary.csv'} and rate_test.zip")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--one", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        cell, weight, orientation, seconds, dt, out = json.loads(a.one)
        return simulate(cell, weight, orientation, seconds, dt, out)
    run = Runner(a.cores, a.quick)
    run.folder.mkdir(parents=True, exist_ok=True)
    jobs = {(c, START_US[c] * f): run.pool.submit(run.one, c, START_US[c] * f, "rough") for c in CELLS for f in run.factors}
    rough = {c: {float(f"{w:.4e}"): j.result() for (x, w), j in jobs.items() if x == c} for c in CELLS}
    pairs = [(c, target) for c in CELLS for target in run.targets]
    with ThreadPoolExecutor(len(pairs)) as outer:         # one search per cell and rate; the runs share run.pool
        class Shared:
            quick = run.quick
            one = staticmethod(lambda *x: run.pool.submit(run.one, *x).result())
        found = list(outer.map(lambda q: baseline(Shared, *q, rough[q[0]]), pairs))
    chosen = dict(zip(pairs, found))
    (run.folder / "chosen.json").write_text(json.dumps([[*k, *v] for k, v in chosen.items()]))
    for (c, target), (w, rate) in chosen.items():
        print(f"cell {c}, {target} Hz wanted: {rate:.1f} Hz at {w:.4e} uS" + ("" if run.quick or close_enough(rate, target) else "  (NOT close)"))
    for j in [run.pool.submit(run.one, c, w, o) for (c, _), (w, _) in chosen.items() for o in ORIENTATIONS]:
        j.result()
    summary(run, chosen)


if __name__ == "__main__":
    main()

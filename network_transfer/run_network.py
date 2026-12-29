"""Step 5. The unstimulated postsynaptic neurons for one condition; saves their spike times.

Without connections every neuron is a separate job on one core:
    python run_network.py --neuron 0 --condition TIS --peak 10 --stimulated 100 --seed 0
SHIFTED is TIS with a random delay within one beat for each stimulated input: same locking, no common phase.
With connections all neurons run together, one per MPI process:
    mpiexec -n 50 python run_network.py --connected --condition TIS --peak 10 --stimulated 100 --seed 0"""
import argparse
import json
import os
import time

import numpy as np

import settings as S
from common import net_file, network_cells, post_tuning_file, save_npz
from network_inputs import connections, input_locking, trains
from neuron_setup import SIM_DIR
from postsynaptic import PostsynapticCell, choose_inputs, stimulation_order
from surrogate import Surrogate, load, placeholder_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--neuron", type=int, help="index in the network, without --connected")
    p.add_argument("--connected", action="store_true")
    p.add_argument("--condition", choices=("baseline", "TIS", "HFS", "SHIFTED"), required=True)
    p.add_argument("--peak", type=float, default=0.0)
    p.add_argument("--inputs", type=int, default=S.N_INPUTS)
    p.add_argument("--stimulated", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=float, default=S.NET_RUN_S)
    p.add_argument("--placeholder", action="store_true", help="code test: Poisson trains, scale 1")
    a = p.parse_args()
    if (a.condition == "baseline") != (a.peak == 0 or a.stimulated == 0) or a.stimulated > a.inputs:
        p.error("baseline goes with --peak 0 and --stimulated 0; the others need both, and stimulated <= inputs")
    if a.connected == (a.neuron is not None):
        p.error("give either --neuron or --connected")
    cells = network_cells(S.NETWORK)
    pc, me = None, a.neuron
    if a.connected:
        os.chdir(SIM_DIR)                     # NEURON loads the compiled mechanisms of the folder it is imported in
        from neuron import h
        h.nrnmpi_init()
        pc = h.ParallelContext()
        me = int(pc.id())
        if int(pc.nhost()) != len(cells):
            raise SystemExit(f"start {len(cells)} MPI processes, one per neuron (got {int(pc.nhost())})")
    out = net_file(a.connected, a.condition, a.peak, a.inputs, a.stimulated, a.seed, me)
    if not a.connected and out.exists():
        return print(f"exists: {out}")
    sur = Surrogate(placeholder_model()) if a.placeholder else load(draw=a.seed)
    cell_id, copy = cells[me]
    cell = PostsynapticCell(cell_id, copy, a.inputs, seed=a.seed)
    scale = 1.0 if a.placeholder else json.loads(post_tuning_file(cell_id, a.inputs).read_text())["excitatory_scale"]
    ms = a.seconds * 1000
    tr = trains(sur, cell.inputs, me, a.seed, a.condition, a.peak, a.stimulated, ms)
    links = connections(cells, [choose_inputs(c, k, a.inputs) for c, k in cells], a.seed)[me] if a.connected else {}
    cell.drive(tr, scale, skip=set(links))
    t0 = time.process_time()
    if a.connected:
        res = run_connected(pc, cell, me, links, scale, ms)
    else:
        res = cell.run(ms)
    stim = [k for k in stimulation_order(cell.inputs)[:a.stimulated] if k not in links]
    s = res["spikes_ms"]
    save_npz(out, {
        "neuron": me, "cell_id": cell_id, "copy": copy, "cell_type": cell.type, "condition": a.condition,
        "tis_peak_V_per_m": a.peak, "inputs": a.inputs, "stimulated": a.stimulated, "stimulated_present": len(stim),
        "connected": a.connected, "inputs_from_network": len(links), "seed": a.seed, "excitatory_scale": scale,
        "seconds": a.seconds, "discard_ms": S.DISCARD_MS, "placeholder": a.placeholder,
        "input_phase_sum": input_locking([tr[k] for k in stim], S.DISCARD_MS),
        "vm_median_mV": res["vm_median_mV"], "computing_s": time.process_time() - t0}, spikes_ms=s)
    print(f"neuron {me} ({cell.type}): {np.sum(s >= S.DISCARD_MS) / (a.seconds - S.DISCARD_MS / 1000):.2f} Hz, "
          f"{(time.process_time() - t0) / a.seconds:.0f} s of computing per simulated second", flush=True)
    if a.connected:
        pc.barrier()
        h.quit()


def run_connected(pc, cell, me, links, scale, ms):
    """All neurons together. links = {input index: source neuron} for this neuron."""
    h = cell.h
    pc.set_gid2node(me, me)
    detector = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
    detector.threshold = 0
    pc.cell(me, detector)
    keep = []
    for k, src in links.items():
        for syn, delay, w in cell.sources[k]:
            nc = pc.gid_connect(src, syn)
            nc.delay, nc.weight[0] = delay, w * (scale if cell.inputs[k][0] == "E" else 1.0)
            keep.append(nc)
    cell.record()
    h.dt = S.POST_DT_MS
    h.steps_per_ms = round(1 / S.POST_DT_MS)
    pc.set_maxstep(10)
    h.finitialize(-75)
    pc.psolve(ms)
    return cell.result()


if __name__ == "__main__":
    main()

"""Checks that need no NEURON: python -m pytest network_transfer/tests"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import cell_list                                                                      # noqa: E402
import neuron_setup                                                                   # noqa: E402
import settings as S                                                                  # noqa: E402
import analyse                                                                        # noqa: E402
from network_inputs import connections, trains                                                # noqa: E402
from postsynaptic import COL, choose_inputs, read_map, stimulation_order                                                # noqa: E402
from sample_size import spikes_needed                                                 # noqa: E402
from spikes import beat_phase, input_times, plv, ppc                                  # noqa: E402
from surrogate import Surrogate, fit, fit_locking, placeholder_model                  # noqa: E402
from common import save_npz                                                           # noqa: E402
from tuning import find_strength, fit_curve, strength_for                                                    # noqa: E402


def test_beat_phase_is_even_and_zero_at_envelope_peak():
    assert plv(beat_phase(np.arange(0, 1000, 0.5))) < 1e-9
    t = np.arange(0, 50, 0.001)
    tis = np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 2.02 * t)
    top = t[np.argmax(np.abs(tis))]
    assert min(top, 50 - top) < 0.5


def test_input_depends_on_neuron_only():
    a = input_times(100, 60000, 6, 0, 0)
    assert np.array_equal(a, input_times(100, 60000, 6, 0, 0))
    assert not np.array_equal(a, input_times(100, 60000, 6, 1, 0))
    assert abs(len(a) / 60 - 100) < 5


def test_ppc_has_no_small_sample_bias():
    rng = np.random.default_rng(0)
    assert abs(np.mean([ppc(rng.uniform(0, 2 * np.pi, 10)) for _ in range(4000)])) < 0.01


def test_find_strength():
    x, _ = find_strength(lambda xs: [5 * max(0, np.log(v / 0.002)) for v in xs], 1.0, 1e-4, 1e-2)
    assert x == pytest.approx(0.002 * np.exp(0.2), rel=0.05)
    x, _ = find_strength(lambda xs: [100 * v for v in xs], 1.0, 1, 10)           # target below the first range
    assert x == pytest.approx(0.01, rel=0.05)
    with pytest.raises(RuntimeError, match="active without"):
        find_strength(lambda xs: [5.0] * len(xs), 1.0, 1e-4, 1e-2)
    with pytest.raises(RuntimeError, match="stays below"):
        find_strength(lambda xs: [0.0] * len(xs), 1.0, 1e-4, 1e-2)


def test_surrogate_rate_locking_and_pairing():
    m = placeholder_model(0.1)
    m["L2/3 PC"]["gamma_shape"] = 2.0
    s = Surrogate(m)
    base = [s.train("L2/3 PC", "baseline", 0, 1e6, [1, k]) for k in range(30)]
    tis = [s.train("L2/3 PC", "TIS", 10, 1e6, [1, k]) for k in range(30)]
    assert np.mean([len(x) for x in base]) == pytest.approx(1000, rel=0.03)
    assert np.array_equal(base[0], s.train("L2/3 PC", "TIS", 0, 1e6, [1, 0]))
    assert plv(beat_phase(np.concatenate(base))) < 0.02
    assert plv(beat_phase(np.concatenate(tis))) == pytest.approx(0.1, abs=0.02)
    assert len(tis[0]) == len(base[0]) and np.max(np.abs(tis[0] - base[0])) < 50
    isi = np.diff(tis[0])
    assert isi.std() / isi.mean() == pytest.approx(2 ** -0.5, rel=0.1)


def test_fit_recovers_known_locking(tmp_path):
    truth = Surrogate(placeholder_model(0.02))
    files = []
    for cond, e in [("baseline", 0.0), ("TIS", 10.0), ("TIS", 20.0), ("TIS", 40.0)]:
        for k in range(8):
            f = tmp_path / f"{cond}_{e:g}_{k}.npz"
            t = truth.train("L2/3 PC", cond, e, 4e5, [int(e), k])
            save_npz(f, {"cell_id": 6, "cell_type": "L2/3 PC", "copy": k, "condition": cond, "tis_peak_V_per_m": e,
                         "discard_ms": 1000.0, "seconds": 400.0}, spikes_ms=t)
            files.append(f)
    L = fit(files, draws=40)["L2/3 PC"]
    got = L["locking"]["TIS"]
    lo, hi = np.percentile(np.array(got["draws_b_phase_p"])[:, 0], [0.5, 99.5])
    assert lo < 0.04 < hi and hi - lo < 0.03
    assert L["rate_hz"] == pytest.approx(1.0, rel=0.05)
    assert got["gain_in_loglik_over_no_locking"] > 20


def test_free_power():
    rng, E = np.random.default_rng(1), np.array([10.0, 20.0, 40.0])
    n = np.array([200000, 200000, 200000])
    ph = [rng.vonmises(0.5, 0.05 * (e / 10) ** 2, k) for e, k in zip(E, n)]
    b, mu, p, _ = fit_locking(E, [np.cos(x).sum() for x in ph], [np.sin(x).sum() for x in ph], n, p=None)
    assert (b, mu, p) == pytest.approx((0.05, 0.5, 2.0), abs=0.12)


def test_inputs_are_nested_and_copies_differ():
    a, b = choose_inputs(6, 0, 100), choose_inputs(6, 0, 600)
    na = [x for x in a if x[0] == "E"]
    assert len(na) == 100 and sum(x[0] == "E" for x in b) == 600
    assert all(np.array_equal(p, q) for x, y in zip(na, b) for p, q in zip(x[2], y[2]))
    c = choose_inputs(6, 1, 600)
    assert any(len(x[2]) != len(y[2]) for x, y in zip(b, c))


def test_connections_replace_inputs_of_the_same_type(monkeypatch):
    monkeypatch.setattr(S, "CONNECT_PROB", {("L5", "L5"): 0.2, ("L23_LBC", "L5"): 0.5})
    cells = [(c, k) for c in (16, 37, 32) for k in range(5)]
    inputs = [choose_inputs(c, k, 300) for c, k in cells]
    links = connections(cells, inputs, 0)
    assert sum(map(len, links.values())) > 0
    for t, d in links.items():
        assert t not in d.values() and len(set(d.values())) == len(d)
        assert cells[t][0] != 32 or not d
        for k, src in d.items():
            assert inputs[t][k][1] == {16: "L5_TTPC2", 37: "L5_TTPC1", 32: "L23_LBC"}[cells[src][0]]


def test_l5_inputs_are_stimulated_first():
    x = choose_inputs(16, 0, 800)
    kinds = [x[k][1].startswith("L5_") for k in stimulation_order(x)]
    n = sum(kinds)
    assert len(kinds) == 800 and n > 200 and all(kinds[:n])


def test_cheap_tuning_curve():
    rng, w = np.random.default_rng(2), np.geomspace(4e-4, 4e-3, 8)
    rate = lambda x, f=1.0: np.exp(1.7 - 1.28e-3 * f / x)                              # noqa: E731
    a, k = fit_curve(w, rng.poisson(rate(w) * 200), np.full(8, 200.0))
    assert rate(strength_for(1.0, a, k)) == pytest.approx(1.0, rel=0.1)


def test_procedures_of_paper_1_can_be_taken_out_of_their_files():
    chooser = neuron_setup.hoc_proc((neuron_setup.SIM_DIR / "cellChooser_myelin.hoc").read_text(), "cell_chooser")
    pointers = neuron_setup.hoc_proc((neuron_setup.SIM_DIR / "setPointers.hoc").read_text(), "setpointers")
    assert chooser.count("insert extracellular\n") == 2 and "myelinate_axon" in chooser and chooser.endswith("}")
    assert "e_extracellular(x)" in pointers and pointers.count("proc ") == 1


def _fake(plv_out, rng, n=300, units=60):
    k = lambda: rng.vonmises(0, 2 * plv_out, n) if plv_out else rng.uniform(-np.pi, np.pi, n)   # noqa: E731
    out = {}
    for u in range(units):
        ph = k()
        out[(u % 5, u)] = {"z": np.exp(1j * ph).sum(), "ph": ph, "zin": 1 + 0j, "nin": 10, "s": 300.0, "placeholder": True}
    return out


def test_analysis_finds_locking_and_not_its_absence():
    rng = np.random.default_rng(3)
    data = {("baseline", 0.0, 500, 0): _fake(0, rng), ("TIS", 10.0, 500, 100): _fake(0, rng),
            ("TIS", 10.0, 500, 500): _fake(0.1, rng), ("HFS", 10.0, 500, 500): _fake(0, rng)}
    rows = analyse.table(data, connected=False)
    need = analyse.inputs_needed(rows)
    assert need[("TIS", 10.0, 500)] == 500 and need[("HFS", 10.0, 500)] is None
    r = next(r for r in rows if r["stimulated"] == 500 and r["condition"] == "TIS")
    assert r["low"] < 0.1 < r["high"]


def test_false_positive_rate():
    rng = np.random.default_rng(5)
    p = [analyse.paired(_fake(0, rng, 20, 20), _fake(0, rng, 20, 20), False, rng, 400)["p"] for _ in range(300)]
    assert 0.01 < np.mean(np.array(p) < 0.05) < 0.10


def test_sample_size_matches_simulation():
    n, rng = int(spikes_needed(0.1)), np.random.default_rng(0)
    r2 = np.abs(np.exp(1j * rng.vonmises(0, 0.2010, (4000, n))).mean(1)) ** 2
    assert np.mean(np.exp(-n * r2) < 0.05) == pytest.approx(0.8, abs=0.04)


def test_receptor_shares_follow_the_blue_brain_files():
    for cell_id in (16, 37, 42):                       # the id lists of synconf.txt come in two formats
        m, seen = read_map(cell_id), set()
        for side in "EI":
            for name, rows in m[side].values():
                seen |= {(side, name, r[COL["nmda"]], r[COL["gabab"]], r[COL["e_gabaa"]]) for r in rows}
        assert {v for s, _, _, _, v in seen if s == "I"} == {-80.0}
        assert {v for s, n, _, v, _ in seen if s == "I" and "BC" in n} <= {0.0}
        if cell_id == 42:
            assert {v for s, _, v, _, _ in seen if s == "E"} == {0.8}
        else:
            assert {v for s, n, v, _, _ in seen if n.startswith("L5_TTPC")} == {0.71}
            assert {v for s, n, v, _, _ in seen if s == "E" and not n.startswith("L5_TTPC")} == {0.4}
            assert any(v == 0.75 for _, _, _, v, _ in seen)


def test_every_map_type_has_a_stand_in():
    for c, _ in S.NETWORK:
        for _, mtype, _ in choose_inputs(c, 0, 50):
            S.surrogate_type(mtype)


def test_shifted_control_keeps_locking_but_loses_the_common_phase():
    sur, inputs = Surrogate(placeholder_model(0.3)), [("E", "L5_TTPC2", [])] * 60
    tis, shifted, none = (trains(sur, inputs, 0, 0, c, 10.0 * (c != "baseline"), 60 * (c != "baseline"), 300_000)
                          for c in ("TIS", "SHIFTED", "baseline"))
    each = [np.mean([abs(np.exp(1j * beat_phase(x)).mean()) for x in t]) for t in (tis, shifted)]
    pooled = [plv(beat_phase(np.concatenate(t))) for t in (tis, shifted)]
    assert abs(each[0] - each[1]) < 0.02 and pooled[0] > 0.27 and pooled[1] < 0.12
    assert [len(x) for x in shifted] == [len(x) for x in none]


def test_neuron_loads_without_its_graphical_interface(monkeypatch):
    monkeypatch.delitem(sys.modules, "neuron", raising=False)
    monkeypatch.setenv("NEURON_MODULE_OPTIONS", "-NSTACK 100000")
    neuron_setup.no_gui()
    assert neuron_setup.os.environ["NEURON_MODULE_OPTIONS"].split() == ["-nogui", "-NSTACK", "100000"]
    monkeypatch.delenv("NEURON_MODULE_OPTIONS")
    monkeypatch.setitem(sys.modules, "neuron", object())
    with pytest.raises(RuntimeError, match="graphical interface"):
        neuron_setup.no_gui()


def test_no_file_imports_neuron_before_the_option_is_set():
    for path in Path(neuron_setup.__file__).parent.glob("*.py"):
        lines = path.read_text().splitlines()
        assert not [x for x in lines if x.startswith(("from neuron import", "import neuron\n"))], path.name
        if any(x.strip().startswith("from neuron import") for x in lines) and path.name != "neuron_setup.py":
            assert any(x.startswith("from neuron_setup import") for x in lines), path.name


def test_wrong_cell_stops_the_run():
    good = neuron_setup.json.loads(neuron_setup.REFERENCE.read_text())
    assert set(good) == {str(i) for i in cell_list.ALL_CELLS}
    neuron_setup.check_build(37, good["37"])
    for change in ({"segments": 8622}, {"area_um2": good["37"]["area_um2"] * 1.001}, {"mechanisms": {}}):
        with pytest.raises(RuntimeError, match="built wrongly"):
            neuron_setup.check_build(37, {**good["37"], **change})


def test_basket_cells_are_added_after_the_cells_of_paper_1():
    assert cell_list.ALL_CELLS == list(range(1, 47)) and S.BASKET_CELLS == list(cell_list.EXTRA_CELLS)
    assert cell_list.cell_name(41) == "L5_TTPC1_cADpyr232_5" and cell_list.cell_type(44) == "L5 NBC"
    assert {p.name for p in cell_list.EXTRA_DIR.iterdir() if p.is_dir()} == {n for n, _ in cell_list.EXTRA_CELLS.values()}
    for c in S.BASKET_CELLS:
        folder = cell_list.cell_folder(c, neuron_setup.SIM_DIR)
        assert "CC-BY-NC-SA" in (folder / "LICENSE").read_text()
        assert not [x for x in (folder / "template.hoc").read_text().splitlines() if x.strip().startswith("replace_axon()")]
        assert cell_list.cell_type(c) in S.SYNAPSE_SITE


@pytest.mark.parametrize("script", ["tune_presynaptic", "run_presynaptic", "tune_postsynaptic", "run_network", "analyse", "neuron_setup", "rate_test"])
def test_every_script_starts_on_its_own(script, tmp_path):
    r = subprocess.run([sys.executable, Path(neuron_setup.__file__).with_name(f"{script}.py"), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]


@pytest.mark.parametrize("points", [3, 4, 8])
def test_rough_search_ends_close_to_the_first_spikes(points):
    """A fast-spiking cell goes from silent to a high rate within a small range. The longer runs are done at 0.5 to 2
    times the rough strength, so that range has to reach strengths that make the cell fire."""
    def rates(ws):
        return [0.0 if w < 4e-4 else 60.0 * (1 - 4e-4 / w) + 3 for w in ws]
    rough, _ = find_strength(rates, 2.0, 1e-4, 1e-2, rounds=0, points=points, width=2)
    assert rates([2 * rough])[0] > 0 and rates([0.5 * rough])[0] == 0


def test_only_the_added_basket_cells_get_a_holding_current():
    from cell_list import EXTRA_CELLS, holding_current_nA
    assert all(holding_current_nA(c) == 0 for c in range(1, 42))
    assert all(-0.07 < holding_current_nA(c) < -0.03 for c in EXTRA_CELLS)


def test_field_can_point_at_any_angle_to_the_axon():
    from common import pre_file
    from presynaptic import axon_dir_in_model_frame, field_direction
    axon = axon_dir_in_model_frame([0.3, -0.9, 0.4])
    for angle in (0, 45, 90, 135, 180):
        for turn in (0, 90, 200):
            f = field_direction(axon, angle, turn)
            assert np.isclose(np.linalg.norm(f), 1) and np.isclose(f @ axon, np.cos(np.radians(angle)))
    assert np.isclose(field_direction(axon, 90, 0) @ field_direction(axon, 90, 90), 0)
    assert pre_file(16, 0, 0, "TIS", 1.0).parent.parent.name == "presynaptic"
    assert pre_file(16, 0, 0, "TIS", 1.0, 90, 0).parent.parent.name == "orientations"


def test_field_currents_of_a_branched_cable():
    """Three segments that meet at a point without membrane: the currents are those of the resistor network, and sum to zero."""
    from fast_field import axial_currents
    ve, r = np.array([1.0, 0.0, -4.0]), np.array([1.0, 2.0, 4.0])
    middle = np.sum(ve / r) / np.sum(1 / r)
    found = axial_currents(3, 4, [(0, 3, 1.0), (1, 3, 2.0), (3, 2, 4.0)], ve)
    assert np.allclose(found, (middle - ve) / r) and np.isclose(found.sum(), 0)
    assert np.allclose(axial_currents(3, 4, [(0, 3, 1.0), (1, 3, 2.0), (3, 2, 4.0)], np.ones(3)), 0)


def test_rate_test_finds_the_strength_for_each_rate():
    import rate_test as R

    class Run:
        quick, calls = False, 0

        @staticmethod
        def one(cell, w, orientation):
            Run.calls += 1
            return min(40.0, 1.1 * (w / 1e-3) ** 3)
    rough = {1e-3 * f: min(38.0, 0.9 * f ** 3) for f in R.FACTORS}
    for target in R.TARGETS_HZ:
        Run.calls = 0
        _, rate = R.baseline(Run, 16, target, rough)
        assert R.close_enough(rate, target) and Run.calls <= 5
    w, rate = R.baseline(type("Low", (), {"quick": False, "one": staticmethod(lambda *a: 12.0)}), 16, 30, {1e-3: 1.0, 2e-3: 12.0, 4e-3: 8.0})
    assert (w, rate) == (2e-3, 12.0)                      # out of reach: the strength with the highest rate


def test_a_run_that_hangs_is_stopped(monkeypatch):
    import rate_test as R
    monkeypatch.setattr(R, "BUILD_LIMIT_S", 1.5)
    monkeypatch.setattr(R, "RUN_LIMIT_S", 1.0)
    monkeypatch.setattr(R, "SKIP_MS", 0.0)
    built = "print('BUILT', flush=True); "
    assert R.run_with_limits([sys.executable, "-c", built + "print(1)"], 5) is None
    assert "building" in R.run_with_limits([sys.executable, "-c", "import time; time.sleep(30)"], 5)
    assert "running" in R.run_with_limits([sys.executable, "-c", built + "import time; time.sleep(30)"], 1)
    assert R.run_with_limits([sys.executable, "-c", built + "import time; time.sleep(2)"], 5) is None
    assert "exit code 3" in R.run_with_limits([sys.executable, "-c", "import sys; sys.exit(3)"], 5)

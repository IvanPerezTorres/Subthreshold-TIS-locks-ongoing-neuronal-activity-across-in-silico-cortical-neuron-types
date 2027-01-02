"""Step 3. A statistical stand-in for the stimulated presynaptic neurons, fitted to the detailed runs.

Each cell type gets: its rate and the spread of rates between neurons, the regularity of its intervals (gamma
shape), and its locking to the beat as a function of the field E. Spike phases follow a von Mises density with
concentration kappa = b * E**p around a preferred phase; for weak locking PLV = kappa / 2. p is 2 by default
(TIS acts through a nonlinearity, so its beat signal grows with the square of a weak field); the fit also
reports how much better a free p would do. Calibration fields enter only here.

b, p and the preferred phase are re-estimated on resampled neurons; each network run draws one such estimate,
so the uncertainty of the weak-field locking reaches the final result.

Not carried over: the change of rate with the field. It is written to surrogate.json (rate_ratio) as a check.

python surrogate.py fit [--free_p]        reads presynaptic/, writes surrogate.json
"""
import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e

import settings as S
from common import RESULTS, SURROGATE_FILE, load_npz, save_json
from spikes import F_BEAT_HZ, beat_phase

E_REF = 10.0                                    # b is the concentration at 10 V/m


def kappa(E, b, p):
    return b * (np.asarray(E, float) / E_REF) ** p


def _nll(par, C, Sn, N, E, p):
    """Negative log likelihood from the sums of cos and sin over the N spikes at each field."""
    bx, by = par[:2]
    p = p if p is not None else np.exp(par[2])
    g = (E / E_REF) ** p
    k = np.hypot(bx, by) * g
    return -np.sum(g * (bx * C + by * Sn) - N * (np.log(i0e(k)) + k))


def fit_locking(E, C, Sn, N, p=2.0):
    """Fit over all fields at once. Returns b, preferred phase (rad), p, log likelihood."""
    E, C, Sn, N = (np.asarray(x, float) for x in (E, C, Sn, N))
    start = [2 * C.sum() / N.sum(), 2 * Sn.sum() / N.sum()] + ([np.log(2.0)] if p is None else [])
    r = minimize(_nll, start, args=(C, Sn, N, E, p), method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    return float(np.hypot(*r.x[:2])), float(np.arctan2(r.x[1], r.x[0])), float(p if p else np.exp(r.x[2])), -float(r.fun)


def _gather(files):
    """Pool the segments of each neuron: {(type, condition, peak): {(cell, copy): dict}}."""
    out = {}
    for f in files:
        m, d = load_npz(f)
        t = d["spikes_ms"]
        t = t[t >= m["discard_ms"]]
        z = np.exp(1j * beat_phase(t)).sum()
        e = out.setdefault((m["cell_type"], m["condition"], m["tis_peak_V_per_m"]), {})
        n = e.setdefault((m["cell_id"], m["copy"]), {"z": 0j, "n": 0, "s": 0.0, "isi": []})
        n["z"] += z
        n["n"] += t.size
        n["s"] += m["seconds"] - m["discard_ms"] / 1000
        n["isi"].append(np.diff(t))
    return out


def _shape(isis):
    """Gamma shape from intervals pooled after scaling each neuron to mean 1 (1 = Poisson)."""
    x = [np.concatenate(i) for i in isis]
    x = [i / i.mean() for i in x if i.size >= 5]
    if not x:
        return 1.0
    x = np.concatenate(x)
    return float(np.clip(1.0 / x.var(), 0.2, 20.0))


def _table(groups, keys):
    peaks = sorted(groups)
    rows = [[sum(groups[p][k]["z"] for k in keys if k in groups[p]), sum(groups[p][k]["n"] for k in keys if k in groups[p]), p]
            for p in peaks]
    z, n, e = (np.array([r[i] for r in rows]) for i in range(3))
    return e.real.astype(float), z.real, z.imag, n.real.astype(float)


def fit(files, p=2.0, draws=200, seed=0):
    data, rng, model = _gather(files), np.random.default_rng(seed), {}
    for ctype in sorted({k[0] for k in data}):
        base = data.get((ctype, "baseline", 0.0), {})
        if not base:
            raise SystemExit(f"{ctype}: no baseline runs")
        rates = np.array([v["n"] / v["s"] for v in base.values()])
        # part of the spread between neurons is counting noise; keep only the rest
        extra = max(rates.var(ddof=1) - np.mean([v["n"] / v["s"] ** 2 for v in base.values()]), 0.0) if len(rates) > 1 else 0.0
        entry = {"neurons": len(base), "rate_hz": float(rates.mean()), "rate_sd_hz": float(np.sqrt(extra)),
                 "gamma_shape": _shape([v["isi"] for v in base.values()]), "locking": {}}
        for cond in ("TIS", "HFS"):
            groups = {k[2]: v for k, v in data.items() if k[:2] == (ctype, cond)}
            if not groups:
                continue
            keys = sorted(set().union(*groups.values()))
            table = _table(groups, keys)
            b, mu, pp, ll = fit_locking(*table, p=p)
            boot = []
            for _ in range(draws):
                pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
                boot.append(fit_locking(*_table(groups, pick), p=p)[:3])
            ratio = {f"{E:g}": float(np.mean([v["n"] / v["s"] for v in g.values()]) / rates.mean()) for E, g in groups.items()}
            entry["locking"][cond] = {
                "b": b, "phase_rad": mu, "p": pp, "draws_b_phase_p": boot,
                "gain_in_loglik_over_no_locking": ll + float(_nll([0.0, 0.0], *table[1:4], table[0], pp)),
                "gain_in_loglik_if_p_free": fit_locking(*table, p=None)[3] - ll,
                "rate_ratio": ratio, "spikes": {f"{E:g}": int(n) for E, n in zip(table[0], table[3])}}
        model[ctype] = entry
    return model


POISSON = {"rate_hz": S.TARGET_RATE_HZ, "rate_sd_hz": 0.0, "gamma_shape": 1.0}    # inputs that never see a field


class Surrogate:
    """Generates spike trains. rate_hz overrides the fitted mean rate (the tuned target is 1 Hz)."""

    def __init__(self, model, draw=None):
        self.model, self.draw = model, draw

    def concentration(self, ctype, condition, peak):
        """(kappa, preferred phase); draw None = best estimate, an integer = that bootstrap estimate."""
        if condition == "baseline" or peak == 0:
            return 0.0, 0.0
        L = self.model[ctype]["locking"][condition]
        b, mu, p = (L["b"], L["phase_rad"], L["p"]) if self.draw is None else L["draws_b_phase_p"][self.draw % len(L["draws_b_phase_p"])]
        return float(kappa(peak, b, p)), mu

    def train(self, ctype, condition, peak, t_stop_ms, seed, rate_hz=None, phase_shift=0.0):
        """Spike times (ms since the field started). The same seed gives the same random numbers at every field,
        so conditions are compared in pairs."""
        m, rng = POISSON if ctype == "Poisson" else self.model[ctype], np.random.default_rng(seed)
        mean = rate_hz if rate_hz is not None else m["rate_hz"]
        cv = m["rate_sd_hz"] / m["rate_hz"] if m["rate_hz"] > 0 else 0.0
        z = rng.standard_normal()
        rate = mean * np.exp(np.sqrt(np.log1p(cv ** 2)) * z - np.log1p(cv ** 2) / 2)
        k, mu = self.concentration(ctype, condition, peak)
        shape, need = m["gamma_shape"], rate * t_stop_ms / 1000.0
        u, total = [], -20.0                                         # 20 mean intervals of run-in
        while total < need:
            step = rng.gamma(shape, 1.0 / shape, 256)
            u.append(total + np.cumsum(step))
            total = u[-1][-1]
        u = np.concatenate(u) if u else np.zeros(0)
        t = u[(u > 0) & (u < need)] / rate * 1000.0                 # unmodulated times
        return _warp(t, k, mu + phase_shift)


_GRID = np.linspace(0, 2 * np.pi, 2049)


def _warp(t_ms, k, mu):
    """Move spikes within their beat cycle so that phases follow the von Mises density. Zero field moves none."""
    if k == 0 or t_ms.size == 0:
        return t_ms
    d = np.exp(k * (np.cos(_GRID - mu) - 1))
    cdf = np.concatenate(([0.0], np.cumsum((d[1:] + d[:-1]) / 2)))
    cyc = t_ms * F_BEAT_HZ / 1000.0
    n = np.floor(cyc)
    return (n + np.interp(cyc - n, cdf / cdf[-1], _GRID) / (2 * np.pi)) * 1000.0 / F_BEAT_HZ


def load(draw=None):
    return Surrogate(json.loads(SURROGATE_FILE.read_text()), draw)


def placeholder_model(locking_at_10=0.0):
    """A made-up model, ONLY to test the code before real runs exist."""
    types = sorted({v for _, v in S.SURROGATE_TYPE} | {"L2/3 PC"})
    lock = {"b": 2 * locking_at_10, "phase_rad": 0.0, "p": 2.0, "draws_b_phase_p": [[2 * locking_at_10, 0.0, 2.0]]}
    return {t: {"neurons": 0, "rate_hz": 1.0, "rate_sd_hz": 0.0, "gamma_shape": 1.0,
                "locking": {"TIS": dict(lock), "HFS": dict(lock, b=0.0, draws_b_phase_p=[[0.0, 0.0, 2.0]])}} for t in types}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["fit"])
    p.add_argument("--free_p", action="store_true", help="estimate the power of the field instead of using 2")
    a = p.parse_args()
    files = sorted((RESULTS / "presynaptic").glob("*/cell_*.npz"))
    if not files:
        raise SystemExit(f"no presynaptic runs in {RESULTS / 'presynaptic'}")
    model = fit(files, p=None if a.free_p else 2.0)
    save_json(SURROGATE_FILE, model)
    for t, m in model.items():
        print(f"{t}: {m['neurons']} neurons, {m['rate_hz']:.2f} Hz, gamma shape {m['gamma_shape']:.2f}")
        for c, L in m["locking"].items():
            d = np.array(L["draws_b_phase_p"])[:, 0]
            lo, hi = np.percentile(d, [2.5, 97.5]) / 2
            if L["gain_in_loglik_over_no_locking"] < 3.0:      # chi-square, 2 parameters, 5%
                print(f"   {c}: locking not distinguishable from none; b below is an upper-side noise value")
            print(f"   {c}: PLV at 10 V/m {L['b'] / 2:.4f} (95% {lo:.4f} to {hi:.4f}), phase {np.degrees(L['phase_rad']):.0f} deg, "
                  f"power {L['p']:.2f}, log likelihood gained by a free power {L['gain_in_loglik_if_p_free']:.1f}")


if __name__ == "__main__":
    main()

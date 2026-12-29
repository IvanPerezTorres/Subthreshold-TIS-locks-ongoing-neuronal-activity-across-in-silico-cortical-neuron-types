"""How many output spikes a locking of a given size needs (Rayleigh test, 5% level, 80% power), for assumed gains.

The gain (output locking / input locking) is what the study measures, so it is an assumption here, never a result.
python sample_size.py --locking_at_10 0.012 --gains 1 3 10"""
import argparse

from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

import settings as S


def spikes_needed(r, alpha=0.05, power=0.8):
    crit = chi2.ppf(1 - alpha, 2)
    return brentq(lambda nc: ncx2.sf(crit, 2, nc) - power, 1e-6, 200) / (2 * r ** 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--locking_at_10", type=float, default=0.012, help="input PLV at 10 V/m (paper 1, 5 Hz neurons: 0.012)")
    p.add_argument("--gains", type=float, nargs="+", default=[1, 3, 10])
    a = p.parse_args()
    hours = len([1 for _, n in S.NETWORK for _ in range(n)]) * S.TARGET_RATE_HZ * 3600
    print("field  input PLV   " + "".join(f"gain {g:<5g} spikes (network hours)   " for g in a.gains))
    for E in S.STUDY_PEAKS:
        r = a.locking_at_10 * (E / 10) ** 2
        print(f"{E:5g}  {r:.6f}   " + "".join(f"{spikes_needed(g * r):>17,.0f} ({spikes_needed(g * r) / hours:,.2f})".ljust(38) for g in a.gains))

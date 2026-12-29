"""Find the strength that gives a target firing rate. No NEURON here, so it can be tested alone."""
import numpy as np


def find_strength(rates_of, target, lo, hi, rounds=4, points=4, limits=(1e-7, 1e3), tol=0.15, width=np.inf):
    """rates_of(list of strengths) -> list of rates (Hz). Searches on a log scale, several points per round so
    that they can run in parallel. Takes the FIRST upward crossing of the target, since a rate can fall again
    when strong input blocks spiking. It goes on until the two strengths around the target differ by no more than
    the factor width. Returns (strength, history)."""
    seen = {}

    def ask(xs):
        new = [x for x in xs if x not in seen]
        for x, r in zip(new, rates_of(new)):
            seen[x] = float(r)

    ask(list(np.geomspace(lo, hi, points)))
    done = 0
    while True:
        xs = sorted(seen)
        up = next((i for i, x in enumerate(xs) if seen[x] >= target), None)
        if up == 0:
            if xs[0] / 10 < limits[0]:
                raise RuntimeError(f"fires at {seen[xs[0]]:.2f} Hz even at strength {xs[0]:.2g}: "
                                   "the cell is active without this input, so it cannot be tuned down")
            ask(list(np.geomspace(xs[0] / 10, xs[0], points)[:-1]))
        elif up is None:
            if xs[-1] * 10 > limits[1]:
                raise RuntimeError(f"stays below {target} Hz up to strength {xs[-1]:.2g}")
            ask(list(np.geomspace(xs[-1], xs[-1] * 10, points)[1:]))
        else:
            a, b = xs[up - 1], xs[up]
            done += 1
            if b / a <= width and (done > rounds or b / a < 1.02 or abs(seen[b] - target) <= tol * target / 3):
                break
            ask(list(np.geomspace(a, b, points + 2)[1:-1]))
        if len(seen) > 60:
            raise RuntimeError("no stable crossing found")
    ra, rb = seen[a], seen[b]
    x = a * (b / a) ** ((target - ra) / (rb - ra)) if rb > ra else b
    return float(x), [[k, seen[k]] for k in sorted(seen)]


def fit_curve(strengths, spikes, seconds):
    """Poisson fit of log(rate) = a - k / strength: no firing at strength 0, saturation at high strength.
    Uses every run, also those without a spike. Returns (a, k)."""
    from scipy.optimize import minimize
    x, n, s = (np.asarray(v, float) for v in (strengths, spikes, seconds))
    if n.sum() == 0:
        raise RuntimeError("no spikes to fit")
    unit = np.exp(np.average(np.log(x), weights=n + 0.1))

    def nll(p):
        logr = np.clip(p[0] - np.exp(p[1]) * unit / x, -50, 20)
        return np.sum(np.exp(logr) * s - n * logr)
    r = min((minimize(nll, [np.log(n.sum() / s.sum()) + 1, k0], method="Nelder-Mead",
                      options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8}) for k0 in (-1.0, 0.0, 1.0)), key=lambda r: r.fun)
    return float(r.x[0]), float(np.exp(r.x[1]) * unit)


def strength_for(rate, a, k):
    if np.log(rate) >= a:
        raise RuntimeError(f"the fitted curve never reaches {rate} Hz")
    return k / (a - np.log(rate))


def fit_shift(strengths, spikes, seconds, a, k):
    """Factor f so that the short-axon curve, read at strength / f, gives the spike counts of the full cell."""
    from scipy.optimize import minimize_scalar
    x, n, s = (np.asarray(v, float) for v in (strengths, spikes, seconds))

    def nll(lf):
        logr = a - k * np.exp(lf) / x
        return np.sum(np.exp(logr) * s - n * logr)
    return float(np.exp(minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded").x))

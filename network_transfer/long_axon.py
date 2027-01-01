"""A longer main axon: the same cell with a straight, myelinated stretch put in before the last internode.

The new stretch repeats the last internode and node that are of full width, and runs on in the direction of the field, so
it is the case in which the field acts most on a long axon. The ending of the axon stays the same piece, only farther away."""

KEEP = ("g", "e")                             # besides the channel densities (names that end in bar)


def _copy(h, name, old):
    new = h.Section(name=name)
    new.L, new.nseg, new.Ra, new.cm = old.L, old.nseg, old.Ra, old.cm
    for a, b in zip(new, old):
        a.diam = b.diam
    for mech, values in old.psection()["density_mechs"].items():
        new.insert(mech)
        for v in values:
            if v.endswith("bar") or (mech == "pas" and v in KEEP):
                for a, b in zip(new, old):
                    setattr(getattr(a, mech), v, getattr(getattr(b, mech), v))
    for ion, e in (("na_ion", "ena"), ("k_ion", "ek")):
        if h.ismembrane(ion, sec=old):
            setattr(new, e, getattr(old, e))
    return new


def main_axon(h, soma):
    """Sections of the main axon from the soma outwards (some cells list them the other way round)."""
    h.distance(0, soma(0.5))
    s = list(h.main_ax_list)
    return s if h.distance(s[0](0.5)) < h.distance(s[-1](0.5)) else s[::-1]


def lengthen(h, soma, extra_um):
    """Put at least extra_um of axon in before the last internode. xtra.es must be set; it holds the outside potential in mV
    at 1 V/m, which falls or rises by 1 mV per mm along the field. Returns the new sections (keep them: NEURON deletes a
    section that nothing refers to)."""
    m = main_axon(h, soma)
    kind = [s.name().split(".")[-1].split("[")[0] for s in m]
    if kind[-2:] != ["Myelin", "Node"]:
        raise RuntimeError("the main axon does not end in an internode and a node")
    pair = (m[-4], m[-3]) if kind[-4:-2] == ["Myelin", "Node"] else (m[-2], m[-1])
    start, last = m[-3], m[-2]
    moved = [s for s in last.subtree()]
    sign = 1.0 if m[-1](0.5).xtra.es > m[0](0.5).xtra.es else -1.0
    half = start.L / start.nseg / 2                       # from the middle of its last segment to its end
    es = start(1 - 0.5 / start.nseg).xtra.es + sign * half * 1e-3
    parent, new, length = start, [], 0.0
    h.disconnect(sec=last)
    while length < extra_um:
        for old, what in zip(pair, ("Myelin", "Node")):
            s = _copy(h, f"long{what}[{len(new) // 2}]", old)
            s.connect(parent(1), 0)
            for seg in s:
                seg.xtra.es = es + sign * (length + seg.x * s.L) * 1e-3
                h.setpointer(seg.xtra._ref_type, "ex", seg.xtra)      # xtra writes to ex; the fast field does not read it
            length, parent = length + s.L, s
            new.append(s)
    last.connect(parent(1), 0)
    for s in moved:
        for seg in s:
            seg.xtra.es += sign * length * 1e-3
    return new

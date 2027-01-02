"""Electric fields of several electrode pairs in a block of tissue, in 3D.

As in the published models of temporal interference (Grossman et al. 2017, Rampersad et al. 2019), each pair is solved by itself
with the quasi-static equation div(sigma grad V) = 0; the two fields keep their own frequency and only add up in time.
The block is one uniform conductor with insulating walls. Electrodes are round patches on its top and bottom faces with an even
current density. For this shape the discrete equation has an exact solution by cosine transforms, so no iteration is needed.

Units: mm, mA, S/m. Potentials are in mV. The origin is the center of the block and z points up."""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates

SIZE_MM = (40.0, 40.0, 20.0)       # x, y, z
STEP_MM = 0.2
SIGMA = 0.276                       # grey matter, S/m (value used by Rampersad et al. 2019)
RADIUS_MM = 1.5                     # electrodes
APART_MM = 7.0                      # distance of every electrode from the vertical line through the center


def column(x, y):
    """An electrode on the bottom face that gives the current and one above it that takes it: the field points up."""
    return (x, y, "bottom"), (x, y, "top")


# {carrier: [electrode pairs]}. Two pairs: each column makes a vertical field, the same in the middle between them.
TWO_PAIRS = {1: [column(-APART_MM, 0)], 2: [column(APART_MM, 0)]}
# Four pairs, two by two: a second TIS channel at right angles with its own carriers and the same beat. Its envelope adds up.
SECOND_CHANNEL = {1: [column(0, -APART_MM)], 2: [column(0, APART_MM)]}
# Two pairs along the two diagonals, so that the currents cross at the center. Only their vertical parts agree there.
CROSSED = {1: [((APART_MM, 0, "bottom"), (-APART_MM, 0, "top"))], 2: [((-APART_MM, 0, "bottom"), (APART_MM, 0, "top"))]}


class Block:
    """Potential of each carrier for 1 mA (peak) per carrier."""

    def __init__(self, montage=TWO_PAIRS, size=SIZE_MM, step=STEP_MM):
        self.size, self.step = np.array(size, float), step
        self.n = tuple(int(round(s / step)) for s in size)
        self.axes = [(np.arange(n) + 0.5) * step - s / 2 for n, s in zip(self.n, self.size)]
        self.montage = montage
        self.v = {k: self._solve(pairs) for k, pairs in montage.items()}
        self.scale = {k: 1.0 for k in montage}

    def _solve(self, pairs):
        q = np.zeros(self.n)                                                    # current into each cell, mA
        X, Y = np.meshgrid(self.axes[0], self.axes[1], indexing="ij")
        for source, sink in pairs:
            for (x, y, face), sign in ((source, 1.0), (sink, -1.0)):
                patch = np.hypot(X - x, Y - y) <= RADIUS_MM
                q[:, :, -1 if face == "top" else 0] += sign / len(pairs) * patch / patch.sum()
        k = [2 - 2 * np.cos(np.pi * np.arange(n) / n) for n in self.n]
        K = k[0][:, None, None] + k[1][None, :, None] + k[2][None, None, :]
        K[0, 0, 0] = 1.0
        f = dctn(q, type=2, norm="ortho", workers=-1) / K
        f[0, 0, 0] = 0.0
        v = idctn(f, type=2, norm="ortho", workers=-1) / (SIGMA * self.step)     # mA / (S/m mm) = V
        return (1e3 * v).astype(np.float32)

    def _index(self, xyz):
        return ((np.asarray(xyz, float).reshape(-1, 3) + self.size / 2) / self.step - 0.5).T

    def potential(self, k, xyz):
        """mV at the points xyz (mm) from carrier k"""
        return self.scale[k] * map_coordinates(self.v[k], self._index(xyz), order=3, mode="nearest")

    def field(self, k, xyz, d=0.05):
        """V/m (the same as mV/mm) at the points, one row per point"""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        return np.stack([(self.potential(k, xyz - d * e) - self.potential(k, xyz + d * e)) / (2 * d) for e in np.eye(3)], 1)

    def set_center(self, peak):
        """Scale both currents so that at the center each carrier has an upward part of peak/2 (V/m): the sum then
        swings between 0 and peak along z."""
        for k in self.v:
            self.scale[k] = 1.0
            self.scale[k] = peak / 2 / self.field(k, [0, 0, 0])[0, 2]
        return {k: float(s) for k, s in self.scale.items()}                       # mA (peak) per carrier


def envelope_along(E1, E2, n):
    """Swing of the envelope along n, 2 min(|E1n|, |E2n|). For two equal carriers this is the peak of their sum
    (Grossman et al. 2017)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return 2 * np.minimum(abs(E1 @ n), abs(E2 @ n))


def envelope_max(E1, E2):
    """The largest beat over all directions (Grossman et al. 2017; formula as in Rampersad et al. 2019)."""
    E1, E2 = np.array(E1, float), np.array(E2, float)
    flip = np.sum(E1 * E2, 1) < 0
    E2[flip] *= -1                                                              # the sign of one carrier is arbitrary
    a, b = np.linalg.norm(E1, axis=1), np.linalg.norm(E2, axis=1)
    swap = a < b
    E1[swap], E2[swap] = E2[swap].copy(), E1[swap].copy()
    a, b = np.maximum(a, b), np.minimum(a, b)
    cos = np.sum(E1 * E2, 1) / np.maximum(a * b, 1e-30)
    d = E1 - E2
    other = 2 * np.linalg.norm(np.cross(E2, d), axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-30)
    return np.where(b < a * cos, 2 * b, other)


def outside_potentials(cell, block, position_mm=(0, 0, 0)):
    """Potential (mV) of both carriers at every segment of a PresynapticCell whose soma stands at position_mm, upright: the
    y axis of the Blue Brain shapes points to the surface of the cortex and becomes z. Same order as fast_field.axial_network."""
    from fast_field import axial_network
    segments, n_nodes, edges = axial_network(list(cell.h.allsec()))
    xyz = np.array([(s.xtra.x, s.xtra.z, s.xtra.y) for s in segments])
    soma = cell.soma(0.5).xtra
    points = (xyz - (soma.x, soma.z, soma.y)) * 1e-3 + np.asarray(position_mm, float)
    return segments, n_nodes, edges, points, [block.potential(k, points) for k in (1, 2)]


def place(cell, block, position_mm=(0, 0, 0)):
    """Give a PresynapticCell (fast_field=True) the two fields of the block. Its stimulus is then h.s_fieldcur for carrier 1 and
    h.s2_fieldcur for carrier 2, both relative to the currents of block.set_center()."""
    from fast_field import axial_currents
    segments, n_nodes, edges, points, ve = outside_potentials(cell, block, position_mm)
    for name, v in zip(("k", "k2"), ve):
        for seg, nA in zip(segments, axial_currents(len(segments), n_nodes, edges, v)):
            setattr(seg.fieldcur, name, 100.0 * nA / seg.area())
    return points, ve

"""The 3D field and the shift table, without NEURON: python -m pytest tests/test_volume.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from volume.volume_field import Block, TWO_PAIRS, envelope_along, envelope_max      # noqa: E402
from volume.shift_table import beat                                                  # noqa: E402

B = Block(TWO_PAIRS, step=0.5)
B.set_center(5.0)


def test_full_interference_at_the_center():
    E1, E2 = B.field(1, [0, 0, 0]), B.field(2, [0, 0, 0])
    assert np.allclose(E1, [[0, 0, 2.5]], atol=1e-3) and np.allclose(E1, E2, atol=1e-3)
    assert np.isclose(envelope_along(E1, E2, [0, 0, 1])[0], 5.0, atol=1e-3)


def test_the_two_fields_mirror_each_other_and_the_beat_fades():
    p = np.array([[4.0, 3, 2], [12, 0, 0], [16, 16, 0]])
    E1, E2 = B.field(1, p), B.field(2, p * [-1, 1, 1])
    assert np.allclose(E1, E2 * [-1, 1, 1], atol=1e-3)
    e = envelope_along(B.field(1, p), B.field(2, p), [0, 0, 1])
    assert e[0] > e[1] > e[2] and e[2] < 0.3


def test_current_is_conserved():
    """What flows through the middle plane is the current of the electrodes: 1 mA."""
    b = Block(TWO_PAIRS, step=0.5)
    k = b.n[2] // 2
    flux = (b.v[1][:, :, k - 1] - b.v[1][:, :, k]).sum() * 1e-3 * 0.276 * 0.5           # V * S/m * mm = mA
    assert np.isclose(flux, 1.0, atol=1e-3)


def test_envelope_formula_against_the_waveform():
    r = np.random.default_rng(0)
    E1, E2 = r.normal(size=(20, 3)), r.normal(size=(20, 3))
    n = r.normal(size=(40000, 3))
    brute = [max(2 * np.minimum(abs(u @ a), abs(u @ b)))
             for u in [n / np.linalg.norm(n, axis=1, keepdims=True)] for a, b in zip(E1, E2)]
    assert np.allclose(envelope_max(E1, E2), brute, rtol=0.01)


def test_beat_amplitude():
    ph = np.arange(4) / 4
    assert np.isclose(abs(beat(0.003 + 0.02 * np.cos(2 * np.pi * (ph - 0.1)))), 20.0)

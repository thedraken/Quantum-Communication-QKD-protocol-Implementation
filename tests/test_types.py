import numpy as np
import pytest

from bb84.interface_types import Backend, Channel, Qubits, as_bits, random_bits


def test_qubits_normalises_to_uint8():
    q = Qubits([0, 1, 1], [1, 0, 1])
    assert q.bits.dtype == np.uint8
    assert q.bases.dtype == np.uint8
    assert len(q) == 3


def test_qubits_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        Qubits([0, 1], [0])


def test_as_bits_rejects_non_binary_and_2d():
    with pytest.raises(ValueError):
        as_bits([0, 2])
    with pytest.raises(ValueError):
        as_bits([[0, 1]])


def test_random_bits_reproducible():
    a = random_bits(100, np.random.default_rng(1))
    b = random_bits(100, np.random.default_rng(1))
    assert np.array_equal(a, b)
    assert set(np.unique(a)) <= {0, 1}


def test_protocols_are_structural():
    class Ideal:
        def transmit(self, qubits, rng):
            return qubits

    class Perfect:
        def measure(self, qubits, bases, rng):
            return np.where(bases == qubits.bases, qubits.bits,
                            random_bits(len(qubits), rng)).astype(np.uint8)

    assert isinstance(Ideal(), Channel)
    assert isinstance(Perfect(), Backend)

"""Shared interface for the BB84 simulator.

This module is the contract between the four workstreams. It holds only
types and tiny validation helpers, never protocol logic. Change it only
with the whole team's agreement.

Conventions
-----------
- A bit array is a 1-D ``numpy.ndarray`` of dtype ``uint8`` holding 0/1.
- Basis encoding: ``Z_BASIS = 0`` (rectilinear, |0>/|1>),
  ``X_BASIS = 1`` (diagonal, |+>/|->).
- All randomness comes from a ``numpy.random.Generator`` passed in by the
  caller, so every run is reproducible from a seed.
- Functions never mutate their inputs; they return new arrays/objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

Bits = npt.NDArray[np.uint8]
Rng = np.random.Generator

Z_BASIS: int = 0
X_BASIS: int = 1


def as_bits(values: npt.ArrayLike, name: str = "bits") -> Bits:
    """Convert to a 1-D uint8 array of 0/1, raising ValueError otherwise."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return arr.astype(np.uint8, copy=False)


def random_bits(n: int, rng: Rng) -> Bits:
    """n uniformly random bits."""
    return rng.integers(0, 2, size=n, dtype=np.uint8)

@dataclass(frozen=True)
class Qubits:
    """A batch of BB84 qubits in flight.

    Qubit i is the state that encodes ``bits[i]`` in ``bases[i]``. For BB84
    this pair fully describes each (unentangled) qubit, so the NumPy and
    Qiskit backends can share it.
    """

    bits: Bits
    bases: Bits

    def __post_init__(self) -> None:
        bits = as_bits(self.bits, "bits")
        bases = as_bits(self.bases, "bases")
        if bits.shape != bases.shape:
            raise ValueError(
                f"bits and bases differ in length: {bits.size} vs {bases.size}"
            )
        #frozen dataclass: bypass __setattr__ to store the normalised arrays
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "bases", bases)

    def __len__(self) -> int:
        return int(self.bits.size)


@runtime_checkable
class Backend(Protocol):
    """Measures qubits"""

    def measure(self, qubits: Qubits, bases: Bits, rng: Rng) -> Bits:
        """Measure ``qubits[i]`` in ``bases[i]``.

        Same basis as prepared -> the encoded bit, other basis -> a uniformly
        random bit. Returns one bit per qubit.
        """
        ...


@runtime_checkable
class Channel(Protocol):
    """Anything between Alice and Bob: noise, loss, Eve."""

    def transmit(self, qubits: Qubits, rng: Rng) -> Qubits:
        """Return the qubits as they arrive at Bob. Must not mutate input."""
        ...

@dataclass(frozen=True)
class ReconcileResult:
    corrected: Bits  #Bob's key after error correction
    leaked: int      #bits revealed publicly (parities etc.)


class Reconciler(Protocol):
    def __call__(self, alice: Bits, bob: Bits, qber: float, rng: Rng) -> ReconcileResult:
        ...


class KeyLengthFn(Protocol):
    def __call__(self, n: int, qber: float, leaked: int) -> int:
        """Secure final key length (>= 0) for n reconciled bits."""
        ...


class PrivacyAmplifier(Protocol):
    def __call__(self, key: Bits, out_len: int, seed: int) -> Bits:
        """Hash key down to out_len bits; same seed -> same hash on both sides."""
        ...


@dataclass(frozen=True)
class BB84Result:
    n_sent: int
    sifted_len: int        #bits kept after basis comparison
    qber: float       #estimated on the sacrificed sample
    aborted: bool          #qber above threshold
    alice_key: Bits        #final key (empty if aborted, someone was watching)
    bob_key: Bits
    leaked: int = 0        #bits revealed during reconciliation with Eve

    @property
    def keys_match(self) -> bool:
        return bool(np.array_equal(self.alice_key, self.bob_key))

# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Exact (Trotter-free) reference for the infinite-temperature NMR OTOC.

Computes, for the effective Hamiltonian H of a SpinSystem,
    C(t) = Tr[X_m W X_m W^dag] / 2^n,   W = U(t)^dag V U(t),   U(t) = exp(-i H t),
where X_m acts on the measurement spin and V rotates the butterfly spins. This
is Eq. (S13) of arXiv:2510.19550 with S_x -> X_m, normalized so that C(0) = 1.
With V = I the echo is perfect and C(t) = 1 (noiseless Loschmidt echo).

Two methods:
    - "dense": exact trace via one eigendecomposition; for up to ~12 spins.
    - "typicality": average of <psi| X W X W^dag |psi> over Haar-random states
      with sparse time evolution; statistical error ~ 1/sqrt(2^n n_states).
"""

from typing import Literal, Optional, Sequence

import numpy as np
from scipy.sparse.linalg import expm_multiply

from nmr_otoc_hardware.spin_system import SpinSystem, rotation_matrix

_PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)


def _apply_1q(state: np.ndarray, op: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Applies a 2x2 operator to one qubit of a state vector (qubit 0 = MSB)."""
    tensor = state.reshape((2,) * n)
    tensor = np.moveaxis(np.tensordot(op, tensor, axes=([1], [qubit])), 0, qubit)
    return tensor.reshape(-1)


def _kron_1q(op: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Dense matrix of `op` applied to each qubit in `qubits`."""
    factors = [op if q in qubits else np.eye(2) for q in range(n)]
    matrix = np.ones((1, 1), dtype=complex)
    for factor in factors:
        matrix = np.kron(matrix, factor)
    return matrix


def exact_otoc(
    system: SpinSystem,
    times: Sequence[float],
    butterfly_angle: float,
    butterfly_axis: Sequence[float] = (1.0, 0.0, 0.0),
    method: Literal["auto", "dense", "typicality"] = "auto",
    n_states: int = 20,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Computes the infinite-temperature OTOC C(t) without Trotter error.

    Args:
        system: The spin system.
        times: Evolution times in seconds.
        butterfly_angle: Rotation angle theta of V = exp(-i theta n.I) on every
            butterfly spin. 0 gives the Loschmidt echo.
        butterfly_axis: Rotation axis n (normalized internally).
        method: "dense", "typicality", or "auto" (dense up to 12 spins).
        n_states: Number of random states for "typicality".
        seed: Seed for the random states.

    Returns:
        Array of C(t), one value per time.

    Raises:
        ValueError: If the method is unknown or n_states is smaller than 1.
    """
    if method not in ("auto", "dense", "typicality"):
        raise ValueError(f"Unknown method '{method}'. Supported: 'auto', 'dense', 'typicality'.")
    if n_states < 1:
        raise ValueError(f"Need at least one random state, received {n_states}.")
    n = system.n_spins
    if method == "auto":
        method = "dense" if n <= 12 else "typicality"
    rotation = rotation_matrix(butterfly_angle, butterfly_axis)
    times = np.asarray(times, dtype=float)

    if method == "dense":
        energies, vectors = np.linalg.eigh(system.hamiltonian(dense=True))
        x_m = _kron_1q(_PAULI_X, [system.measurement], n)
        v = _kron_1q(rotation, system.butterfly, n)
        values = []
        for t in times:
            u = (vectors * np.exp(-1j * energies * t)) @ vectors.conj().T
            w = u.conj().T @ v @ u
            values.append(np.trace(x_m @ w @ x_m @ w.conj().T).real / 2 ** n)
        return np.array(values)

    if method == "typicality":
        h = system.hamiltonian().tocsc()
        rng = np.random.default_rng(seed)
        rotation_dag = rotation.conj().T

        def apply_w(state, t, rot):
            state = expm_multiply(-1j * t * h, state)
            for q in system.butterfly:
                state = _apply_1q(state, rot, q, n)
            return expm_multiply(1j * t * h, state)

        values = np.zeros(len(times))
        for _ in range(n_states):
            psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
            psi /= np.linalg.norm(psi)
            x_psi = _apply_1q(psi, _PAULI_X, system.measurement, n)
            for k, t in enumerate(times):
                phi = apply_w(psi, t, rotation_dag)
                phi = _apply_1q(phi, _PAULI_X, system.measurement, n)
                phi = apply_w(phi, t, rotation)
                values[k] += np.vdot(x_psi, phi).real
        return values / n_states

    raise ValueError(f"Unknown method '{method}'. Supported: 'auto', 'dense', 'typicality'.")

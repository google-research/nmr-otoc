# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import Optional, List

import cirq
import numpy as np
import scipy
import scipy.linalg

I = np.identity(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
P = {"X": X, "Y": Y, "Z": Z, "I": I}
P2 = {p1 + p2: np.kron(P[p1], P[p2]) for p1 in P for p2 in P}
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def dq_gate_fsim(dt, q0, q1, het, hom, swap=False, tol=1e-5):
    """Implements the gate exp(-i * dt * hom * (XX - YY)) * exp(-i * dt * het * ZZ)
    using a single FSimGate and single-qubit rotations. Optionally includes a SWAP gate.

    Args:
        q0, q1: The qubits to apply the gate to.
        dt: The time step.
        het: The strength of the ZZ interaction (heterogeneous coupling).
        hom: The strength of the XX-YY interaction (homogeneous coupling).
        swap: A boolean flag. If True, a SWAP gate is compiled into the FSimGate.
    """
    phi = -dt * het
    theta = -dt * hom

    # Adjust theta and phi for the swap
    if swap:
        theta += np.pi / 4
        phi += np.pi / 4
        qout = q1
    else:
        qout = q0

    # Construct the circuit
    if abs(phi) < tol:
        circuit = cirq.Circuit(
            cirq.ry(np.pi)(q0),  # Convert XX + YY to XX - YY
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
            cirq.ry(np.pi)(qout),  # Convert XX + YY to XX - YY
        )
    else:
        circuit = cirq.Circuit(
            cirq.ry(np.pi)(q0),  # Convert XX + YY to XX - YY
            cirq.rz(2 * phi)(q0),  # Correct phi rotation to ZZ rotation
            cirq.rz(2 * phi)(q1),  # Correct phi rotation to ZZ rotation
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
            cirq.ry(np.pi)(qout),  # Convert XX + YY to XX - YY
        )
    return circuit

def dipolar_gate_fsim(dt, q0, q1, het, hom, swap=False, tol=1e-5):
    """Implements the gate exp(-i * dt * hom * (XX + YY)) * exp(-i * dt * het * ZZ)
    using a single FSimGate and single-qubit rotations. Optionally includes a SWAP gate.

    Args:
        q0, q1: The qubits to apply the gate to.
        dt: The time step.
        het: The strength of the ZZ interaction (heterogeneous coupling).
        hom: The strength of the XX+YY interaction (homogeneous coupling).
        swap: A boolean flag. If True, a SWAP gate is compiled into the FSimGate.
    """
    phi = dt * het
    theta = dt * hom

    # Adjust theta and phi for the swap
    if swap:
        theta += np.pi / 4
        phi += np.pi / 4
        qout = q1
    else:
        qout = q0

    # Construct the circuit
    if abs(phi) < tol:
        circuit = cirq.Circuit(
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
        )
    else:
        circuit = cirq.Circuit(
            cirq.rz(2 * phi)(q0),  # Correct phi rotation to ZZ rotation
            cirq.rz(2 * phi)(q1),  # Correct phi rotation to ZZ rotation
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
        )
    return circuit


# Exact two-qubit unitaries of the Trotter circuits of the molecular NMR-OTOC experiment
# (arXiv:2510.19550, SI VIII.C). Up to a global phase, dq_swap_unitary(c, 0, dt, zz) is the
# unitary of dq_gate_fsim(dt, q0, q1, het=zz, hom=c, swap=True), and zz_unitary(z, dt) that of
# dq_gate_fsim(dt, q0, q1, het=z, hom=0).


def dq_swap_unitary(c: float, dq_phase: float, dt: float, zz: float = 0.0) -> np.ndarray:
    """SWAP @ exp(-i dt [c (cos a (XX - YY) + sin a (XY + YX)) + zz ZZ]) with a = dq_phase."""
    dq_term = np.cos(dq_phase) * (np.kron(X, X) - np.kron(Y, Y))
    dq_term = dq_term + np.sin(dq_phase) * (np.kron(X, Y) + np.kron(Y, X))
    generator = c * dq_term + zz * np.kron(Z, Z)
    return SWAP @ scipy.linalg.expm(-1j * dt * generator)


def zz_unitary(z: float, dt: float) -> np.ndarray:
    """exp(-i dt z ZZ), diagonal."""
    return np.diag(np.exp(-1j * dt * z * np.array([1, -1, -1, 1])))

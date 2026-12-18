# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import itertools

import cirq
import numpy as np
import pytest

import nmr_otoc_hardware.molecules as molecules
import nmr_otoc_hardware.spin_system as spin_system

# ------ Tests for spin_system.py ------
# The Hamiltonian builder against an explicit cirq.PauliSum, the equivalence of the two
# TARDIS forms, the interaction-frame approximation, input validation and the butterfly
# rotation.


def _random_system(n, dq_phase, seed):
    rng = np.random.default_rng(seed)
    dq, zz = (np.triu(rng.normal(size=(n, n)), 1) for _ in range(2))
    return spin_system.SpinSystem(
        labels=tuple(f"s{i}" for i in range(n)),
        measurement=0,
        butterfly=(n - 1,),
        dq=dq + dq.T,
        zz=zz + zz.T,
        dq_phase=dq_phase,
    )


@pytest.mark.parametrize("dq_phase", [0.0, np.pi / 2, 0.37])
def test_hamiltonian_matches_cirq_pauli_sum(dq_phase):
    """The sparse builder reproduces the Pauli-form Hamiltonian of the module docstring."""
    system = _random_system(4, dq_phase, seed=2026)
    q = cirq.LineQubit.range(4)
    pauli_sum = 0
    for i, j in itertools.combinations(range(4), 2):
        c, a = system.dq[i, j], dq_phase
        pauli_sum += c * np.cos(a) * (cirq.X(q[i]) * cirq.X(q[j]) - cirq.Y(q[i]) * cirq.Y(q[j]))
        pauli_sum += c * np.sin(a) * (cirq.X(q[i]) * cirq.Y(q[j]) + cirq.Y(q[i]) * cirq.X(q[j]))
        pauli_sum += system.zz[i, j] * cirq.Z(q[i]) * cirq.Z(q[j])
    np.testing.assert_allclose(system.hamiltonian(dense=True), pauli_sum.matrix(q), atol=1e-12)


def test_tardis1_phase_is_proton_z_rotation():
    """TARDIS-1 (XY + YX) equals TARDIS-2 form (XX - YY) up to exp(-i pi/8 Z) on each proton."""
    system = _random_system(4, 0.0, seed=7)
    dq = system.dq.copy()
    dq[0, :] = dq[:, 0] = 0.0  # the measurement spin has only ZZ couplings
    h_xx = spin_system.SpinSystem(system.labels, 0, (3,), dq, system.zz, 0.0).hamiltonian(dense=True)
    h_xy = spin_system.SpinSystem(system.labels, 0, (3,), dq, system.zz, np.pi / 2).hamiltonian(dense=True)
    rz = np.diag(np.exp(-1j * np.pi / 8 * np.array([1, -1])))
    r = np.kron(np.eye(2), np.kron(rz, np.kron(rz, rz)))
    np.testing.assert_allclose(r @ h_xx @ r.conj().T, h_xy, atol=1e-12)


def test_keep_measurement_couplings():
    """Only the 13C-H1 coupling survives, and the provenance note is kept."""
    system = molecules.toluene_9q(only_c_h1=True)
    c, h1 = system.index("C"), system.index("H1")
    assert np.count_nonzero(system.zz[c, :]) == 1
    assert system.zz[c, h1] != 0
    assert molecules.toluene_9q().source in system.source


def test_validation_logic():
    """Invalid inputs raise ValueError, as in the RCS experiment."""
    system = molecules.toluene_9q()
    with pytest.raises(ValueError, match="measurement spin cannot"):
        spin_system.SpinSystem(system.labels, 6, (6, 7), system.dq, system.zz)
    asymmetric = system.dq.copy()
    asymmetric[1, 2] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        spin_system.SpinSystem(system.labels, 0, (6,), asymmetric, system.zz)
    with pytest.raises(ValueError, match="Invalid spin pair"):
        spin_system.from_nmr_couplings(("C", "H1"), "C", (), {("C", "H9"): 1.0})
    with pytest.raises(ValueError, match="Unknown sequence"):
        spin_system.from_nmr_couplings(("C", "H1"), "C", (), {}, sequence="TARDIS-3")
    with pytest.raises(ValueError, match="Unknown butterfly spin"):
        spin_system.from_nmr_couplings(("C", "H1"), "C", ("H7",), {("C", "H1"): 1.0})
    with pytest.raises(ValueError, match="Duplicated spin pair"):  # also when the first value is 0
        spin_system.from_nmr_couplings(("C", "H1"), "C", (), {("C", "H1"): 0.0, ("H1", "C"): 5.0})


def test_coupling_matrices_are_real_read_only_copies():
    system = molecules.toluene_9q()
    with pytest.raises(ValueError, match="read-only"):
        system.dq[1, 2] = 0.0
    dq = system.dq.copy()
    copied = spin_system.SpinSystem(system.labels, 0, (6,), dq, system.zz)
    dq[1, 2] = dq[2, 1] = 0.0  # a later change of the input does not reach the system
    assert copied.dq[1, 2] == system.dq[1, 2] != 0
    with pytest.raises(ValueError, match="must be real"):
        spin_system.SpinSystem(system.labels, 0, (6,), 1j * system.dq, system.zz)


def test_rotation_matrix():
    """A pi rotation about x is -iX; a zero rotation is the identity; a zero or incomplete axis is rejected."""
    np.testing.assert_allclose(
        spin_system.rotation_matrix(np.pi, (1, 0, 0)), -1j * cirq.unitary(cirq.X), atol=1e-12)
    np.testing.assert_allclose(spin_system.rotation_matrix(0.0, (0, 2, 1)), np.eye(2))
    with pytest.raises(ValueError, match="zero vector"):
        spin_system.rotation_matrix(1.0, (0, 0, 0))
    with pytest.raises(ValueError, match="three components"):
        spin_system.rotation_matrix(1.0, (1, 0))

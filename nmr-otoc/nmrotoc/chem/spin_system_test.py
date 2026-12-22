# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import itertools

import cirq
import numpy as np
import pytest
import scipy.linalg

import nmrotoc.chem.dmbp as dmbp
import nmrotoc.chem.spin_system as spin_system
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.circuits.trotter as trotter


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
    h_xx = spin_system.SpinSystem(system.labels, 0, (3,), dq, system.zz, 0.0).hamiltonian(
        dense=True
    )
    h_xy = spin_system.SpinSystem(system.labels, 0, (3,), dq, system.zz, np.pi / 2).hamiltonian(
        dense=True
    )
    rz = np.diag(np.exp(-1j * np.pi / 8 * np.array([1, -1])))
    r = np.kron(np.eye(2), np.kron(rz, np.kron(rz, rz)))
    np.testing.assert_allclose(r @ h_xx @ r.conj().T, h_xy, atol=1e-12)


def test_keep_measurement_couplings():
    """Only the 13C-H1 coupling survives, and the provenance note is kept."""
    system = toluene_9q.toluene_9q(only_c_h1=True)
    c, h1 = system.index("C"), system.index("H1")
    assert np.count_nonzero(system.zz[c, :]) == 1
    assert system.zz[c, h1] != 0
    assert toluene_9q.toluene_9q().source in system.source


def test_validation_logic():
    """Inconsistent inputs raise a ValueError that names the problem."""
    system = toluene_9q.toluene_9q()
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
    system = toluene_9q.toluene_9q()
    with pytest.raises(ValueError, match="read-only"):
        system.dq[1, 2] = 0.0
    dq = system.dq.copy()
    copied = spin_system.SpinSystem(system.labels, 0, (6,), dq, system.zz)
    dq[1, 2] = dq[2, 1] = 0.0  # a later change of the input does not reach the system
    assert copied.dq[1, 2] == system.dq[1, 2] != 0
    with pytest.raises(ValueError, match="must be real"):
        spin_system.SpinSystem(system.labels, 0, (6,), 1j * system.dq, system.zz)


def test_slightly_asymmetric_matrices_are_stored_as_their_symmetric_part():
    """An asymmetry within the accepted tolerance is averaged out, so that [i, j] and [j, i]
    hold the same number; an exactly symmetric input is kept bit for bit."""
    system = toluene_9q.toluene_9q()
    dq, zz = system.dq.copy(), system.zz.copy()
    dq[1, 2] *= 1 + 1e-7
    zz[1, 0] *= 1 - 1e-7
    stored = spin_system.SpinSystem(system.labels, 0, (6,), dq, zz)
    assert stored.dq[1, 2] == stored.dq[2, 1] == (dq[1, 2] + dq[2, 1]) / 2
    assert stored.zz[0, 1] == stored.zz[1, 0] == (zz[0, 1] + zz[1, 0]) / 2
    assert np.array_equal(stored.dq, stored.dq.T) and np.array_equal(stored.zz, stored.zz.T)
    same = spin_system.SpinSystem(system.labels, 0, (6,), system.dq, system.zz)
    assert same.dq.tobytes() == system.dq.tobytes() and same.zz.tobytes() == system.zz.tobytes()


def test_rotation_matrix():
    """A pi rotation about x is -iX; a zero rotation is the identity; a zero or incomplete axis is rejected."""
    np.testing.assert_allclose(
        spin_system.rotation_matrix(np.pi, (1, 0, 0)), -1j * cirq.unitary(cirq.X), atol=1e-12
    )
    np.testing.assert_allclose(spin_system.rotation_matrix(0.0, (0, 2, 1)), np.eye(2))
    with pytest.raises(ValueError, match="zero vector"):
        spin_system.rotation_matrix(1.0, (0, 0, 0))
    with pytest.raises(ValueError, match="three components"):
        spin_system.rotation_matrix(1.0, (1, 0))


def test_butterfly_angles():
    """Eqs. (S33) and (S34) with the methyl offsets of SI Tables III (toluene) and I (DMBP): a
    negative offset gives a negative angle, and the constants of the two molecules hold its
    magnitude, bit for bit the angles that the tutorial circuits were built with."""
    assert toluene_9q.TOLUENE_BUTTERFLY_ANGLE == pytest.approx(3.5282, abs=1e-4)
    assert dmbp.DMBP_BUTTERFLY_ANGLE == pytest.approx(3.3434, abs=1e-4)
    assert spin_system.butterfly_angle(-2348.0) == -spin_system.butterfly_angle(2348.0) < 0
    assert spin_system.butterfly_angle(0.0) == 0
    theta = toluene_9q.TOLUENE_BUTTERFLY_ANGLE
    assert theta == -spin_system.butterfly_angle(-2348.0) == 3.5281932747059086
    assert dmbp.DMBP_BUTTERFLY_ANGLE == -spin_system.butterfly_angle(-2225.0) == 3.3433688399576855
    # The two signs give V and V^dag.
    axis = spin_system.BUTTERFLY_AXIS
    np.testing.assert_allclose(
        spin_system.rotation_matrix(-theta, axis),
        spin_system.rotation_matrix(theta, axis).conj().T,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "dq_phase, sign, xyyx_flag",
    [(0.0, -1, False), (np.pi / 2, 1, True), (np.pi, 1, False), (-np.pi / 2, -1, True)],
)
def test_to_experiment_writes_the_couplings_in_the_convention_of_nmrotoc(dq_phase, sign, xyyx_flag):
    """Each multiple of pi/2 of the double-quantum phase maps to a sign of hom and to xyyx_flag."""
    system = _random_system(4, dq_phase, seed=11)
    experiment = spin_system.to_experiment(system)
    np.testing.assert_array_equal(experiment.homogeneous_coupling_mat, sign * system.dq)
    np.testing.assert_array_equal(experiment.heterogeneous_coupling_mat, system.zz)
    assert experiment.xyyx_flag is xyyx_flag
    assert experiment.msmt_id == 0 and experiment.bfly_ids == [3]
    # The experiment owns writable copies; times and gates are not part of a SpinSystem.
    assert experiment.homogeneous_coupling_mat.flags.writeable
    assert experiment.heterogeneous_coupling_mat.flags.writeable
    assert experiment.t_range is None
    assert experiment.bfly_gate is None and experiment.msmt_gate is None


def test_to_experiment_rejects_a_phase_without_counterpart():
    """A double-quantum phase that is no multiple of pi/2 cannot be written with xyyx_flag."""
    with pytest.raises(ValueError, match="multiple of pi/2"):
        spin_system.to_experiment(_random_system(4, 0.37, seed=11))


def test_spin_system_module_imports_the_dataclass_only_inside_to_experiment():
    """The module binds neither cirq nor NMROTOCExperiment: to_experiment imports them itself."""
    assert not {"cirq", "NMROTOCExperiment"} & set(vars(spin_system))


def _swap_network_infidelity(experiment, exact, t, n_steps):
    """1 - |Tr(U_exact^dag U)|^2 / 4^n for the first-order swap-network formula of nmrotoc."""
    n = exact.shape[0].bit_length() - 1
    qubits = cirq.LineQubit.range(n)
    formula = trotter.first_order_trotterize_dq_hamiltonian(experiment, t, n_steps)
    circuit, spin_or_qubit = trotter.make_product_formula_swap_network_dq_hamiltonian(
        formula, qubits
    )
    # An even number of network passes returns every spin to its qubit.
    assert all(spin_or_qubit[spin] == qubit for spin, qubit in enumerate(qubits))
    overlap = np.trace(exact.conj().T @ circuit.unitary(qubit_order=qubits)) / 2**n
    return 1 - abs(overlap) ** 2


@pytest.mark.parametrize("dq_phase", [0.0, np.pi / 2])
def test_to_experiment_gives_the_time_evolution_of_the_spin_system(dq_phase):
    """The product formula of nmrotoc for to_experiment(system) converges to exp(-i t H) of
    SpinSystem.hamiltonian, and does not with the opposite sign of the double-quantum term."""
    system = _random_system(4, dq_phase, seed=5)
    t = 0.3
    exact = scipy.linalg.expm(-1j * t * system.hamiltonian(dense=True))
    coarse = _swap_network_infidelity(spin_system.to_experiment(system), exact, t, 8)
    fine = _swap_network_infidelity(spin_system.to_experiment(system), exact, t, 32)
    assert fine < 1e-3
    assert fine < coarse / 8  # first order: four times the steps, about 16 times less infidelity

    wrong_sign = spin_system.to_experiment(system)
    wrong_sign.homogeneous_coupling_mat *= -1
    assert _swap_network_infidelity(wrong_sign, exact, t, 32) > 0.1


def test_to_experiment_reproduces_the_hamiltonian_matrix_of_nmrotoc():
    """SpinSystem.hamiltonian equals construct_dq_hamiltonian_matrix of nmrotoc.math.operators."""
    pytest.importorskip("openfermion")
    import nmrotoc.math.operators as operators  # needs openfermion

    for system in (toluene_9q.toluene_9q(), _random_system(5, np.pi / 2, seed=3)):
        experiment = spin_system.to_experiment(system)
        theirs = operators.construct_dq_hamiltonian_matrix(
            experiment.homogeneous_coupling_mat,
            experiment.heterogeneous_coupling_mat,
            xyyx_flag=experiment.xyyx_flag,
        )
        np.testing.assert_allclose(system.hamiltonian(dense=True), np.asarray(theirs), atol=1e-9)

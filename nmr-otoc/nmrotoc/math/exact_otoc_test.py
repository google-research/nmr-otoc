# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import numpy as np
import pytest

import nmrotoc.chem.spin_system as spin_system
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.math.exact_otoc as exact_otoc

# Regression values for toluene, the physical identities C(0) = 1, Loschmidt echo = 1 and
# theta -> -theta invariance, and the agreement of the random-state method with the exact
# trace.

DT = toluene_9q.TOLUENE_TROTTER_STEP_S
THETA = toluene_9q.TOLUENE_BUTTERFLY_ANGLE
AXIS = spin_system.BUTTERFLY_AXIS


def test_toluene_exact_regression():
    """Regression for the exact 9Q OTOC at the first six NMR time points."""
    times = np.arange(1, 7) * DT
    expected = {
        False: [0.9796, 0.7590, 0.4866, 0.5512, 0.6203, 0.5927],
        True: [0.9799, 0.7612, 0.4862, 0.5525, 0.6347, 0.6109],
    }
    for only_c_h1, values in expected.items():
        actual = exact_otoc.exact_otoc(toluene_9q.toluene_9q(only_c_h1), times, THETA, AXIS)
        np.testing.assert_allclose(actual, values, atol=1e-4)


def test_otoc_is_one_at_t0():
    """The butterfly commutes with X on the 13C, so C(0) = 1 for any angle."""
    for theta in (0.3, THETA, np.pi):
        assert exact_otoc.exact_otoc(toluene_9q.toluene_9q(), [0.0], theta, AXIS)[
            0
        ] == pytest.approx(1.0)


def test_noiseless_loschmidt_echo_is_one():
    times = np.arange(1, 7) * DT
    np.testing.assert_allclose(
        exact_otoc.exact_otoc(toluene_9q.toluene_9q(), times, 0.0, AXIS), 1.0
    )


def test_butterfly_direction_does_not_matter():
    """Tr[X W^dag X W] = Tr[X W X W^dag], so theta and -theta give the same OTOC."""
    times = np.arange(1, 5) * DT
    system = toluene_9q.toluene_9q()
    np.testing.assert_allclose(
        exact_otoc.exact_otoc(system, times, THETA, AXIS),
        exact_otoc.exact_otoc(system, times, -THETA, AXIS),
        atol=1e-12,
    )


def test_typicality_matches_dense():
    """The random-state estimator (used for 15Q) agrees with the exact trace at 9Q."""
    times = np.array([2, 4]) * DT
    system = toluene_9q.toluene_9q()
    dense = exact_otoc.exact_otoc(system, times, THETA, AXIS, method="dense")
    typical = exact_otoc.exact_otoc(
        system, times, THETA, AXIS, method="typicality", n_states=30, seed=2026
    )
    np.testing.assert_allclose(typical, dense, atol=0.02)


def test_unknown_method():
    """An unsupported method name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown method"):
        exact_otoc.exact_otoc(toluene_9q.toluene_9q(), [DT], THETA, AXIS, method="mps")
    with pytest.raises(ValueError, match="at least one random state"):
        exact_otoc.exact_otoc(toluene_9q.toluene_9q(), [DT], THETA, AXIS, n_states=0)


def _random_spin_system(n, dq_phase, seed):
    rng = np.random.default_rng(seed)
    dq, zz = (np.triu(rng.normal(size=(n, n)), 1) for _ in range(2))
    return spin_system.SpinSystem(
        labels=tuple(f"s{i}" for i in range(n)),
        measurement=0,
        butterfly=(n - 2, n - 1),
        dq=dq + dq.T,
        zz=zz + zz.T,
        dq_phase=dq_phase,
    )


def _on_spins(op, spins, n):
    """Matrix of a single-spin operator on each spin in `spins` (spin 0 is the first factor)."""
    matrix = np.ones((1, 1))
    for spin in range(n):
        matrix = np.kron(matrix, op if spin in spins else np.eye(2))
    return matrix


@pytest.mark.parametrize("case", ["random, dq_phase 0", "random, dq_phase pi/2", "toluene"])
def test_exact_otoc_matches_the_dense_operators_of_nmrotoc(case):
    """exact_otoc gives the numbers of calculate_true_unitary and calculate_otoc_exact of
    nmrotoc.math.operators for the Hamiltonian of to_experiment."""
    pytest.importorskip("openfermion")
    import nmrotoc.math.operators as operators  # needs openfermion

    # The OTOC of the molecule stays the same when hom or het changes sign (its measurement spin
    # has only ZZ couplings), so the random systems, in which every pair has both couplings, are
    # the cases that pin down the convention.
    if case == "toluene":
        system = toluene_9q.toluene_9q(only_c_h1=True)
        times, theta, axis = np.array([1, 3, 5]) * DT, THETA, AXIS
    else:
        system = _random_spin_system(5, 0.0 if case.endswith(" 0") else np.pi / 2, seed=1)
        times, theta, axis = np.array([0.0, 0.4, 1.1, 2.0]), 1.3, (0.3, -1.0, 0.5)
    n = system.n_spins
    experiment = spin_system.to_experiment(system)
    hamiltonian = np.asarray(
        operators.construct_dq_hamiltonian_matrix(
            experiment.homogeneous_coupling_mat,
            experiment.heterogeneous_coupling_mat,
            xyyx_flag=experiment.xyyx_flag,
        )
    )
    butterfly = _on_spins(spin_system.rotation_matrix(theta, axis), experiment.bfly_ids, n)
    measurement = _on_spins(np.array([[0, 1], [1, 0]]), [experiment.msmt_id], n)
    theirs = [
        operators.calculate_otoc_exact(
            operators.calculate_true_unitary(hamiltonian, t), butterfly, measurement, n
        )
        for t in times
    ]
    ours = exact_otoc.exact_otoc(system, times, theta, axis, method="dense")
    np.testing.assert_allclose(ours, theirs, atol=1e-10)
    assert np.ptp(ours) > 0.05  # the OTOC moves, so the agreement is not the trivial value 1

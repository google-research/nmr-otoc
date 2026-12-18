# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import numpy as np
import pytest

import nmr_otoc_hardware.molecules as molecules
import nmr_otoc_hardware.reference as reference

# ------ Tests for reference.py ------
# Regression values for toluene, the physical identities C(0) = 1, Loschmidt echo = 1 and
# theta -> -theta invariance, and the agreement of the random-state method with the exact
# trace.

DT = molecules.TOLUENE_TROTTER_STEP_S
THETA = molecules.TOLUENE_BUTTERFLY_ANGLE
AXIS = molecules.BUTTERFLY_AXIS


def test_toluene_exact_regression():
    """Regression for the exact 9Q OTOC at the first six NMR time points."""
    times = np.arange(1, 7) * DT
    expected = {
        False: [0.9796, 0.7590, 0.4866, 0.5512, 0.6203, 0.5927],
        True: [0.9799, 0.7612, 0.4862, 0.5525, 0.6347, 0.6109],
    }
    for only_c_h1, values in expected.items():
        actual = reference.exact_otoc(molecules.toluene_9q(only_c_h1), times, THETA, AXIS)
        np.testing.assert_allclose(actual, values, atol=1e-4)


def test_otoc_is_one_at_t0():
    """The butterfly commutes with X on the 13C, so C(0) = 1 for any angle."""
    for theta in (0.3, THETA, np.pi):
        assert reference.exact_otoc(molecules.toluene_9q(), [0.0], theta, AXIS)[0] == pytest.approx(1.0)


def test_noiseless_loschmidt_echo_is_one():
    times = np.arange(1, 7) * DT
    np.testing.assert_allclose(reference.exact_otoc(molecules.toluene_9q(), times, 0.0, AXIS), 1.0)


def test_butterfly_direction_does_not_matter():
    """Tr[X W^dag X W] = Tr[X W X W^dag], so theta and -theta give the same OTOC."""
    times = np.arange(1, 5) * DT
    system = molecules.toluene_9q()
    np.testing.assert_allclose(
        reference.exact_otoc(system, times, THETA, AXIS),
        reference.exact_otoc(system, times, -THETA, AXIS),
        atol=1e-12,
    )


def test_typicality_matches_dense():
    """The random-state estimator (used for 15Q) agrees with the exact trace at 9Q."""
    times = np.array([2, 4]) * DT
    system = molecules.toluene_9q()
    dense = reference.exact_otoc(system, times, THETA, AXIS, method="dense")
    typical = reference.exact_otoc(system, times, THETA, AXIS, method="typicality", n_states=30, seed=2026)
    np.testing.assert_allclose(typical, dense, atol=0.02)


def test_unknown_method():
    """An unsupported method name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown method"):
        reference.exact_otoc(molecules.toluene_9q(), [DT], THETA, AXIS, method="mps")
    with pytest.raises(ValueError, match="at least one random state"):
        reference.exact_otoc(molecules.toluene_9q(), [DT], THETA, AXIS, n_states=0)

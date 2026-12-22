# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import numpy as np
import pytest

import nmrotoc.chem.dmbp as dmbp
import nmrotoc.chem.spin_system as spin_system
import nmrotoc.math.exact_otoc as exact_otoc


def _protons(system):
    c = system.index("C")
    return c, [i for i in range(system.n_spins) if i != c]


def test_dmbp_symmetry_expansion_covers_all_pairs():
    """28 unique couplings (Fig. S30) fill all 105 pairs of the 15 spins exactly once."""
    unique = {**dmbp.DMBP_TABLE_IV_DIPOLAR_HZ, **dmbp.DMBP_MISSING_DIPOLAR_HZ}
    assert len(unique) == 28
    full = dmbp.expand_by_symmetry(unique, dmbp.DMBP_LABELS, dmbp.DMBP_SYMMETRIES)
    assert len(full) == 15 * 14 // 2


def test_dmbp_equivalent_pairs():
    """Ring flips and methyl rotations map equivalent pairs onto the same Table IV value."""
    system = dmbp.dmbp_15q()
    c = system.index("C")

    def d(a, b):
        return system.dq[system.index(a), system.index(b)]

    assert (
        d("H1", "H6")
        == d("H5", "H8")
        == d("H1", "H8")
        == d("H5", "H6")
        == pytest.approx(-844.83 / 2)
    )
    assert d("H1", "H4") == d("H5", "H2")
    assert d("H9", "H10") == d("H12", "H14")
    assert d("H9", "H12") == d("H11", "H13")
    assert d("H6", "H9") == d("H8", "H13")
    assert system.zz[c, system.index("H9")] == system.zz[c, system.index("H14")]


def test_expand_by_symmetry_rejects_overlapping_classes():
    """Two input values for the same class of equivalent pairs raise ValueError."""
    unique = {("H1", "H6"): 1.0, ("H5", "H8"): 2.0}
    with pytest.raises(ValueError, match="assigned twice"):
        dmbp.expand_by_symmetry(unique, dmbp.DMBP_LABELS, dmbp.DMBP_SYMMETRIES)
    for pair in (("H1", "H1"), ("H1", "H99")):  # the same spin twice, an unknown spin
        with pytest.raises(ValueError, match="Invalid spin pair"):
            dmbp.expand_by_symmetry({pair: 1.0}, dmbp.DMBP_LABELS, dmbp.DMBP_SYMMETRIES)


def test_expand_by_symmetry_rejects_generators_that_are_not_permutations():
    """A generator has to map its indices one-to-one onto themselves, within the spins."""
    unique = {("H1", "H6"): 1.0}
    not_permutations = (
        {1: 5},  # 5 is not mapped back
        {9: 10, 10: 11, 11: 10},  # 10 is reached twice, 9 never
        {1: 15, 15: 1},  # index outside the 15 spins
    )
    for generator in not_permutations:
        with pytest.raises(ValueError, match="permutation of spin indices"):
            dmbp.expand_by_symmetry(unique, dmbp.DMBP_LABELS, [generator])
    assert dmbp.expand_by_symmetry(unique, dmbp.DMBP_LABELS, [{1: 5, 5: 1}]) == {
        ("H1", "H6"): 1.0,
        ("H5", "H6"): 1.0,
    }


def test_dmbp_structure():
    """TARDIS-1: ZZ = (pi/3) D_Ci, double-quantum = D_ij / 2 with phase pi/2, six methyl butterfly spins."""
    system = dmbp.dmbp_15q()
    c, protons = _protons(system)
    assert system.n_spins == 15
    assert system.dq_phase == pytest.approx(np.pi / 2)
    assert system.zz[c, system.index("H1")] == pytest.approx(np.pi / 3 * 237.27)
    assert system.dq[system.index("H1"), system.index("H2")] == pytest.approx(-2753.91 / 2)
    assert np.all(system.dq[c, :] == 0)
    assert np.all(system.zz[np.ix_(protons, protons)] == 0)
    assert [system.labels[i] for i in system.butterfly] == [f"H{i}" for i in range(9, 15)]


def test_dmbp_exact_otoc():
    """15Q reference via random states: Loschmidt echo is 1, and C(2 ms) is near Fig. 4c (about 0.5)."""
    system = dmbp.dmbp_15q()
    loschmidt = exact_otoc.exact_otoc(system, [1e-3], 0.0, n_states=1, seed=1)
    assert loschmidt[0] == pytest.approx(1.0, abs=1e-6)
    otoc = exact_otoc.exact_otoc(
        system, [2e-3], dmbp.DMBP_BUTTERFLY_ANGLE, spin_system.BUTTERFLY_AXIS, n_states=2, seed=2026
    )
    assert otoc[0] == pytest.approx(0.50, abs=0.05)

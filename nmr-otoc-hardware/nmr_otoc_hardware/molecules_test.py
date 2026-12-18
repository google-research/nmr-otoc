# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import itertools

import numpy as np
import pytest

import nmr_otoc_hardware.molecules as molecules
import nmr_otoc_hardware.reference as reference

# ------ Tests for molecules.py ------
# Toluene: the check value against the paper (2.04 rad), completeness of Table III and the
# TARDIS-2 structure. DMBP: the symmetry expansion of Table IV (28 classes, 105 pairs),
# equivalent pairs, the TARDIS-1 structure and the 15-qubit exact OTOC.


def _protons(system):
    c = system.index("C")
    return c, [i for i in range(system.n_spins) if i != c]


def test_toluene_c_h1_conditional_phase_matches_paper():
    """4 |z_C,H1| dt = 2.037 rad with dt = 378 us (one TARDIS-2 cycle); SI VIII.E quotes 2.04 rad."""
    system = molecules.toluene_9q()
    z = system.zz[system.index("C"), system.index("H1")]
    phase = 4 * abs(z) * molecules.TOLUENE_TROTTER_STEP_S
    assert phase == pytest.approx(2.0372, abs=1e-4)
    assert phase == pytest.approx(2.04, abs=0.005)


def test_toluene_table_iii_is_complete():
    """All 28 H-H and 8 C-H dipolar couplings of SI Table III are present."""
    pairs = {frozenset(p) for p in molecules.TOLUENE_TABLE_III_DIPOLAR_HZ}
    protons = [f"H{i}" for i in range(1, 9)]
    expected = {frozenset(p) for p in itertools.combinations(protons, 2)}
    expected |= {frozenset(("C", h)) for h in protons}
    assert pairs == expected


def test_toluene_structure():
    """TARDIS-2 gives no homonuclear ZZ and no heteronuclear double-quantum terms."""
    system = molecules.toluene_9q()
    c, protons = _protons(system)
    assert np.all(system.dq[c, :] == 0)
    assert np.all(system.zz[np.ix_(protons, protons)] == 0)
    assert system.dq_phase == 0.0
    assert [system.labels[i] for i in system.butterfly] == ["H6", "H7", "H8"]


def test_butterfly_angles():
    """Eq. (S33) with the methyl offsets of SI Tables III (toluene) and I (DMBP)."""
    assert molecules.TOLUENE_BUTTERFLY_ANGLE == pytest.approx(3.5282, abs=1e-4)
    assert molecules.DMBP_BUTTERFLY_ANGLE == pytest.approx(3.3434, abs=1e-4)


def test_dmbp_symmetry_expansion_covers_all_pairs():
    """28 unique couplings (Fig. S30) fill all 105 pairs of the 15 spins exactly once."""
    unique = {**molecules.DMBP_TABLE_IV_DIPOLAR_HZ, **molecules.DMBP_MISSING_DIPOLAR_HZ}
    assert len(unique) == 28
    full = molecules.expand_by_symmetry(unique, molecules.DMBP_LABELS, molecules.DMBP_SYMMETRIES)
    assert len(full) == 15 * 14 // 2


def test_dmbp_equivalent_pairs():
    """Ring flips and methyl rotations map equivalent pairs onto the same Table IV value."""
    system = molecules.dmbp_15q()
    c = system.index("C")

    def d(a, b):
        return system.dq[system.index(a), system.index(b)]

    assert d("H1", "H6") == d("H5", "H8") == d("H1", "H8") == d("H5", "H6") == pytest.approx(-844.83 / 2)
    assert d("H1", "H4") == d("H5", "H2")
    assert d("H9", "H10") == d("H12", "H14")
    assert d("H9", "H12") == d("H11", "H13")
    assert d("H6", "H9") == d("H8", "H13")
    assert system.zz[c, system.index("H9")] == system.zz[c, system.index("H14")]


def test_expand_by_symmetry_rejects_overlapping_classes():
    """Two input values for the same class of equivalent pairs raise ValueError."""
    unique = {("H1", "H6"): 1.0, ("H5", "H8"): 2.0}
    with pytest.raises(ValueError, match="assigned twice"):
        molecules.expand_by_symmetry(unique, molecules.DMBP_LABELS, molecules.DMBP_SYMMETRIES)
    for pair in (("H1", "H1"), ("H1", "H99")):  # the same spin twice, an unknown spin
        with pytest.raises(ValueError, match="Invalid spin pair"):
            molecules.expand_by_symmetry({pair: 1.0}, molecules.DMBP_LABELS, molecules.DMBP_SYMMETRIES)


def test_dmbp_structure():
    """TARDIS-1: ZZ = (pi/3) D_Ci, double-quantum = D_ij / 2 with phase pi/2, six methyl butterfly spins."""
    system = molecules.dmbp_15q()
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
    system = molecules.dmbp_15q()
    loschmidt = reference.exact_otoc(system, [1e-3], 0.0, n_states=1, seed=1)
    assert loschmidt[0] == pytest.approx(1.0, abs=1e-6)
    otoc = reference.exact_otoc(
        system, [2e-3], molecules.DMBP_BUTTERFLY_ANGLE, molecules.BUTTERFLY_AXIS, n_states=2, seed=2026
    )
    assert otoc[0] == pytest.approx(0.50, abs=0.05)

# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import itertools

import numpy as np
import pytest

import nmrotoc.chem.toluene_9q as toluene_9q


def _protons(system):
    c = system.index("C")
    return c, [i for i in range(system.n_spins) if i != c]


def test_toluene_c_h1_conditional_phase_matches_paper():
    """4 |z_C,H1| dt = 2.037 rad with dt = 378 us (one TARDIS-2 cycle); SI VIII.E quotes 2.04 rad."""
    system = toluene_9q.toluene_9q()
    z = system.zz[system.index("C"), system.index("H1")]
    phase = 4 * abs(z) * toluene_9q.TOLUENE_TROTTER_STEP_S
    assert phase == pytest.approx(2.0372, abs=1e-4)
    assert phase == pytest.approx(2.04, abs=0.005)


def test_toluene_table_iii_is_complete():
    """All 28 H-H and 8 C-H dipolar couplings of SI Table III are present."""
    pairs = {frozenset(p) for p in toluene_9q.TOLUENE_TABLE_III_DIPOLAR_HZ}
    protons = [f"H{i}" for i in range(1, 9)]
    expected = {frozenset(p) for p in itertools.combinations(protons, 2)}
    expected |= {frozenset(("C", h)) for h in protons}
    assert pairs == expected


def test_toluene_structure():
    """TARDIS-2 gives no homonuclear ZZ and no heteronuclear double-quantum terms."""
    system = toluene_9q.toluene_9q()
    c, protons = _protons(system)
    assert np.all(system.dq[c, :] == 0)
    assert np.all(system.zz[np.ix_(protons, protons)] == 0)
    assert system.dq_phase == 0.0
    assert [system.labels[i] for i in system.butterfly] == ["H6", "H7", "H8"]

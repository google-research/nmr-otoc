# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Molecular NMR coupling parameters from arXiv:2510.19550.

Provides the 9-spin [4-13C]-toluene system (SI Table III, TARDIS-2) and the
15-spin [1-13C]-DMBP system (SI Table IV, TARDIS-1). Spin labels follow Fig. S7,
with "C" (the 13C measurement spin) at index 0 and the methyl protons as the
butterfly spins.
"""

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from nmr_otoc_hardware.spin_system import SpinSystem, from_nmr_couplings

Pair = Tuple[str, str]

TOLUENE_LABELS: Tuple[str, ...] = ("C", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")
TOLUENE_METHYL: Tuple[str, ...] = ("H6", "H7", "H8")

DMBP_LABELS: Tuple[str, ...] = ("C",) + tuple(f"H{i}" for i in range(1, 15))
DMBP_METHYL: Tuple[str, ...] = tuple(f"H{i}" for i in range(9, 15))

# One TARDIS cycle per NMR time point (pi/2 pulse width t_p = 10.5 us, SI III.D).
TOLUENE_TROTTER_STEP_S = 378e-6  # TARDIS-2: 36 t_p
DMBP_TROTTER_STEP_S = 252e-6  # TARDIS-1: 24 t_p

# Effective rotation axis of the BLEW12 butterfly element (SI III.F, Eq. S34).
BUTTERFLY_AXIS: Tuple[float, float, float] = tuple(np.array([0.0, 2.0, 1.0]) / np.sqrt(5))


def butterfly_angle(methyl_offset_hz: float) -> float:
    """Computes the BLEW12 butterfly rotation angle on n.I (Eq. S33).

    Args:
        methyl_offset_hz: Methyl chemical-shift offset from the carrier in Hz.
    """
    eta, l, t_p = 2 * np.sqrt(5) / (3 * np.pi), 2, 10.5e-6
    return abs(eta * 2 * np.pi * methyl_offset_hz * 2 * l * 12 * t_p)


# Butterfly angles of the two molecules: not tabulated, but computed from their methyl offsets in Hz.
TOLUENE_BUTTERFLY_ANGLE = butterfly_angle(-2348.0)  # offset from SI Table III: 3.528 rad = 1.123 pi
DMBP_BUTTERFLY_ANGLE = butterfly_angle(-2225.0)  # offset from SI Table I: 3.343 rad


def _expand(groups: Dict[Tuple[Tuple[str, str], ...], float]) -> Dict[Tuple[str, str], float]:
    return {pair: value for pairs, value in groups.items() for pair in pairs}


def _pairs(spec: str) -> Tuple[Tuple[str, str], ...]:
    """Parses compact pair labels such as '12 13' or 'C1' into spin label pairs."""
    pairs = []
    for token in spec.split():
        if token.startswith("C"):
            pairs.append(("C", f"H{token[1]}"))
        else:
            pairs.append((f"H{token[0]}", f"H{token[1]}"))
    return tuple(pairs)


# [4-13C]-toluene dipolar and scalar couplings in Hz (SI Table III).
TOLUENE_TABLE_III_DIPOLAR_HZ: Dict[Tuple[str, str], float] = _expand({
    _pairs("12 13"): -242.25,
    _pairs("14 15"): -196.73,
    _pairs("16 17 18"): -100.95,
    _pairs("23"): 26.64,
    _pairs("45"): 27.38,
    _pairs("24 35"): -1412.40,
    _pairs("25 34"): -30.53,
    _pairs("26 27 28 36 37 38"): -126.91,
    _pairs("46 47 48 56 57 58"): -405.22,
    _pairs("67 68 78"): 1860.23,
    _pairs("C1"): -4139.45,  # strongest coupling: H1 is bonded to the 13C
    _pairs("C2 C3"): 50.16,
    _pairs("C4 C5"): -77.68,
    _pairs("C6 C7 C8"): -45.33,
})

# Scalar couplings: only the 13C-proton values enter the TARDIS Hamiltonians; the
# proton-proton values are stored for completeness. J_C1 is a fit parameter that
# compensates an imprecise 13C coordinate (SI Table III, footnote b).
TOLUENE_TABLE_III_SCALAR_HZ: Dict[Tuple[str, str], float] = _expand({
    _pairs("C1"): 559.0,
    _pairs("C2 C3"): 1.07,
    _pairs("C4 C5"): 7.54,
    _pairs("C6 C7 C8"): 0.84,
    _pairs("12 13"): 7.48,
    _pairs("14 15"): 1.27,
    _pairs("23"): 1.49,
    _pairs("24 35"): 7.68,
    _pairs("25 34"): 0.62,
    _pairs("45"): 1.97,
})


def toluene_9q(only_c_h1: bool = False) -> SpinSystem:
    """Returns the [4-13C]-toluene spin system in EBBA under TARDIS-2 (SI Table III).

    Args:
        only_c_h1: If True, keeps only the directly bonded 13C-H1 heteronuclear
            coupling (SI VIII.B).
    """
    system = from_nmr_couplings(
        labels=TOLUENE_LABELS,
        measurement="C",
        butterfly=TOLUENE_METHYL,
        dipolar_hz=TOLUENE_TABLE_III_DIPOLAR_HZ,
        scalar_hz=TOLUENE_TABLE_III_SCALAR_HZ,
        sequence="TARDIS-2",
        source="arXiv:2510.19550 SI Table III, TARDIS-2",
    )
    return system.keep_measurement_couplings(["H1"]) if only_c_h1 else system


def _label(index: int) -> str:
    return "C" if index == 0 else f"H{index}"


# [1-13C]-DMBP unique dipolar couplings in Hz (SI Table IV, one MD ensemble).
DMBP_TABLE_IV_DIPOLAR_HZ: Dict[Pair, float] = {
    (_label(a), _label(b)): value for (a, b), value in {
        (0, 1): 237.27, (0, 2): -129.40, (0, 3): -170.46,
        (0, 6): -121.01, (0, 7): -67.43, (0, 9): -38.30,
        (1, 2): -2753.91, (1, 3): -352.21, (1, 4): -21.41, (1, 5): 125.77,
        (1, 6): -844.83, (1, 7): -160.86, (1, 9): -152.64,
        (2, 3): -184.78, (2, 6): -235.79, (2, 9): -66.03,
        (3, 6): -161.29, (3, 7): -52.18, (3, 9): -49.42,
        (6, 7): -357.45, (6, 8): 97.92, (6, 9): -1158.80, (6, 12): -19.38,
        (7, 9): 268.22, (9, 10): 411.47, (9, 12): 38.31,
    }.items()
}

# Two unique elements shown in Fig. S30 and omitted from Table IV. Both values are estimates:
# D(2,4) = D(1,5) (the two proton pairs have the same connecting vector in the rigid ring), and
# D(2,7) is scaled from D(3,7) by the geometric factor (3 cos^2 theta - 1) / r^3 of the two pairs.
DMBP_MISSING_DIPOLAR_HZ: Dict[Pair, float] = {("H2", "H4"): 125.77, ("H2", "H7"): -60.0}

# Ring-flip and methyl-rotation symmetry generators of time-averaged DMBP.
DMBP_SYMMETRIES: Tuple[Dict[int, int], ...] = (
    {1: 5, 5: 1, 2: 4, 4: 2},
    {6: 8, 8: 6, 9: 12, 10: 13, 11: 14, 12: 9, 13: 10, 14: 11},
    {9: 10, 10: 11, 11: 9},
    {12: 13, 13: 14, 14: 12},
)


def expand_by_symmetry(
    unique: Mapping[Pair, float],
    labels: Sequence[str],
    symmetries: Sequence[Mapping[int, int]],
) -> Dict[Pair, float]:
    """Expands unique couplings to all symmetry-equivalent spin pairs.

    Args:
        unique: One coupling per equivalence class.
        labels: Spin labels; symmetries act on their indices.
        symmetries: Permutation generators (unlisted indices stay fixed).

    Returns:
        Dictionary mapping all reached spin pairs to their coupling values.

    Raises:
        ValueError: If a pair names an unknown spin or the same spin twice, or if
            two unique couplings fall into the same orbit.
    """
    index = {label: i for i, label in enumerate(labels)}
    full: Dict[frozenset, float] = {}
    for (a, b), value in unique.items():
        if a not in index or b not in index or a == b:
            raise ValueError(f"Invalid spin pair ({a}, {b}).")
        orbit, frontier = set(), [frozenset((index[a], index[b]))]
        while frontier:
            pair = frontier.pop()
            if pair in orbit:
                continue
            orbit.add(pair)
            frontier.extend(frozenset(g.get(i, i) for i in pair) for g in symmetries)
        for pair in orbit:
            if pair in full:
                raise ValueError(f"Pair {sorted(pair)} is assigned twice; the unique couplings overlap.")
            full[pair] = value
    return {tuple(labels[i] for i in sorted(pair)): value for pair, value in full.items()}


def dmbp_15q() -> SpinSystem:
    """Returns the [1-13C]-DMBP spin system in 5CB under TARDIS-1 (SI Table IV).

    Two unique couplings that Table IV omits, H2-H4 and H2-H7 (shown in Fig. S30), are
    estimates (see DMBP_MISSING_DIPOLAR_HZ).
    Scalar couplings J are set to zero (neglected in SI III.J.2).
    """
    unique = {**DMBP_TABLE_IV_DIPOLAR_HZ, **DMBP_MISSING_DIPOLAR_HZ}
    return from_nmr_couplings(
        labels=DMBP_LABELS,
        measurement="C",
        butterfly=DMBP_METHYL,
        dipolar_hz=expand_by_symmetry(unique, DMBP_LABELS, DMBP_SYMMETRIES),
        sequence="TARDIS-1",
        source="arXiv:2510.19550 SI Table IV (MD ensemble), TARDIS-1",
    )

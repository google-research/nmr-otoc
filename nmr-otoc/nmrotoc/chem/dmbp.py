# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""NMR coupling parameters of [1-13C]-DMBP from arXiv:2510.19550.

Provides the 15-spin [1-13C]-DMBP system (SI Table IV, TARDIS-1). Spin labels follow
Fig. S7, with "C" (the 13C measurement spin) at index 0 and the methyl protons as the
butterfly spins.
"""

from typing import Dict, Mapping, Sequence, Tuple

from nmrotoc.chem.spin_system import Pair, SpinSystem, butterfly_angle, from_nmr_couplings

DMBP_LABELS: Tuple[str, ...] = ("C",) + tuple(f"H{i}" for i in range(1, 15))
DMBP_METHYL: Tuple[str, ...] = tuple(f"H{i}" for i in range(9, 15))

# One TARDIS cycle per NMR time point (pi/2 pulse width t_p = 10.5 us, SI III.D).
DMBP_TROTTER_STEP_S = 252e-6  # TARDIS-1: 24 t_p

# Butterfly angle: not tabulated, but computed from the methyl offset in Hz. The magnitude of the
# angle is stored; butterfly_angle keeps the sign.
DMBP_BUTTERFLY_ANGLE = abs(butterfly_angle(-2225.0))  # SI Table I: 3.343 rad


def _label(index: int) -> str:
    return "C" if index == 0 else f"H{index}"


# [1-13C]-DMBP unique dipolar couplings in Hz (SI Table IV, one MD ensemble).
DMBP_TABLE_IV_DIPOLAR_HZ: Dict[Pair, float] = {
    (_label(a), _label(b)): value
    for (a, b), value in {
        (0, 1): 237.27,
        (0, 2): -129.40,
        (0, 3): -170.46,
        (0, 6): -121.01,
        (0, 7): -67.43,
        (0, 9): -38.30,
        (1, 2): -2753.91,
        (1, 3): -352.21,
        (1, 4): -21.41,
        (1, 5): 125.77,
        (1, 6): -844.83,
        (1, 7): -160.86,
        (1, 9): -152.64,
        (2, 3): -184.78,
        (2, 6): -235.79,
        (2, 9): -66.03,
        (3, 6): -161.29,
        (3, 7): -52.18,
        (3, 9): -49.42,
        (6, 7): -357.45,
        (6, 8): 97.92,
        (6, 9): -1158.80,
        (6, 12): -19.38,
        (7, 9): 268.22,
        (9, 10): 411.47,
        (9, 12): 38.31,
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
        symmetries: Permutation generators (unlisted indices stay fixed). Each maps the
            indices it lists one-to-one onto themselves.

    Returns:
        Dictionary mapping all reached spin pairs to their coupling values.

    Raises:
        ValueError: If a pair names an unknown spin or the same spin twice, if two
            unique couplings fall into the same orbit, or if a generator is not a
            permutation of spin indices.
    """
    index = {label: i for i, label in enumerate(labels)}
    for generator in symmetries:
        # A map that is not one-to-one has no inverse: the pairs it reaches would depend on
        # which pair of a class is listed.
        is_permutation = set(generator.values()) == set(generator)
        if not is_permutation or any(i not in range(len(labels)) for i in generator):
            raise ValueError(
                f"A symmetry generator must be a permutation of spin indices in "
                f"[0, {len(labels)}). Received: {dict(generator)}"
            )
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
                raise ValueError(
                    f"Pair {sorted(pair)} is assigned twice; the unique couplings overlap."
                )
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

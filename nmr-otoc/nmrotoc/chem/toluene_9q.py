# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""NMR coupling parameters of [4-13C]-toluene from arXiv:2510.19550.

Provides the 9-spin [4-13C]-toluene system (SI Table III, TARDIS-2). Spin labels follow
Fig. S7, with "C" (the 13C measurement spin) at index 0 and the methyl protons as the
butterfly spins.
"""

from typing import Dict, Tuple

from nmrotoc.chem.spin_system import SpinSystem, butterfly_angle, from_nmr_couplings

TOLUENE_LABELS: Tuple[str, ...] = ("C", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")
TOLUENE_METHYL: Tuple[str, ...] = ("H6", "H7", "H8")

# One TARDIS cycle per NMR time point (pi/2 pulse width t_p = 10.5 us, SI III.D).
TOLUENE_TROTTER_STEP_S = 378e-6  # TARDIS-2: 36 t_p

# Butterfly angle: not tabulated, but computed from the methyl offset in Hz.
# The magnitude of the angle is stored: the circuits of the tutorial and its hardware run use the
# positive angle. With one offset shared by all butterfly spins the infinite-temperature OTOC is
# the same for both signs, because V(-theta) = V(theta)^dag. To compare gates or states directly
# with the NMR sequence, use butterfly_angle, which keeps the sign.
TOLUENE_BUTTERFLY_ANGLE = abs(butterfly_angle(-2348.0))  # SI Table III: 3.528 rad = 1.123 pi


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
TOLUENE_TABLE_III_DIPOLAR_HZ: Dict[Tuple[str, str], float] = _expand(
    {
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
    }
)

# Scalar couplings: only the 13C-proton values enter the TARDIS Hamiltonians; the
# proton-proton values are stored for completeness. J_C1 is a fit parameter that
# compensates an imprecise 13C coordinate (SI Table III, footnote b).
TOLUENE_TABLE_III_SCALAR_HZ: Dict[Tuple[str, str], float] = _expand(
    {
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
    }
)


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

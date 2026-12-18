# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""NMR-OTOC circuits for simulation and for execution on Google Quantum processors."""

from nmr_otoc_hardware.spin_system import (
    SpinSystem,
    from_nmr_couplings,
    rotation_matrix,
)
from nmr_otoc_hardware.molecules import (
    BUTTERFLY_AXIS,
    DMBP_BUTTERFLY_ANGLE,
    DMBP_TROTTER_STEP_S,
    TOLUENE_BUTTERFLY_ANGLE,
    TOLUENE_TROTTER_STEP_S,
    butterfly_angle,
    dmbp_15q,
    toluene_9q,
)
from nmr_otoc_hardware.reference import exact_otoc
from nmr_otoc_hardware.circuits import (
    CircuitFactory,
    ForwardEvolution,
    alphaevolve_seed_circuit,
    alphaevolve_seed_factory,
    circuit_otoc,
    fsim_target_gateset,
    inverse_keeping_tags,
    light_cone_filter,
    load_circuits,
    separate_single_qubit_moments,
    swap_network_factory,
    swap_network_trotter_circuit,
    to_calibrated_fsim_form,
    two_pulse_fsim_tag,
    two_qubit_gate_inventory,
    with_dynamical_decoupling,
)
from nmr_otoc_hardware.nmr_otoc_experiment import (
    build_otoc_circuit,
    NMROTOCExperiment,
    NMROTOCResults,
)


def __getattr__(name: str):
    if name == "TWO_PULSE_FSIM":  # created on first access, see circuits.two_pulse_fsim_tag
        return two_pulse_fsim_tag()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import cirq
import numpy as np
from typing import List, Type, Union, Optional
import collections
from typing import TYPE_CHECKING, Dict, Iterable, Mapping, Tuple

if TYPE_CHECKING:
    import cirq_google


def fsimgate_to_three_czs(gate, check=False):
    """Converts a cirq.FSimGate to three CZ gates and Cirq.PhasedXZGates"""
    # Pull out parameters
    q0, q1 = gate.qubits
    phi = gate.gate.phi
    theta = gate.gate.theta
    z = phi / 4
    x = theta / 2
    y = theta / 2

    def phxz(x, a, z):
        return cirq.PhasedXZGate(x_exponent=x, axis_phase_exponent=a, z_exponent=z)

    # Implement np.exp(-1j * [x * XX + y * YY + z * ZZ])
    weyl_piece = cirq.Circuit(
        [
            cirq.S(q1),
            cirq.H(q0),
            cirq.CZ(q0, q1),
            cirq.H(q0),
            cirq.Z(q0) ** (z * 2 / np.pi - 0.5),
            cirq.Y(q1) ** (x * 2 / np.pi - 0.5),
            cirq.H(q1),
            cirq.CZ(q0, q1),
            cirq.H(q1),
            cirq.Y(q1) ** (0.5 - y * 2 / np.pi),
            cirq.H(q0),
            cirq.CZ(q0, q1),
            cirq.H(q0),
            cirq.S(q0) ** -1,
        ]
    )
    # Add single-qubit rotations from phi
    G0R = cirq.rz(-phi / 2).on(q0)
    G1R = cirq.rz(-phi / 2).on(q1)

    # Compile and compress
    full_gate = cirq.Circuit([weyl_piece, G0R, G1R])
    full_gate = cirq.align_right(cirq.merge_single_qubit_gates_to_phxz(full_gate))

    # Test if needed
    if check:
        full_unitary = full_gate.unitary([q0, q1])
        target_full_unitary = cirq.Circuit([gate]).unitary([q0, q1])
        assert (
            np.abs(np.trace(full_unitary.conj().T @ target_full_unitary)) - 4
        ) < 1e-6
    return full_gate


def get_moment_type(moment: cirq.Moment):
    """Determines if a moment is a single qubit or two qubit moment"""
    test_set = set([len(gate.qubits) for gate in moment])
    if len(test_set) != 1:
        print(moment)
        raise ValueError("Circuit not in correct form")
    (moment_type,) = test_set
    return moment_type


def circuit_to_cz_gates(circuit):
    """Converts a circuit consisting of FSimGates and single qubit rotations to CZs"""
    new_circuit = cirq.Circuit()
    for moment in circuit:
        moment_type = get_moment_type(moment)
        if moment_type == 1:
            new_circuit = safe_concatenate_circuits(new_circuit, cirq.Circuit(moment))
        else:
            expanded_moment = cirq.Circuit(
                [fsimgate_to_three_czs(gate) for gate in moment]
            )
            expanded_moment = cirq.align_left(
                cirq.merge_single_qubit_gates_to_phxz(expanded_moment)
            )
            new_circuit = safe_concatenate_circuits(new_circuit, expanded_moment)
    return new_circuit


def phxz_to_pi2_rotation_only(gate):
    """Converts a single phxz gate into two phxz gates with pi/2 angles only"""
    (q,) = gate.qubits
    x = gate.gate.x_exponent
    z = gate.gate.z_exponent
    a = gate.gate.axis_phase_exponent
    g1 = cirq.PhasedXZGate(
        x_exponent=-0.5, z_exponent=x, axis_phase_exponent=a + 0.5
    ).on(q)
    g2 = cirq.PhasedXZGate(
        x_exponent=0.5, z_exponent=z, axis_phase_exponent=a + 0.5
    ).on(q)
    return g1, g2


def convert_rotations_in_circuit_to_pi2_only(circuit, x_exponents=None, tol=1e-3):
    """Converts single-qubit rotations in a circuit to pi/2 MW rotations only"""

    # Default set of rotations is just pi and pi/2
    if x_exponents is None:
        x_exponents = [0, 0.5, 1, 1.5, 2]

    # Iterate over moments
    new_circuit = cirq.Circuit()
    for moment in circuit:

        # Determine if moment is 1Q or 2Q
        moment_type = get_moment_type(moment)

        # No change needed for 2Q gates
        if moment_type == 2:
            new_circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
            continue

        # Make new moments
        m1 = []
        m2 = []
        for gate in moment:
            # Don't change gate if it's not needed
            if min([abs((gate.gate.x_exponent % 2) - y) for y in x_exponents]) < tol:
                m1.append(gate)
            else:
                g1, g2 = phxz_to_pi2_rotation_only(gate)
                m1.append(g1)
                m2.append(g2)

        new_circuit.append(m1, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
        # Don't insert moment if we haven't changed any gates.
        if len(m2) > 0:
            new_circuit.append(m2, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
    return new_circuit


def _round_to_nearest(
    value: Union[float, complex], rounding_error: float
) -> Union[float, complex]:
    """Rounds a value to the nearest multiple of rounding_error.

    Note: behaviour near intervals of rounding_error / 2 is undefined
    due to floating point error (i.e. we may round up or down).
    """
    if (
        not isinstance(value, float)
        and not isinstance(value, complex)
        and not (value.is_number)
    ):
        return value
    if rounding_error <= 0:
        raise ValueError("rounding_error must be positive.")
    if isinstance(value, complex):
        # Round real and imaginary parts separately
        real_part = np.round(value.real / rounding_error) * rounding_error
        imag_part = np.round(value.imag / rounding_error) * rounding_error
        # Handle potential -0.0 cases from rounding near zero
        if abs(real_part) < rounding_error / 2:
            real_part = 0.0
        if abs(imag_part) < rounding_error / 2:
            imag_part = 0.0
        return complex(real_part, imag_part)
    else:
        # Handle potential -0.0 cases from rounding near zero
        rounded_val = np.round(value / rounding_error) * rounding_error
        return 0.0 if abs(rounded_val) < rounding_error / 2 else rounded_val


def round_circuit_angles_to_error(
    circuit: cirq.Circuit, rounding_error: float, gate_types_to_exclude: Optional[List[type]] = [],
) -> cirq.Circuit:
    """
    Iterates through a Cirq circuit and rounds the angles/exponents
    of known parameterized gates to the nearest multiple of a given error.

    Args:
        circuit: The input cirq.Circuit.
        rounding_error: The interval to round to (e.g., 0.05).
                        Parameters will be rounded to the nearest
                        multiple of this value. Must be positive.

    Returns:
        A new cirq.Circuit with gate parameters rounded.

    Raises:
        ValueError: If rounding_error is not positive.
    """
    if rounding_error <= 0:
        raise ValueError("rounding_error must be positive.")
    
    gate_types_to_exclude = gate_types_to_exclude or []

    new_moments = []
    for moment in circuit:
        new_ops = []
        for op in moment:
            gate = op.gate
            if any([isinstance(gate, gate_type) for gate_type in gate_types_to_exclude]):
                continue
            new_gate = gate  # Default to original gate

            # --- Handle power gates (EigenGates) ---
            pow_gate_types: List[Type[cirq.EigenGate]] = [
                cirq.XPowGate,
                cirq.YPowGate,
                cirq.ZPowGate,
                cirq.HPowGate,
                cirq.CXPowGate,
                cirq.CZPowGate,  # cirq.CNotPowGate is CXPowGate
                cirq.SwapPowGate,
                cirq.ISwapPowGate,
                cirq.XXPowGate,
                cirq.YYPowGate,
                cirq.ZZPowGate,
            ]

            # --- Handle single-qubit rotation gates ---
            if isinstance(gate, (cirq.Rx, cirq.Ry, cirq.Rz)):
                new_angle = _round_to_nearest(gate._rads, rounding_error)
                new_gate = type(gate)(rads=new_angle)

            elif any(isinstance(gate, T) for T in pow_gate_types):
                if hasattr(gate, "exponent") and hasattr(gate, "global_shift"):
                    # Exponent can be complex for some gates, handle appropriately
                    new_exponent = _round_to_nearest(gate.exponent, rounding_error)
                    new_gate = type(gate)(
                        exponent=new_exponent, global_shift=gate.global_shift
                    )

            # --- Handle FSimGate ---
            elif isinstance(gate, cirq.FSimGate):
                new_theta = _round_to_nearest(gate.theta, rounding_error)
                new_phi = _round_to_nearest(gate.phi, rounding_error)
                new_gate = cirq.FSimGate(theta=new_theta, phi=new_phi)

            # --- Handle PhasedXPowGate ---
            elif isinstance(gate, cirq.PhasedXPowGate):
                if (
                    hasattr(gate, "phase_exponent")
                    and hasattr(gate, "exponent")
                    and hasattr(gate, "global_shift")
                ):
                    new_phase_exponent = _round_to_nearest(
                        gate.phase_exponent, rounding_error
                    )
                    new_exponent = _round_to_nearest(gate.exponent, rounding_error)
                    new_gate = cirq.PhasedXPowGate(
                        phase_exponent=new_phase_exponent,
                        exponent=new_exponent,
                        global_shift=gate.global_shift,
                    )

            # --- Handle PhasedXZGate ---
            elif isinstance(gate, cirq.PhasedXZGate):
                new_x_exponent = _round_to_nearest(gate.x_exponent, rounding_error)
                new_z_exponent = _round_to_nearest(gate.z_exponent, rounding_error)
                new_axis_phase_exponent = _round_to_nearest(
                    gate.axis_phase_exponent, rounding_error
                )
                new_gate = cirq.PhasedXZGate(
                    x_exponent=new_x_exponent,
                    z_exponent=new_z_exponent,
                    axis_phase_exponent=new_axis_phase_exponent,
                )

            # --- Handle TwoQubitDiagonalGate ---
            elif isinstance(gate, cirq.TwoQubitDiagonalGate):
                if hasattr(gate, "diag_angles_radians"):
                    new_angles = tuple(
                        _round_to_nearest(a, rounding_error)
                        for a in gate.diag_angles_radians
                    )
                    new_gate = cirq.TwoQubitDiagonalGate(diag_angles_radians=new_angles)

            # --- Add more gate types here if needed ---

            # If the gate was modified, create a new operation
            if new_gate is not gate:
                # Ensure the new gate is valid before creating the operation
                # (e.g., some gates might have constraints on parameters)
                try:
                    # Attempt to create the operation. This might implicitly validate.
                    # For more robust validation, you might need specific checks per gate type.
                    new_op = new_gate.on(*op.qubits)
                    # Optional: Add specific validation if needed, e.g.,
                    # if isinstance(new_gate, MyGateWithConstraints):
                    #     new_gate.validate_parameters()
                    new_ops.append(new_op)
                except ValueError as e:
                    print(
                        f"Warning: Could not create operation for rounded gate {new_gate} "
                        f"on qubits {op.qubits}. Keeping original. Error: {e}"
                    )
                    new_ops.append(
                        op
                    )  # Keep original if rounding leads to invalid gate
            else:
                # Otherwise, keep the original operation
                new_ops.append(op)

        # Add the (potentially modified) operations to the new moment
        if new_ops:
            new_moments.append(cirq.Moment(new_ops))

    return cirq.Circuit(new_moments)


def safe_concatenate_circuits(circuit1, circuit2):
    # Assumes that moments are in alternating 1q and 2q form,
    # outputs a circuit that continues to follow this form
    if len(circuit2) == 0:
        return circuit1[:]
    if len(circuit1) == 0:
        return circuit2[:]
    moment_1r = circuit1[-1]
    moment_2l = circuit2[0]
    test_set_1r = set([len(gate.qubits) for gate in moment_1r])
    test_set_2l = set([len(gate.qubits) for gate in moment_2l])

    if len(test_set_1r) != 1:
        print(moment_1r)
        print(moment_2l)
        raise ValueError("Circuit 1 not in correct form")
    if len(test_set_2l) != 1:
        print(moment_1r)
        print(moment_2l)
        raise ValueError("Circuit 2 not in correct form")
    (gate_type_1r,) = test_set_1r
    (gate_type_2l,) = test_set_2l

    if gate_type_1r == 1 and gate_type_2l == 1:
        new_middle_moment = cirq.Moment()
        for gate_1r in moment_1r:
            if gate_1r.qubits[0] in moment_2l.qubits:
                gate_2l = moment_2l[gate_1r.qubits[0]]
                new_gate = merge_faster(gate_1r, gate_2l)
                if new_gate is not None:
                    new_middle_moment += [new_gate]
            else:
                new_middle_moment += [gate_1r]
        for gate_2l in moment_2l:
            if gate_2l.qubits[0] not in moment_1r.qubits:
                new_middle_moment += [gate_2l]

        circuit = cirq.Circuit()
        for moment in circuit1[:-1]:
            circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
        circuit.append(new_middle_moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
        for moment in circuit2[1:]:
            circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
    else:
        circuit = cirq.Circuit()
        for moment in circuit1:
            circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
        for moment in circuit2:
            circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
    return circuit


def merge_faster(gate1, gate2, tol=1e-6):
    # Merges single qubit gates to a phasedXZ gate. Works faster
    # if the two gates are rz rotations
    if (
        type(gate1.gate) == cirq.PhasedXZGate
        and type(gate2.gate) == cirq.PhasedXZGate
        and abs(gate2.gate.x_exponent) < tol
    ):
        new_gate = cirq.PhasedXZGate(
            axis_phase_exponent=gate1.gate.axis_phase_exponent,
            x_exponent=gate1.gate.x_exponent,
            z_exponent=gate1.gate.z_exponent + gate2.gate.z_exponent,
        )
    else:
        new_unitary = cirq.unitary(gate2.gate) @ cirq.unitary(gate1.gate)
        new_gate = cirq.single_qubit_matrix_to_phxz(new_unitary)
        if new_gate is None:
            return None
    return new_gate.on(gate1.qubits[0])


def check_separated_single_and_two_qubit_layers(
    circuits: List[cirq.Circuit], strict: Optional[bool] = True
):
    """Checks whether a set of circuits satisfy the 1q-2q layer form.

    In the loose 1q-2q layer form, we simply require that each moment in the
    circuit either contains single-qubit or two-qubit gates.

    In the strict 1q-2q layer form, we insist that moments strictly alternate
    (i.e. 1q layer, 2q layer ..., allowing for empty layers.)

    We assume that the last layer contains measurements, and so we ignore it.

    Args:
        circuits [List[cirq.Circuit]]: the circuits to be checked
        strict [bool]: whether to enforce the strict condition above
    """
    for circuit_id, circuit in enumerate(circuits):
        for moment_id, moment in enumerate(circuit[:-1]):
            test_set = set([len(gate.qubits) for gate in moment])
            if len(test_set) > 1:
                raise TypeError(
                    "Circuit: {}, moment: {} is mixed".format(circuit_id, moment_id)
                )
            if strict and (
                len(test_set) == 1 and (next(iter(test_set)) % 2 != (moment_id + 1) % 2)
            ):
                raise TypeError(
                    "Circuit: {}, moment: {} off-position.".format(
                        circuit_id, moment_id
                    )
                )


# Compilation of the circuits of the molecular NMR-OTOC experiment (arXiv:2510.19550) for
# Google Quantum processors with two-pulse fSim gates:
#   - fsim_target_gateset, two_qubit_gate_inventory: hardware compilation for two-pulse fSim
#     gates and the list of gates that need a calibration.
#   - inverse_keeping_tags: U(t)^dag without losing gate tags.
#   - to_calibrated_fsim_form: rewrites the fSim gates into the angle ranges of calibrated
#     two-pulse gates (same unitary, extra single-qubit gates).
#   - separate_single_qubit_moments, with_dynamical_decoupling: single-qubit gates in their
#     own moments, and X / X^-1 pulses on idle qubits.


def two_pulse_fsim_tag() -> "cirq_google.TwoPulseFSimTag":
    """Tag that selects the two-pulse implementation of an fSim gate on Quantum Engine.

    Created on request, not at import: cirq_google has this tag from Cirq 1.7 on, and
    everything else in this module also works with older versions.
    """
    import cirq_google

    return cirq_google.TwoPulseFSimTag()


def __getattr__(name: str):
    if name == "TWO_PULSE_FSIM":  # the tag as a module attribute, created on first access
        return two_pulse_fsim_tag()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def fsim_target_gateset() -> cirq.CZTargetGateset:
    """Target gate set that keeps two-pulse fSim gates and compiles everything else."""
    two_pulse = cirq.GateFamily(cirq.FSimGate, tags_to_accept=[two_pulse_fsim_tag()])
    return cirq.CZTargetGateset(additional_gates=[two_pulse])


def _fsim_angle(angle: float, decimals: int) -> float:
    """Rounded angle in [-pi, pi), the range in which Cirq stores the angles of an fSim gate."""
    value = round(float((angle + np.pi) % (2 * np.pi) - np.pi), decimals)
    if value >= round(
        np.pi, decimals
    ):  # rounding can lift a value just below pi to pi, which is -pi
        value = -value
    return value + 0.0  # 0.0 instead of -0.0


def two_qubit_gate_inventory(
    circuits: Iterable[cirq.Circuit], decimals: int = 6
) -> Dict[Tuple[cirq.Qid, cirq.Qid, float, float], int]:
    """Counts the distinct two-qubit gates (fSim and CZ powers) per qubit pair.

    Angles are reported in fSim notation (theta, phi), rounded to `decimals` and in
    [-pi, pi) as Cirq stores them. A CZ**t gate has theta = 0 and phi = -pi t, so CZ
    and FSim(0, pi) count as the same gate. Both gates are symmetric in their qubits,
    so the pair is reported in sorted order.

    Returns:
        {(q0, q1, theta, phi): number of uses}, sorted by qubit pair and angles.

    Raises:
        ValueError: If a circuit contains another gate on two or more qubits.
    """
    counts: Dict[Tuple[cirq.Qid, cirq.Qid, float, float], int] = collections.Counter()
    for circuit in circuits:
        flat = cirq.unroll_circuit_op(circuit, deep=True, tags_to_check=None)
        for op in flat.all_operations():
            if len(op.qubits) < 2 or cirq.is_measurement(op):
                continue
            if isinstance(op.gate, cirq.FSimGate):
                theta, phi = op.gate.theta, op.gate.phi
            elif isinstance(op.gate, cirq.CZPowGate):
                theta, phi = 0.0, -op.gate.exponent * np.pi
            else:
                raise ValueError(
                    f"Only fSim gates and CZ powers can be counted, received {op.gate!r}."
                )
            counts[
                (*sorted(op.qubits), _fsim_angle(theta, decimals), _fsim_angle(phi, decimals))
            ] += 1
    return dict(sorted(counts.items(), key=lambda item: (str(item[0][:2]), item[0][2:])))


def inverse_keeping_tags(circuit: cirq.AbstractCircuit) -> cirq.Circuit:
    """Returns cirq.inverse(circuit) while preserving operation tags.

    The tags of the gates inside a cirq.CircuitOperation are kept as well: such a
    block is replaced by a block with the inverted circuit and the same
    repetitions, qubit map and tags.
    """

    def inverse(op: cirq.Operation) -> cirq.Operation:
        block = op.untagged
        if not isinstance(block, cirq.CircuitOperation):
            return cirq.inverse(block).with_tags(*op.tags)
        if isinstance(block.repetitions, int) and block.repetitions < 0:
            # The block already stands for an inverse, which Cirq builds without the tags when
            # the block is unrolled. Its inverse is the circuit itself, repeated.
            return block.replace(repetitions=-block.repetitions).with_tags(*op.tags)
        # cirq.inverse(block) would only negate the repetitions (see above).
        inner = inverse_keeping_tags(block.circuit).freeze().with_tags(*block.circuit.tags)
        return block.replace(circuit=inner).with_tags(*op.tags)

    return cirq.Circuit(cirq.Moment(inverse(op) for op in moment) for moment in reversed(circuit))


# Identities used by to_calibrated_fsim_form (Cirq: fSim(theta, phi) puts exp(-i phi) on |11>):
#   fSim(-theta, phi)     = Z_0 fSim(theta, phi) Z_0
#   fSim(pi - theta, phi) = Z_1 fSim(theta, phi) Z_0
#   CPHASE(-a)            = Z_1^(a/pi) X_0 CPHASE(a) X_0
#   CPHASE(a)             = CZ ** (-a / pi)  (untagged; avoids an uncalibrated swap pulse)
_PHI_ATOL = 1e-6  # a conditional phase this close to 0 or pi counts as exactly 0 or pi


def to_calibrated_fsim_form(
    circuit: cirq.Circuit,
    angle_resolution: Optional[float] = None,
    cphase_unit: Optional[float] = None,
    cphase_tolerance: float = 1e-3,
) -> cirq.Circuit:
    """Rewrites fSim gates into the calibrated hardware form.

    Swap-type fSim gates (theta != 0) are rewritten with theta in (0, pi/2] and
    phi in [0, pi], keeping their tags (phi = pi appears as -pi because
    cirq.FSimGate stores angles in [-pi, pi)). CPHASE gates (theta = 0, also after
    the rewriting and the rounding) are emitted as untagged cirq.CZ ** (-phi / pi)
    gates so they use only the conditional-phase pulse and not an uncalibrated
    swap pulse.

    A conditional phase phi within 1e-6 rad of 0 or of pi, on either side, counts
    as exactly 0 or pi: numerical noise must neither turn phi = 0 into a phase
    just below 2 pi nor phi = pi into a phase above pi, which cannot be sent.
    The result has the same unitary as `circuit` up to a global phase (and up to
    this tolerance and the rounding, if requested).

    Args:
        circuit: A flat circuit (no cirq.CircuitOperation) without classically
            controlled operations, whose measurements, if any, are the last
            operation on their qubits. The measurements end up in one final
            moment.
        angle_resolution: If given, theta and phi are rounded to multiples of
            this angle in radians (e.g. 1e-4 * pi to match a discrete
            calibration grid), but never beyond pi/2 and pi.
        cphase_unit: Conditional phase of the calibrated CPHASE in radians. A
            CPHASE with |phi| within `cphase_tolerance` of n * cphase_unit is
            built from n gates with exactly this phase. Without it, every
            CPHASE stays one gate with phase |phi|.
        cphase_tolerance: See cphase_unit.

    Returns:
        The rewritten circuit; single-qubit gates are merged into PhasedXZ.

    Raises:
        ValueError: If a swap-type gate (theta != 0) has phi in (pi, 2 pi),
            which cirq.FSimGate cannot represent with a positive phi; if the
            circuit is not flat, measures a qubit before its last gate or
            contains a classically controlled operation; if angle_resolution
            or cphase_unit is not positive.
    """
    if angle_resolution is not None and angle_resolution <= 0:
        raise ValueError("angle_resolution must be positive.")
    if cphase_unit is not None and cphase_unit <= 0:
        raise ValueError("cphase_unit must be positive.")
    if any(isinstance(op.untagged, cirq.CircuitOperation) for op in circuit.all_operations()):
        raise ValueError("The circuit must be flat: unroll its cirq.CircuitOperation blocks first.")
    if not circuit.are_all_measurements_terminal():
        raise ValueError("Measurements must be the last operation on their qubits.")
    if any(cirq.control_keys(op) for op in circuit.all_operations()):
        # The measurements move into one final moment, behind every operation they control.
        raise ValueError("Classically controlled operations are not supported.")

    def rounded(angle: float, largest: float) -> float:
        if angle_resolution is None:
            return angle
        return min(round(angle / angle_resolution) * angle_resolution, largest)

    def cphase_ops(q0: cirq.Qid, q1: cirq.Qid, phi: float) -> List[cirq.Operation]:
        """CPHASE(phi) as untagged CZ ** (-a / pi) gates with a > 0: no swap pulse."""
        if phi == 0:
            return []  # no conditional phase
        negative = phi > np.pi
        a = 2 * np.pi - phi if negative else phi
        n, unit = 1, rounded(a, np.pi)
        if cphase_unit is not None:
            multiple = max(1, int(round(a / cphase_unit)))
            if abs(a - multiple * cphase_unit) < cphase_tolerance * multiple:
                n, unit = multiple, cphase_unit
        if unit < 1e-9:
            return []  # rounded away
        ops = [(cirq.CZ ** (-unit / np.pi)).on(q0, q1) for _ in range(n)]
        if negative:
            ops = [cirq.X(q0), *ops, cirq.X(q0), cirq.ZPowGate(exponent=n * unit / np.pi).on(q1)]
        return ops

    def calibrated_ops(op: cirq.Operation) -> List[cirq.Operation]:
        q0, q1 = op.qubits
        theta = float(np.arctan2(np.sin(op.gate.theta), np.cos(op.gate.theta)))  # into (-pi, pi]
        phi = float(op.gate.phi % (2 * np.pi))  # into [0, 2 pi)
        if min(phi, 2 * np.pi - phi) < _PHI_ATOL:
            phi = 0.0  # numerically zero, from above or from below
        elif abs(phi - np.pi) < _PHI_ATOL:
            phi = np.pi
        before, after = [], []
        if theta < 0:  # fSim(-theta) = Z_0 fSim(theta) Z_0
            theta = -theta
            before.append(cirq.Z(q0))
            after.append(cirq.Z(q0))
        if theta > np.pi / 2:  # fSim(theta) = Z_1 fSim(pi - theta) Z_0
            theta = np.pi - theta
            before.append(cirq.Z(q0))
            after.append(cirq.Z(q1))
        theta = rounded(theta, np.pi / 2)
        if theta < 1e-9:  # a CPHASE, possibly only after the two steps above
            return [*before, *cphase_ops(q0, q1, phi), *after]
        if phi > np.pi:
            raise ValueError(f"A swap-type fSim gate with phi > pi is not supported: {op}")
        phi = rounded(phi, np.pi)
        # Exactly pi, which Cirq stores as -pi.
        phi_sent = np.pi if abs(phi - np.pi) < _PHI_ATOL else phi
        return [
            *before,
            cirq.FSimGate(theta=theta, phi=phi_sent).on(q0, q1).with_tags(*op.tags),
            *after,
        ]

    ops: List[cirq.Operation] = []
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.FSimGate):
            ops.extend(calibrated_ops(op))
        else:
            ops.append(op)
    measurements = [op for op in ops if cirq.is_measurement(op)]
    body = cirq.merge_single_qubit_gates_to_phxz(
        cirq.Circuit(op for op in ops if not cirq.is_measurement(op))
    )
    body = cirq.drop_empty_moments(
        cirq.align_left(cirq.drop_negligible_operations(body, atol=1e-9))
    )
    return cirq.Circuit(body, cirq.Moment(measurements) if measurements else [])


def with_dynamical_decoupling(
    circuit: cirq.Circuit, spacing: Optional[Mapping[cirq.Qid, int]] = None
) -> cirq.Circuit:
    """Adds dynamical decoupling on idle qubits: X and X^-1 alternately.

    The pulses go only into moments without two-qubit gates and without
    measurements, so no pulse is played during a two-qubit gate or a readout.
    Between two operations of a qubit the pulses come in pairs of X and X^-1, so
    every gate of the circuit (with its tags) and the unitary stay unchanged.
    Apply it last, e.g. after to_calibrated_fsim_form. In the swap network the
    measurement qubit idles in most moments (64 of 70 for one Trotter step).

    A pulse in every single-qubit moment is not always the best choice for
    every qubit: phase errors that the gates of neighbouring qubits cause at
    the same rate then add up instead of cancelling. `spacing` sets a lower
    pulse rate for single qubits.

    Args:
        circuit: A flat circuit (no cirq.CircuitOperation).
        spacing: Optional {qubit: n}. Between two of its operations such a
            qubit gets a pulse only in every n-th single-qubit moment, every
            other qubit in each one, and always an even number of pulses.
            Every idle period then starts with X. Without `spacing` the pulse
            rate is the same as with {}, but X and X^-1 alternate along the
            whole circuit as in cirq.add_dynamical_decoupling with the schema
            "X_XINV", counting a free moment that stays without a pulse (the
            last of an odd number), so an idle period can also start with X^-1.

    Returns:
        The circuit with the decoupling pulses, without empty moments.
    """
    continued = spacing is None  # the order of X and X^-1, see above
    spacing = {} if spacing is None else spacing
    if any(n < 1 for n in spacing.values()):
        raise ValueError("spacing must be a positive number of single-qubit moments.")
    moments = [list(moment) for moment in circuit]
    single = [
        not any(len(op.qubits) > 1 or cirq.is_measurement(op) for op in moment)
        for moment in circuit
    ]
    for qubit in sorted(circuit.all_qubits()):
        busy = [k for k, moment in enumerate(circuit) if moment.operation_at(qubit) is not None]
        n = spacing.get(qubit, 1)
        used = 0  # free moments of this qubit so far, with and without a pulse
        for start, end in zip(busy[:-1], busy[1:]):
            slots = [k for k in range(start + 1, end) if single[k]][n - 1 :: n]
            first = used % 2 if continued else 0
            # X X^-1 pairs: together the identity.
            for index, k in enumerate(slots[: len(slots) - len(slots) % 2]):
                pulse = cirq.X if (first + index) % 2 == 0 else cirq.X**-1
                moments[k].append(pulse.on(qubit))
            used += len(slots)
    return cirq.drop_empty_moments(cirq.Circuit(cirq.Moment(ops) for ops in moments))


def separate_single_qubit_moments(circuit: cirq.Circuit) -> cirq.Circuit:
    """Moves single-qubit gates out of the moments that hold two-qubit gates.

    After compilation a single-qubit gate can share a moment with two-qubit
    gates on other qubits. Two-qubit gates are usually calibrated as layers of
    two-qubit gates alone, so this function keeps the two kinds of moments
    apart: every moment with two-qubit gates stays exactly as it is (the same
    gates run in parallel as before), and the single-qubit gates of such a
    moment go into a moment of their own in front of it. Neighbouring
    single-qubit moments are merged into PhasedXZ gates. The unitary of the
    circuit does not change. Apply it after to_calibrated_fsim_form and before
    with_dynamical_decoupling.

    Args:
        circuit: A flat circuit (no cirq.CircuitOperation).

    Returns:
        The circuit in which no moment mixes single-qubit gates with other
        operations.
    """

    def is_single(op: cirq.Operation) -> bool:
        return len(op.qubits) == 1 and cirq.has_unitary(op)

    moments = []
    for moment in circuit:
        single = [op for op in moment if is_single(op)]
        other = [op for op in moment if not is_single(op)]
        if single:
            moments.append(cirq.Moment(single))
        if other:
            moments.append(cirq.Moment(other))
    merged = cirq.merge_single_qubit_moments_to_phxz(cirq.Circuit(moments))
    return cirq.drop_empty_moments(cirq.drop_negligible_operations(merged, atol=1e-9))

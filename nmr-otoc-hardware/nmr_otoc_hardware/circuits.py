# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Quantum circuits for the molecular NMR-OTOC simulation.

Builds the Trotterized forward evolution U(t) of a SpinSystem on a linear chain
of qubits, following the quantum simulation of:
    "Quantum computation of molecular geometry via many-body nuclear spin
    echoes", arXiv:2510.19550 (2025).

Main components:
    - ForwardEvolution, CircuitFactory: U(t) plus the spin-to-qubit mapping
      after U(t), which the butterfly needs.
    - swap_network_trotter_circuit: 9Q toluene circuit (SI VIII.B-E) with the
      gate sets "matrix" (exact unitaries), "fsim" (composite fSim, SI VIII.D,
      tagged for the two-pulse implementation on Quantum Engine) and "cz" (CZ
      decomposition for CZ-based devices).
    - fsim_target_gateset, two_qubit_gate_inventory: hardware compilation for
      two-pulse fSim gates and the list of gates that need a calibration.
    - inverse_keeping_tags: U(t)^dag without losing gate tags.
    - to_calibrated_fsim_form: rewrites the fSim gates into the angle ranges
      of calibrated two-pulse gates (same unitary, extra single-qubit gates).
    - with_dynamical_decoupling: X / X^-1 pulses on idle qubits.
    - alphaevolve_seed_circuit: 15Q CZ circuit of the kind AlphaEvolve started
      from (Methods): a first-order Trotter swap network.
    - light_cone_filter: exact double-sided light-cone pruning.
    - circuit_otoc: noiseless OTOC of a circuit, to measure the Trotter error
      against the exact reference.
    - load_circuits: pre-built circuits from Cirq JSON or OpenQASM files.
"""

import collections
import dataclasses
import pathlib
from typing import Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

import cirq
import cirq_google
import numpy as np
import scipy.linalg

from nmr_otoc_hardware.spin_system import SpinSystem, rotation_matrix

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_SWAP = cirq.unitary(cirq.SWAP)

GateSet = Literal["matrix", "fsim", "cz"]


@dataclasses.dataclass(frozen=True)
class ForwardEvolution:
    """Circuit for U(t) and the qubit that holds each spin after it.

    Attributes:
        circuit: The forward evolution U(t).
        final_qubits: final_qubits[spin] is the qubit holding that spin after U(t).
            Before U(t), spin i is on qubits[i].
    """

    circuit: cirq.Circuit
    final_qubits: Tuple[cirq.Qid, ...]


CircuitFactory = Callable[[SpinSystem, Sequence[cirq.Qid], float], ForwardEvolution]


def dq_swap_unitary(c: float, dq_phase: float, dt: float, zz: float = 0.0) -> np.ndarray:
    """SWAP @ exp(-i dt [c (cos a (XX - YY) + sin a (XY + YX)) + zz ZZ]) with a = dq_phase."""
    dq_term = np.cos(dq_phase) * (np.kron(_X, _X) - np.kron(_Y, _Y))
    dq_term = dq_term + np.sin(dq_phase) * (np.kron(_X, _Y) + np.kron(_Y, _X))
    generator = c * dq_term + zz * np.kron(_Z, _Z)
    return _SWAP @ scipy.linalg.expm(-1j * dt * generator)


def zz_unitary(z: float, dt: float) -> np.ndarray:
    """exp(-i dt z ZZ), diagonal."""
    return np.diag(np.exp(-1j * dt * z * np.array([1, -1, -1, 1])))


def two_pulse_fsim_tag() -> "cirq_google.TwoPulseFSimTag":
    """Tag that selects the two-pulse implementation of an fSim gate on Quantum Engine.

    Created on request, not at import: cirq_google has this tag from Cirq 1.7 on, and
    everything else in this module also works with older versions.
    """
    return cirq_google.TwoPulseFSimTag()


def __getattr__(name: str):
    if name == "TWO_PULSE_FSIM":  # the tag as a module attribute, created on first access
        return two_pulse_fsim_tag()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _dq_swap_ops(q0: cirq.Qid, q1: cirq.Qid, c: float, dq_phase: float, dt: float,
                 gate_set: GateSet) -> List[cirq.Operation]:
    if gate_set == "matrix":
        return [cirq.MatrixGate(dq_swap_unitary(c, dq_phase, dt), name="DQ+SWAP").on(q0, q1)]
    if gate_set == "cz":
        return list(cirq.two_qubit_matrix_to_cz_operations(
            q0, q1, dq_swap_unitary(c, dq_phase, dt), allow_partial_czs=False))
    fsim = cirq.FSimGate(theta=np.pi / 2 + 2 * c * dt, phi=np.pi).on(q0, q1).with_tags(two_pulse_fsim_tag())
    ops = [cirq.X(q1), fsim, cirq.X(q0), (cirq.S ** -1).on(q0), cirq.S.on(q1)]
    if dq_phase:
        # rz(a/2) on both qubits rotates XX - YY into cos(a)(XX - YY) + sin(a)(XY + YX).
        ops = [cirq.rz(-dq_phase / 2).on(q0), cirq.rz(-dq_phase / 2).on(q1), *ops,
               cirq.rz(dq_phase / 2).on(q0), cirq.rz(dq_phase / 2).on(q1)]
    return ops


def _zz_ops(q0: cirq.Qid, q1: cirq.Qid, z: float, dt: float,
            gate_set: GateSet) -> List[cirq.Operation]:
    if gate_set == "matrix":
        return [cirq.MatrixGate(zz_unitary(z, dt), name="ZZ").on(q0, q1)]
    if gate_set == "cz":
        return list(cirq.two_qubit_matrix_to_cz_operations(
            q0, q1, zz_unitary(z, dt), allow_partial_czs=False))
    beta = z * dt  # exp(-i beta ZZ) = CPHASE(-4 beta) x Z phases (up to a global phase)
    return [cirq.FSimGate(theta=0.0, phi=4 * beta).on(q0, q1).with_tags(two_pulse_fsim_tag()),
            cirq.ZPowGate(exponent=2 * beta / np.pi).on(q0),
            cirq.ZPowGate(exponent=2 * beta / np.pi).on(q1)]


def fsim_target_gateset() -> cirq.CZTargetGateset:
    """Target gate set that keeps two-pulse fSim gates and compiles everything else."""
    two_pulse = cirq.GateFamily(cirq.FSimGate, tags_to_accept=[two_pulse_fsim_tag()])
    return cirq.CZTargetGateset(additional_gates=[two_pulse])


def _fsim_angle(angle: float, decimals: int) -> float:
    """Rounded angle in [-pi, pi), the range in which Cirq stores the angles of an fSim gate."""
    value = round(float((angle + np.pi) % (2 * np.pi) - np.pi), decimals)
    if value >= round(np.pi, decimals):  # rounding can lift a value just below pi to pi, which is -pi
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
                raise ValueError(f"Only fSim gates and CZ powers can be counted, received {op.gate!r}.")
            counts[(*sorted(op.qubits), _fsim_angle(theta, decimals), _fsim_angle(phi, decimals))] += 1
    return dict(sorted(counts.items(), key=lambda item: (str(item[0][:2]), item[0][2:])))


def inverse_keeping_tags(circuit: cirq.Circuit) -> cirq.Circuit:
    """Returns cirq.inverse(circuit) while preserving operation tags."""
    return cirq.Circuit(
        cirq.Moment(cirq.inverse(op.untagged).with_tags(*op.tags) for op in moment)
        for moment in reversed(circuit)
    )


# Identities used by to_calibrated_fsim_form (Cirq: fSim(theta, phi) puts exp(-i phi) on |11>):
#   fSim(-theta, phi)     = Z_0 fSim(theta, phi) Z_0
#   fSim(pi - theta, phi) = Z_1 fSim(theta, phi) Z_0
#   CPHASE(-a)            = Z_1^(a/pi) X_0 CPHASE(a) X_0
#   CPHASE(a)             = CZ ** (-a / pi)  (untagged; avoids an uncalibrated swap pulse)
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

    The result has the same unitary as `circuit` up to a global phase (and up to
    the rounding, if requested).

    Args:
        circuit: A flat circuit (no cirq.CircuitOperation) whose measurements, if
            any, are the last operation on their qubits.
        angle_resolution: If given, theta and phi are rounded to multiples of
            this angle in radians (e.g. 1e-4 * pi for calibrations that are
            named by four decimals of the angle in units of pi), but never
            beyond pi/2 and pi.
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
            circuit is not flat or measures a qubit before its last gate; if
            angle_resolution or cphase_unit is not positive.
    """
    if angle_resolution is not None and angle_resolution <= 0:
        raise ValueError("angle_resolution must be positive.")
    if cphase_unit is not None and cphase_unit <= 0:
        raise ValueError("cphase_unit must be positive.")
    if any(isinstance(op.untagged, cirq.CircuitOperation) for op in circuit.all_operations()):
        raise ValueError("The circuit must be flat: unroll its cirq.CircuitOperation blocks first.")
    if not circuit.are_all_measurements_terminal():
        raise ValueError("Measurements must be the last operation on their qubits.")

    def rounded(angle: float, largest: float) -> float:
        if angle_resolution is None:
            return angle
        return min(round(angle / angle_resolution) * angle_resolution, largest)

    def cphase_ops(q0: cirq.Qid, q1: cirq.Qid, phi: float) -> List[cirq.Operation]:
        """CPHASE(phi) as untagged CZ ** (-a / pi) gates with a > 0: no swap pulse."""
        if phi < 1e-9 or phi > 2 * np.pi - 1e-9:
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
        if phi > 2 * np.pi - 1e-9:
            phi = 0.0  # numerically zero from below
        if phi > np.pi + 1e-6:
            raise ValueError(f"A swap-type fSim gate with phi > pi is not supported: {op}")
        phi = rounded(phi, np.pi)
        phi_sent = np.pi if abs(phi - np.pi) < 1e-6 else phi  # exactly pi, stored by Cirq as -pi
        return [*before, cirq.FSimGate(theta=theta, phi=phi_sent).on(q0, q1).with_tags(*op.tags), *after]

    ops: List[cirq.Operation] = []
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.FSimGate):
            ops.extend(calibrated_ops(op))
        else:
            ops.append(op)
    measurements = [op for op in ops if cirq.is_measurement(op)]
    body = cirq.merge_single_qubit_gates_to_phxz(
        cirq.Circuit(op for op in ops if not cirq.is_measurement(op)))
    body = cirq.drop_empty_moments(cirq.align_left(cirq.drop_negligible_operations(body, atol=1e-9)))
    return cirq.Circuit(body, cirq.Moment(measurements) if measurements else [])


def with_dynamical_decoupling(
        circuit: cirq.Circuit, spacing: Optional[Mapping[cirq.Qid, int]] = None) -> cirq.Circuit:
    """Adds dynamical decoupling on idle qubits: X and X^-1 alternately.

    The pulses go only into moments that contain single-qubit gates, so no
    pulse is played during a two-qubit gate. The two-qubit gates (with their
    tags) and the unitary of the circuit stay unchanged. Apply it last, e.g.
    after to_calibrated_fsim_form. In the swap network the measurement qubit
    idles in most moments (64 of 70 for one Trotter step).

    A pulse in every single-qubit moment is not always the best choice for
    every qubit: phase errors that the gates of neighbouring qubits cause at
    the same rate then add up instead of cancelling. `spacing` sets a lower
    pulse rate for single qubits.

    Args:
        circuit: A flat circuit (no cirq.CircuitOperation).
        spacing: Optional {qubit: n}. Between two of its operations such a
            qubit gets a pulse only in every n-th single-qubit moment, every
            other qubit in each one, and always an even number of pulses.

    Returns:
        The circuit with the decoupling pulses.
    """
    if spacing is None:
        with_dd = cirq.add_dynamical_decoupling(circuit, schema="X_XINV")
        return cirq.Circuit(cirq.Moment(op for op in moment if not isinstance(op.gate, cirq.IdentityGate))
                            for moment in with_dd)
    if any(n < 1 for n in spacing.values()):
        raise ValueError("spacing must be a positive number of single-qubit moments.")
    moments = [list(moment) for moment in circuit]
    single = [not any(len(op.qubits) > 1 or cirq.is_measurement(op) for op in moment) for moment in circuit]
    for qubit in sorted(circuit.all_qubits()):
        busy = [k for k, moment in enumerate(circuit) if moment.operation_at(qubit) is not None]
        n = spacing.get(qubit, 1)
        for start, end in zip(busy[:-1], busy[1:]):
            slots = [k for k in range(start + 1, end) if single[k]][n - 1::n]
            for index, k in enumerate(slots[:len(slots) - len(slots) % 2]):  # X X^-1 pairs: together the identity
                moments[k].append(cirq.X(qubit) if index % 2 == 0 else (cirq.X ** -1).on(qubit))
    return cirq.Circuit(cirq.Moment(ops) for ops in moments)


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



# Swap-network Trotter step (SI VIII.B-E, Fig. S49):
#   13C-H1 (dt/2) | network pass (dt/2) | network pass (dt/2) | 13C-H1 (dt/2)
# Adjacent 13C-H1 half-gates between steps merge into one full-step gate.
def swap_network_trotter_circuit(
    system: SpinSystem,
    qubits: Sequence[cirq.Qid],
    dt: float,
    n_steps: int,
    gate_set: GateSet = "matrix",
) -> ForwardEvolution:
    """First-order Trotter circuit for U(n_steps * dt) in a linear swap network.

    The measurement spin sits at one end of the chain and couples only to its
    neighbour (interaction frame of the 13C-H1 coupling, SI VIII.B); the other
    spins traverse a swap network with one gate per pair and network pass.

    Args:
        system: Spin system whose measurement spin is spin 0 and couples at most
            to spin 1 (e.g. toluene_9q(only_c_h1=True)); the other spins couple
            to each other only through double-quantum terms.
        qubits: Linear chain of qubits; qubits[i] holds spin i at the start.
        dt: Trotter step in seconds (one TARDIS-2 cycle, 378 us, for toluene).
        n_steps: Number of Trotter steps (0 gives the empty circuit).
        gate_set: "matrix", "fsim" or "cz" (see above).

    Returns:
        The circuit and the final spin-to-qubit mapping (the identity, because
        every Trotter step contains two network passes).

    Raises:
        ValueError: If the system does not have the required structure.
    """
    n = system.n_spins
    if n < 2:
        raise ValueError("Need at least two spins.")
    if len(qubits) != n:
        raise ValueError(f"Need {n} qubits, received {len(qubits)}.")
    if n_steps < 0:
        raise ValueError(f"The number of Trotter steps must not be negative, received {n_steps}.")
    if system.measurement != 0:
        raise ValueError("The measurement spin must be spin 0.")
    if np.any(system.dq[0] != 0):
        raise ValueError("The measurement spin must not have double-quantum couplings.")
    partners = set(np.flatnonzero(system.zz[0]))
    if not partners <= {1}:
        raise ValueError("The measurement spin may only couple to spin 1; use "
                         "SpinSystem.keep_measurement_couplings first.")
    if np.any(system.zz[1:, 1:] != 0):
        raise ValueError("The swap network implements only double-quantum couplings between the "
                         "other spins, but the system has ZZ couplings between them.")
    if gate_set not in ("matrix", "fsim", "cz"):
        raise ValueError(f"Unknown gate set '{gate_set}'.")
    if n_steps == 0:
        return ForwardEvolution(cirq.Circuit(), tuple(qubits))

    z_c_h1 = system.zz[0, 1]
    position_to_spin = list(range(n))  # position_to_spin[p]: spin currently on qubits[p]
    moments: List[List[cirq.Operation]] = []

    def c_h1_layer(duration: float):
        if z_c_h1 != 0:
            moments.append(_zz_ops(qubits[0], qubits[1], z_c_h1, duration, gate_set))

    def network_pass(duration: float):
        n_protons = n - 1
        for layer in range(n_protons):
            ops = []
            for p in range(1 + layer % 2, n - 1, 2):  # neighbouring positions (p, p + 1)
                i, j = position_to_spin[p], position_to_spin[p + 1]
                ops += _dq_swap_ops(qubits[p], qubits[p + 1], system.dq[i, j],
                                    system.dq_phase, duration, gate_set)
                position_to_spin[p], position_to_spin[p + 1] = j, i  # the gate swaps the spins
            moments.append(ops)

    c_h1_layer(dt / 2)
    for step in range(n_steps):
        network_pass(dt / 2)
        network_pass(dt / 2)
        c_h1_layer(dt if step < n_steps - 1 else dt / 2)  # merged half gates between steps

    if gate_set == "matrix":
        circuit = cirq.Circuit(cirq.Moment(ops) for ops in moments if ops)  # one layer per moment
    else:
        # Pack every gate as early as possible, so that the circuit depth (and the idle time in
        # noisy simulations) does not depend on how the single-qubit gates happen to be split.
        circuit = cirq.align_left(cirq.Circuit(op for ops in moments for op in ops))
    final_qubits = tuple(qubits[position_to_spin.index(spin)] for spin in range(n))
    return ForwardEvolution(circuit, final_qubits)


def swap_network_factory(dt: float, gate_set: GateSet = "matrix") -> CircuitFactory:
    """CircuitFactory for the 9Q swap network: t must be a multiple of dt > 0."""
    if dt <= 0:
        raise ValueError(f"The Trotter step must be positive, received {dt}.")

    def factory(system: SpinSystem, qubits: Sequence[cirq.Qid], t: float) -> ForwardEvolution:
        n_steps = int(round(t / dt))
        if not np.isclose(n_steps * dt, t, rtol=0, atol=1e-9 * dt):
            raise ValueError(f"Time {t} s is not a multiple of the Trotter step {dt} s.")
        return swap_network_trotter_circuit(system, qubits, dt, n_steps, gate_set)
    return factory


def alphaevolve_seed_circuit(
    t: float,
    n_trotter_steps: int,
    homonuclear_couplings,
    heteronuclear_couplings,
    onsite_terms,
    *,
    dq_phase: float = np.pi / 2,
) -> cirq.Circuit:
    """15Q CZ circuit of the kind AlphaEvolve started from (Methods).

    A dense brick-wall first-order Trotter swap network over all spins, compiled
    to CZ gates. It is the starting point of the circuit optimization in the
    paper, not its result: the optimized circuits are not part of this module and
    can be used through load_circuits.

    Args:
        t: Evolution time in seconds.
        n_trotter_steps: Number of Trotter steps; each is one pass of the network.
        homonuclear_couplings: (n, n) matrix of double-quantum couplings in rad/s.
        heteronuclear_couplings: (n, n) matrix of ZZ couplings in rad/s.
        onsite_terms: n on-site Z terms in rad/s.
        dq_phase: Phase of the double-quantum term (pi/2 for TARDIS-1).

    Returns:
        A CZ circuit on cirq.LineQubit.range(n). After an odd number of steps
        the spin order on the chain is reversed.

    Raises:
        ValueError: If t or n_trotter_steps is negative, or if t > 0 is to be
            covered with zero steps.
    """
    if t < 0:
        raise ValueError(f"The evolution time must not be negative, received {t}.")
    if n_trotter_steps < 0 or (n_trotter_steps == 0 and t > 0):
        raise ValueError(f"Need at least one Trotter step for t > 0, received {n_trotter_steps}.")
    homonuclear = np.asarray(homonuclear_couplings, dtype=float)
    heteronuclear = np.asarray(heteronuclear_couplings, dtype=float)
    onsite = np.asarray(onsite_terms, dtype=float)
    n = homonuclear.shape[0]
    qubits = cirq.LineQubit.range(n)
    if n_trotter_steps == 0 or t == 0:
        return cirq.Circuit()
    dt = t / n_trotter_steps
    position_to_spin = list(range(n))
    ops: List[cirq.Operation] = []
    for _ in range(n_trotter_steps):
        for position, spin in enumerate(position_to_spin):
            if onsite[spin] != 0:
                ops.append(cirq.rz(2 * onsite[spin] * dt).on(qubits[position]))  # exp(-i dt h Z)
        for layer in range(n):  # n layers: every pair is adjacent once, order reversed
            for position in range(layer % 2, n - 1, 2):
                i, j = position_to_spin[position], position_to_spin[position + 1]
                unitary = dq_swap_unitary(homonuclear[i, j], dq_phase, dt, zz=heteronuclear[i, j])
                ops.append(cirq.MatrixGate(unitary).on(qubits[position], qubits[position + 1]))
                position_to_spin[position], position_to_spin[position + 1] = j, i
    compiled = cirq.optimize_for_target_gateset(cirq.Circuit(ops), gateset=cirq.CZTargetGateset())
    return cirq.drop_empty_moments(cirq.align_left(compiled))  # as parallel as possible


def alphaevolve_seed_factory(n_trotter_steps: int = 1) -> CircuitFactory:
    """CircuitFactory that builds alphaevolve_seed_circuit for a SpinSystem on a chain of qubits.

    Raises:
        ValueError: If n_trotter_steps is smaller than 1.
    """
    if n_trotter_steps < 1:
        raise ValueError(f"Need at least one Trotter step, received {n_trotter_steps}.")

    def factory(system: SpinSystem, qubits: Sequence[cirq.Qid], t: float) -> ForwardEvolution:
        if t < 0:
            raise ValueError(f"The evolution time must not be negative, received {t}.")
        n = system.n_spins
        steps = n_trotter_steps if t > 0 else 0
        circuit = alphaevolve_seed_circuit(
            t, steps, system.dq, system.zz, np.zeros(n), dq_phase=system.dq_phase)
        mapping = dict(zip(cirq.LineQubit.range(n), qubits))
        circuit = circuit.transform_qubits(lambda q: mapping[q])  # place on the given chain
        # Each step is one network pass, which reverses the order of the spins on the chain.
        final = tuple(qubits[n - 1 - s] if steps % 2 else qubits[s] for s in range(n))
        return ForwardEvolution(circuit, final)
    return factory


def light_cone_filter(
    forward: cirq.Circuit,
    measurement_qubit: cirq.Qid,
    butterfly_qubits: Sequence[cirq.Qid],
) -> Tuple[cirq.Circuit, cirq.Circuit]:
    """Exact double-sided light-cone pruning of an OTOC circuit.

    Keeps only gates of U(t) inside both the backward light cone of the butterfly
    and the forward light cone of the measurement qubit, and returns the pruned
    forward and mirror-image backward circuits.
    """
    def keep_cone(moments, cone):
        kept = []
        for moment in moments:
            ops = [op for op in moment if cone & set(op.qubits)]
            for op in ops:
                cone |= set(op.qubits)
            kept.append(ops)
        return kept

    kept = keep_cone(list(forward)[::-1], set(butterfly_qubits))[::-1]
    kept = keep_cone(kept, {measurement_qubit})
    forward_kept = cirq.Circuit(cirq.Moment(ops) for ops in kept if ops)
    return forward_kept, inverse_keeping_tags(forward_kept)


def circuit_otoc(
    forward: ForwardEvolution,
    system: SpinSystem,
    qubits: Sequence[cirq.Qid],
    butterfly_angle: float,
    butterfly_axis: Sequence[float] = (1.0, 0.0, 0.0),
    method: Literal["auto", "dense", "typicality"] = "auto",
    n_states: int = 4,
    seed: Optional[int] = None,
) -> float:
    """Noiseless infinite-temperature OTOC Tr[X W X W^dag] / 2^n with U(t) from a circuit.

    Raises:
        ValueError: If the method is unknown or n_states is smaller than 1.
    """
    if method not in ("auto", "dense", "typicality"):
        raise ValueError(f"Unknown method '{method}'. Supported: 'auto', 'dense', 'typicality'.")
    if n_states < 1:
        raise ValueError(f"Need at least one random state, received {n_states}.")
    n = len(qubits)
    index = {q: k for k, q in enumerate(qubits)}
    m = index[qubits[system.measurement]]
    butterfly = [index[forward.final_qubits[b]] for b in system.butterfly]
    rotation = rotation_matrix(butterfly_angle, butterfly_axis)
    if method == "auto":
        method = "dense" if n <= 12 else "typicality"

    if method == "dense":
        u = forward.circuit.unitary(qubit_order=qubits, qubits_that_should_be_present=qubits)
        factors_v = [rotation if k in butterfly else np.eye(2) for k in range(n)]
        factors_x = [_X if k == m else np.eye(2) for k in range(n)]
        v, x = np.ones((1, 1)), np.ones((1, 1))
        for fv, fx in zip(factors_v, factors_x):
            v, x = np.kron(v, fv), np.kron(x, fx)
        w = u.conj().T @ v @ u
        return float(np.trace(x @ w @ x @ w.conj().T).real / 2 ** n)

    simulator = cirq.Simulator(dtype=np.complex128)
    backward = inverse_keeping_tags(forward.circuit)
    rng = np.random.default_rng(seed)

    def evolve(circuit, state):
        if not list(circuit.all_operations()):
            return state
        return simulator.simulate(circuit, initial_state=state, qubit_order=qubits).final_state_vector

    def apply_1q(state, op, k):
        tensor = np.moveaxis(np.tensordot(op, state.reshape((2,) * n), axes=([1], [k])), 0, k)
        return tensor.reshape(-1)

    def apply_w(state, rot):  # W = U^dag V U, or W^dag with rot = V^dag
        state = evolve(forward.circuit, state)
        for k in butterfly:
            state = apply_1q(state, rot, k)
        return evolve(backward, state)

    total = 0.0
    for _ in range(n_states):
        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        psi /= np.linalg.norm(psi)
        phi = apply_w(psi, rotation.conj().T)
        phi = apply_1q(phi, _X, m)
        phi = apply_w(phi, rotation)
        total += np.vdot(apply_1q(psi, _X, m), phi).real
    return total / n_states


def load_circuits(path: str) -> List[cirq.Circuit]:
    """Loads pre-built forward-evolution circuits (e.g. the AlphaEvolve output).

    Args:
        path: A Cirq JSON file (one circuit or a list of circuits) or an
            OpenQASM 2 file (one circuit; needs the `ply` package).

    Returns:
        List of circuits.

    Raises:
        ValueError: If the file type is not supported or a JSON file contains
            something other than circuits.
    """
    file = pathlib.Path(path)
    suffix = file.suffix.lower()
    if suffix == ".json":
        loaded = cirq.read_json(file)
        loaded = list(loaded) if isinstance(loaded, (list, tuple)) else [loaded]  # always a list
        if not all(isinstance(circuit, cirq.AbstractCircuit) for circuit in loaded):
            raise ValueError(f"'{path}' contains objects that are not Cirq circuits.")
        return [circuit.unfreeze(copy=False) for circuit in loaded]
    if suffix == ".qasm":
        # Imported here because the QASM parser needs the optional package `ply`.
        from cirq.contrib.qasm_import import circuit_from_qasm
        return [circuit_from_qasm(file.read_text())]
    raise ValueError(f"Unsupported circuit file '{path}'. Use .json or .qasm.")

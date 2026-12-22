# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Hardware-targeted noise models for NMR-OTOC circuits.

Extends `HardwareTargetedAsymmetricNoise` from the ReCirq random-circuit-sampling
tutorial with the per-gate coherent errors and idle dephasing of SI IX.C of:
    "Quantum computation of molecular geometry via many-body nuclear spin
    echoes", arXiv:2510.19550 (2025).

Main components:
    - AsymmetricReadoutChannel, HardwareTargetedAsymmetricNoise: per-qubit Pauli
      errors (RB, XEB), asymmetric readout errors before measurement, and idle
      amplitude damping.
    - OTOCNoiseModel: adds coherent two-qubit errors fixed per unique calibrated
      gate and dephasing of idle qubits; virtual Z gates are noiseless, and the
      depolarizing channel of a gate covers only the part of its measured error
      that the other channels of the model do not explain.
    - paper_noise_model: OTOCNoiseModel initialized with the paper's device
      averages (SI VIII.A, VIII.E, IX.C), with optional per-qubit overrides.
      It takes the two-qubit error as an XEB cycle error and removes the two
      single-qubit gates of the cycle.

Use quantum trajectories (`qsimcirq.QSimSimulator(noise=...)`) for 9Q circuits.
"""

import itertools
import zlib
from typing import Dict, Optional, Sequence, Tuple

import cirq
import numpy as np


# Readout channel and asymmetric noise model of the RCS tutorial. Added here: the channel checks
# its probabilities and compares by value, and the idle qubits are visited in sorted order.
# Note: p01 = P(read 0 | state 1), p10 = P(read 1 | state 0).
@cirq.value_equality
class AsymmetricReadoutChannel(cirq.Gate):
    def __init__(self, p01: float, p10: float):
        """
        Args:
            p01: Probability of reading 0 when the true state is 1
            p10: Probability of reading 1 when the true state is 0

        Raises:
            ValueError: If a probability is outside [0, 1].
        """
        if not (0 <= p01 <= 1 and 0 <= p10 <= 1):
            raise ValueError(
                f"Readout error probabilities must lie in [0, 1], received {p01} and {p10}."
            )
        self.p01 = float(p01)
        self.p10 = float(p10)

    def _value_equality_values_(self):
        return self.p01, self.p10

    def _num_qubits_(self) -> int:
        return 1

    def _kraus_(self):
        k0 = np.array([[np.sqrt(1 - self.p10), 0], [0, 0]])
        k1 = np.array([[0, 0], [np.sqrt(self.p10), 0]])
        k2 = np.array([[0, np.sqrt(self.p01)], [0, 0]])
        k3 = np.array([[0, 0], [0, np.sqrt(1 - self.p01)]])
        return [k0, k1, k2, k3]

    def _has_kraus_(self):
        return True


class HardwareTargetedAsymmetricNoise(cirq.NoiseModel):
    def __init__(
        self,
        single_errors: dict,
        two_errors: dict,
        zero_measurement_error: dict,
        one_measurement_error: dict,
        idle_gammas: dict,
    ):
        """
        Args:
            single_errors: single-qubit Pauli error rates
            two_errors: two-qubit Pauli error rates
            zero_measurement_error: 0->1 readout errors
            one_measurement_error: 1->0 readout errors
            idle_gammas: decay probability while a qubit is idling
        """
        self.single_errors = single_errors
        self.two_errors = two_errors
        self.zero_measurement_error = zero_measurement_error
        self.one_measurement_error = one_measurement_error
        self.idle_gammas = idle_gammas

    def noisy_operation(self, operation: cirq.Operation):
        # --------------------------------------------------------
        # 1. MEASUREMENT GATES
        # --------------------------------------------------------
        if cirq.is_measurement(operation):
            # Yield readout noise BEFORE the measurement
            for q in operation.qubits:
                p10 = self.zero_measurement_error.get(q, 0.0)
                p01 = self.one_measurement_error.get(q, 0.0)

                if p01 > 0 or p10 > 0:
                    yield AsymmetricReadoutChannel(p01, p10).on(q)

            # Now yield the actual measurement
            yield operation
            return

        # --------------------------------------------------------
        # 2. STANDARD GATES
        # --------------------------------------------------------
        # Yield the gate operation first
        yield operation

        # Then apply the depolarizing noise AFTER the gate
        num_qubits = len(operation.qubits)

        if num_qubits == 1:
            q = operation.qubits[0]

            p = self.single_errors.get(q, 0.0)
            if p > 0:
                yield cirq.depolarize(float(p)).on(q)

        elif num_qubits == 2:
            q1, q2 = operation.qubits

            p = self.two_errors.get((q1, q2), self.two_errors.get((q2, q1), 0.0))
            if p > 0:
                yield cirq.depolarize(float(p), n_qubits=2).on(q1, q2)

    def noisy_moment(self, moment: cirq.Moment, system_qubits: Sequence[cirq.Qid]):
        # 1. Always yield the original moment first so the intended gates execute
        for op in moment.operations:
            yield self.noisy_operation(op)

        # 2. Identify which qubits are NOT participating in the current moment
        idle_qubits = sorted(set(system_qubits) - set(moment.qubits))

        # 3. Apply the amplitude damping channel to all idle qubits
        idle_noise_ops = []
        for q in idle_qubits:
            # Look up the specific gamma for this qubit, defaulting to 0.0 if not found
            gamma = self.idle_gammas.get(q, 0.0)

            if gamma > 0:
                idle_noise_ops.append(cirq.amplitude_damp(gamma).on(q))

        if idle_noise_ops:
            yield idle_noise_ops


def _is_virtual(op: cirq.Operation) -> bool:
    """True for a Z rotation: a frame update without duration or error.

    Compilation merges single-qubit gates into cirq.PhasedXZGate, so a PhasedXZ gate
    without an X rotation is a Z rotation as well.
    """
    gate = op.gate
    if isinstance(gate, cirq.ZPowGate):
        return True
    if isinstance(gate, cirq.PhasedXZGate) and not cirq.is_parameterized(gate):
        return abs((float(gate.x_exponent) + 1) % 2 - 1) < 1e-9
    return False


def _scaled(probability: float, fraction: float) -> float:
    """Decay probability over a fraction of the time: 1 - (1 - p)^fraction."""
    return 1 - (1 - probability) ** fraction


def _gate_key(operation: cirq.Operation) -> Tuple:
    """Identifies the calibrated gate behind a two-qubit operation.

    fSim gates and CZ powers are symmetric in their qubits, so the pair is sorted,
    and their angles are rounded so that numerical noise in the last digits does not
    turn one gate into two. CZ and CZ**-1 are the same gate (SI IX.C: a CZ gate is
    specified by its qubit pair alone).
    """
    gate, pair = operation.gate, tuple(sorted(operation.qubits))
    if not cirq.is_parameterized(gate):
        if isinstance(gate, cirq.CZPowGate):
            return "CZ", round(float(gate.exponent) % 2, 9) % 2, pair
        if isinstance(gate, cirq.FSimGate):
            return "FSim", round(float(gate.theta), 9), round(float(gate.phi), 9), pair
    return repr(gate), operation.qubits


class OTOCNoiseModel(HardwareTargetedAsymmetricNoise):
    """HardwareTargetedAsymmetricNoise plus coherent two-qubit errors and idle dephasing.

    The Pauli errors `single_errors` and `two_errors` are the measured errors of the
    gates (RB, XEB). They already contain what the coherent error of a gate and, with
    `decoherence_during_gates`, the decay during the gate contribute, so the depolarizing
    channel after a gate carries only the remainder (SI IX.C: depolarizing channels are
    appended "to match experimental error rates"). `two_errors` are the errors of the
    two-qubit gates alone; an XEB cycle error also contains two single-qubit gates
    (see paper_noise_model).
    """

    def __init__(
        self,
        single_errors: dict,
        two_errors: dict,
        zero_measurement_error: dict,
        one_measurement_error: dict,
        idle_gammas: dict,
        idle_dephasing: Optional[dict] = None,
        coherent_sigma_rad: float = 0.005,
        single_qubit_moment_fraction: float = 25 / 92,
        seed: Optional[int] = None,
        z_phase_sigma_rad: Optional[float] = None,
        decoherence_during_gates: bool = False,
    ):
        """
        Args:
            single_errors, two_errors, zero_measurement_error, one_measurement_error,
                idle_gammas: as in HardwareTargetedAsymmetricNoise.
            idle_dephasing: phase-damping probability per moment for idle qubits.
            coherent_sigma_rad: standard deviation of the coherent angle errors
                (typical calibration error < 5 mrad, SI VIII.E).
            single_qubit_moment_fraction: duration of a moment with only single-qubit
                gates relative to a two-qubit moment (default 25 ns / 92 ns, assumption).
            seed: non-negative seed for the coherent errors (reproducibility). The
                error of a gate depends only on the seed and on the gate, not on the
                order in which the gates are met.
            z_phase_sigma_rad: standard deviation of the two single-qubit Z-phase errors
                after a two-qubit gate (SI IX.C: "unwanted Z"); the paper gives no number
                for it. Default: coherent_sigma_rad.
            decoherence_during_gates: if True, amplitude and phase damping act in every
                moment on all qubits, also on those inside a gate, scaled by the duration
                of the moment (SI IX.C: incoherent errors "scaled by the physical gate
                time"). If False, only idle qubits decay.

        Raises:
            ValueError: If the seed is negative.
        """
        if seed is not None and seed < 0:
            raise ValueError(f"The seed must be a non-negative integer, received {seed}.")
        super().__init__(
            single_errors, two_errors, zero_measurement_error, one_measurement_error, idle_gammas
        )
        self.idle_dephasing = idle_dephasing or {}
        self.coherent_sigma_rad = coherent_sigma_rad
        self.single_qubit_moment_fraction = single_qubit_moment_fraction
        self.z_phase_sigma_rad = (
            coherent_sigma_rad if z_phase_sigma_rad is None else z_phase_sigma_rad
        )
        self.decoherence_during_gates = decoherence_during_gates
        # Without a seed the coherent errors differ from model to model.
        self._entropy = int(np.random.default_rng().integers(2**32)) if seed is None else seed
        # Per unique gate: the four error angles and the process fidelity of the error.
        self._coherent: Dict[Tuple, Tuple[Tuple[float, float, float, float], float]] = {}

    def _coherent_entry(self, operation: cirq.Operation):
        key = _gate_key(operation)
        if key not in self._coherent:
            sigmas = (
                self.coherent_sigma_rad,
                self.coherent_sigma_rad,
                self.z_phase_sigma_rad,
                self.z_phase_sigma_rad,
            )
            # One generator per gate: drawing from a shared generator would tie the error of a
            # gate to the order in which the gates are met, which differs between circuits.
            rng = np.random.default_rng([self._entropy, zlib.crc32(repr(key).encode())])
            d_theta, d_phi, alpha_0, alpha_1 = angles = tuple(rng.normal(0, 1, 4) * sigmas)
            a, b = cirq.LineQubit.range(2)
            unitary = cirq.Circuit(
                cirq.FSimGate(d_theta, d_phi).on(a, b),
                cirq.rz(alpha_0).on(a),
                cirq.rz(alpha_1).on(b),
            ).unitary(qubit_order=(a, b))
            self._coherent[key] = (angles, float(abs(np.trace(unitary)) ** 2 / 16))
        return self._coherent[key]

    def coherent_error(self, operation: cirq.Operation) -> Sequence[cirq.Operation]:
        """Coherent error after a two-qubit gate, fixed per unique gate."""
        (d_theta, d_phi, alpha_0, alpha_1), _ = self._coherent_entry(operation)
        q0, q1 = sorted(
            operation.qubits
        )  # the error belongs to the qubits, not to their order in the gate
        return [
            cirq.FSimGate(d_theta, d_phi).on(q0, q1),
            cirq.rz(alpha_0).on(q0),
            cirq.rz(alpha_1).on(q1),
        ]

    def _decay_fidelity(self, qubit: cirq.Qid, fraction: float) -> float:
        """Process fidelity of the decay that noisy_moment applies to a qubit inside a gate."""
        if not self.decoherence_during_gates:
            return 1.0  # only idle qubits decay
        gamma = _scaled(self.idle_gammas.get(qubit, 0.0), fraction)
        lam = _scaled(self.idle_dephasing.get(qubit, 0.0), fraction)
        return float((2 - gamma + 2 * np.sqrt((1 - gamma) * (1 - lam))) / 4)

    @staticmethod
    def _remaining_error(pauli_error: float, modelled_fidelity: float) -> float:
        """Depolarizing probability that brings the modelled channels up to the measured Pauli error."""
        if modelled_fidelity <= 0:
            return 0.0  # the modelled channels alone exceed any measured error
        return max(0.0, 1 - (1 - pauli_error) / modelled_fidelity)

    def noisy_operation(self, operation: cirq.Operation):
        if _is_virtual(operation):
            yield operation  # virtual Z: no duration, no error
            return
        if cirq.is_measurement(operation):
            yield from super().noisy_operation(operation)  # readout error before the measurement
            return
        yield operation
        if len(operation.qubits) == 1:
            q = operation.qubits[0]
            modelled = self._decay_fidelity(q, self.single_qubit_moment_fraction)
            p = self._remaining_error(self.single_errors.get(q, 0.0), modelled)
            if p > 0:
                yield cirq.depolarize(p).on(q)
        elif len(operation.qubits) == 2:
            yield self.coherent_error(operation)  # systematic calibration error
            q0, q1 = operation.qubits
            modelled = (
                self._coherent_entry(operation)[1]
                * self._decay_fidelity(q0, 1.0)
                * self._decay_fidelity(q1, 1.0)
            )
            p = self._remaining_error(
                self.two_errors.get((q0, q1), self.two_errors.get((q1, q0), 0.0)), modelled
            )
            if p > 0:
                yield cirq.depolarize(p, n_qubits=2).on(q0, q1)

    def noisy_moment(self, moment: cirq.Moment, system_qubits: Sequence[cirq.Qid]):
        # Only qubits with a gate that is played (not a virtual Z) are busy in this moment; a
        # qubit with just a virtual Z gate idles for the duration of the moment like any other.
        gates = [
            op for op in moment.operations if not _is_virtual(op) and not cirq.is_measurement(op)
        ]
        for op in moment.operations:
            yield self.noisy_operation(op)
        if not gates:
            # Virtual Z gates take no time, and the errors of a measurement are in its readout error.
            return
        busy = {q for op in gates for q in op.qubits}
        # A qubit that is measured in this moment does not decay: its errors are in its readout error.
        measured = {q for op in moment.operations if cirq.is_measurement(op) for q in op.qubits}
        decaying = (
            set(system_qubits) if self.decoherence_during_gates else set(system_qubits) - busy
        )
        decaying = sorted(decaying - measured)
        fraction = (
            1.0 if any(len(op.qubits) == 2 for op in gates) else self.single_qubit_moment_fraction
        )
        damping = [
            cirq.amplitude_damp(_scaled(self.idle_gammas[q], fraction)).on(q)
            for q in decaying
            if self.idle_gammas.get(q, 0.0) > 0
        ]
        if damping:
            yield damping
        dephasing = [
            cirq.phase_damp(_scaled(self.idle_dephasing[q], fraction)).on(q)
            for q in decaying
            if self.idle_dephasing.get(q, 0.0) > 0
        ]
        if dephasing:
            yield dephasing


def paper_noise_model(
    qubits: Sequence[cirq.Qid],
    gate_set: str = "fsim",
    coherent_sigma_rad: float = 0.005,
    seed: Optional[int] = None,
    z_phase_sigma_rad: Optional[float] = None,
    decoherence_during_gates: bool = False,
    two_qubit_error: Optional[float] = None,
    t1_by_qubit: Optional[Dict[cirq.Qid, float]] = None,
    t2_by_qubit: Optional[Dict[cirq.Qid, float]] = None,
    single_qubit_error: Optional[float] = None,
    readout_error: Optional[float] = None,
) -> OTOCNoiseModel:
    """Returns an OTOCNoiseModel initialized with paper device averages (SI VIII.A/E, IX.C).

    Defaults use T1 = 114.8 us, T2 = 130 us, 92 ns two-qubit moments, 0.02% single-qubit
    RB error (used as the Pauli error per gate), 0.26% fSim (or 0.15% CZ) XEB cycle Pauli
    error, and 0.985% average readout error. Optional overrides allow plugging in
    per-qubit benchmarks of a specific processor.

    Gate errors are Pauli errors (1 - process fidelity), which is what cirq.depolarize
    takes. An XEB cycle is one two-qubit gate and two single-qubit gates (SI VIII.A).
    The model applies the errors of single-qubit gates separately, so the two-qubit gate
    gets the cycle error without them: 1 - (1 - cycle error) / (1 - single-qubit error)^2.

    Args:
        qubits: The chain of qubits.
        gate_set: "fsim" (composite fSim gates) or anything else for CZ.
        coherent_sigma_rad, z_phase_sigma_rad, decoherence_during_gates, seed:
            Forwarded to OTOCNoiseModel.
        two_qubit_error: Override for the XEB cycle Pauli error (1.25 times the
            average error per cycle), used for every pair of `qubits`. A cycle error
            below that of its two single-qubit gates leaves no error for the
            two-qubit gate.
        t1_by_qubit: Per-qubit T1 in seconds (unlisted qubits keep 114.8 us).
        t2_by_qubit: Per-qubit T2 in seconds (unlisted qubits keep 130 us).
        single_qubit_error: Override for the single-qubit Pauli error per gate (RB;
            1.5 times the average error).
        readout_error: Override for average readout error (0.34 : 0.91 asymmetry).

    Raises:
        ValueError: If a coherence time is not positive or an error is not a
            probability.
    """
    t1_default, t2_default, moment = 114.8e-6, 130e-6, 92e-9
    single_error = 0.0002 if single_qubit_error is None else single_qubit_error
    cycle_error = 0.0026 if gate_set == "fsim" else 0.0015
    if two_qubit_error is not None:
        cycle_error = two_qubit_error
    readout_average = 0.00985 if readout_error is None else readout_error
    zero_to_one = 2 * readout_average * 0.34 / (0.34 + 0.91)
    one_to_zero = 2 * readout_average * 0.91 / (0.34 + 0.91)
    if any(t <= 0 for times in (t1_by_qubit, t2_by_qubit) if times for t in times.values()):
        raise ValueError("T1 and T2 must be positive.")
    if not (0 <= single_error <= 1 and 0 <= cycle_error <= 1):
        raise ValueError("Gate errors must lie in [0, 1].")
    # Fidelity of the two-qubit gate = fidelity of the cycle / fidelity of its two single-qubit gates.
    single_fidelity = (1 - single_error) ** 2
    two_error = max(0.0, 1 - (1 - cycle_error) / single_fidelity) if single_fidelity > 0 else 0.0
    if not 0 <= one_to_zero <= 1:  # the larger of the two readout probabilities
        raise ValueError(
            f"The average readout error must lie in [0, {(0.34 + 0.91) / (2 * 0.91):.3f}], "
            f"received {readout_average}."
        )

    def t1_of(q: cirq.Qid) -> float:
        return t1_by_qubit[q] if t1_by_qubit and q in t1_by_qubit else t1_default

    def t2_of(q: cirq.Qid) -> float:
        return t2_by_qubit[q] if t2_by_qubit and q in t2_by_qubit else t2_default

    def damping(q: cirq.Qid) -> float:
        return 1 - np.exp(-moment / t1_of(q))

    def dephasing(q: cirq.Qid) -> float:
        rate_phi = max(1 / t2_of(q) - 1 / (2 * t1_of(q)), 0.0)
        return 1 - np.exp(-2 * moment * rate_phi)

    return OTOCNoiseModel(
        single_errors={q: single_error for q in qubits},
        two_errors={pair: two_error for pair in itertools.combinations(qubits, 2)},
        zero_measurement_error={q: zero_to_one for q in qubits},
        one_measurement_error={q: one_to_zero for q in qubits},
        idle_gammas={q: damping(q) for q in qubits},
        idle_dephasing={q: dephasing(q) for q in qubits},
        coherent_sigma_rad=coherent_sigma_rad,
        seed=seed,
        z_phase_sigma_rad=z_phase_sigma_rad,
        decoherence_during_gates=decoherence_during_gates,
    )

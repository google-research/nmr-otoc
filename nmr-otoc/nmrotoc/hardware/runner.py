# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""OTOC experiment for the molecular NMR-OTOC application.

Generates the OTOC circuits of:
    "Quantum computation of molecular geometry via many-body nuclear spin
    echoes", arXiv:2510.19550 (2025),
runs them on any cirq.Sampler (simulator, noisy simulator or Quantum Engine
processor) and estimates the infinite-temperature OTOC C(t) from the measured
bits. The structure follows recirq.random_circuit_sampling (RCSExperiment,
RCSResults).

Main components:
    - build_otoc_circuit: one OTOC circuit for one initial state.
    - HardwareOTOCRunner: all circuits for a list of time points, executed with
      sampler.run_batch.
    - SampledOTOCResults: lazy, cached estimate of C(t) and of the Loschmidt echo.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cirq
import numpy as np

from nmrotoc.chem.spin_system import SpinSystem, rotation_matrix
from nmrotoc.circuits.compilation import inverse_keeping_tags
from nmrotoc.circuits.otocs import light_cone_filter
from nmrotoc.circuits.trotter import CircuitFactory, ForwardEvolution

MEASUREMENT_KEY = "m"

# A Loschmidt echo below this size counts as zero. A mean over initial states that cancels
# leaves only a rounding residue, and dividing by it would give a huge, meaningless ratio.
_ZERO_ECHO_TOLERANCE = 1e-12


def _evolution_blocks(
    forward: ForwardEvolution,
    system: SpinSystem,
    qubits: Sequence[cirq.Qid],
    light_cone: bool,
    target_gateset: Optional[cirq.CompilationTargetGateset],
) -> Tuple[cirq.FrozenCircuit, cirq.FrozenCircuit]:
    """The U(t) and U(t)^dag blocks of an OTOC circuit, filtered and compiled.

    They depend only on the time point, not on the initial state, the sign or the butterfly,
    so that all circuits of one time point can share them.
    """
    m_qubit = qubits[system.measurement]
    butterfly_qubits = [forward.final_qubits[b] for b in system.butterfly]
    if light_cone:
        forward_part, backward_part = light_cone_filter(forward.circuit, m_qubit, butterfly_qubits)
    else:
        forward_part, backward_part = forward.circuit, inverse_keeping_tags(forward.circuit)
    if target_gateset is not None:
        # Compile each block on its own and pack it as parallel as possible: the compiler's
        # moment structure depends on tiny numerical details, the packed one does not.
        def compile_block(block: cirq.Circuit) -> cirq.Circuit:
            compiled = cirq.optimize_for_target_gateset(block, gateset=target_gateset)
            return cirq.drop_empty_moments(cirq.align_left(compiled))

        forward_part, backward_part = compile_block(forward_part), compile_block(backward_part)
    return forward_part.freeze(), backward_part.freeze()


def _otoc_circuit_from_blocks(
    blocks: Tuple[cirq.FrozenCircuit, cirq.FrozenCircuit],
    forward: ForwardEvolution,
    system: SpinSystem,
    qubits: Sequence[cirq.Qid],
    bits: Sequence[int],
    sign: int,
    butterfly: Optional[np.ndarray],
    target_gateset: Optional[cirq.CompilationTargetGateset],
) -> cirq.Circuit:
    """Preparation, U(t), butterfly, U(t)^dag and measurement around the given blocks."""
    forward_part, backward_part = blocks
    m_qubit = qubits[system.measurement]
    butterfly_qubits = [forward.final_qubits[b] for b in system.butterfly]

    def native(op: cirq.Operation) -> cirq.Operation:
        # Single-qubit gates outside the blocks as PhasedXZ when compiling for a device.
        if target_gateset is None:
            return op
        return cirq.PhasedXZGate.from_matrix(cirq.unitary(op)).on(*op.qubits)

    prep = [
        native(cirq.X(qubits[i])) for i, bit in enumerate(bits) if bit and i != system.measurement
    ]
    # |+> or |-> on the 13C qubit, with one gate each so that both circuits have the same depth.
    if sign > 0:
        prep.append(native(cirq.H(m_qubit)))
    elif target_gateset is None:
        prep.append(cirq.ry(-np.pi / 2).on(m_qubit))  # the product H X
    else:
        h_x = cirq.unitary(native(cirq.H(m_qubit))) @ cirq.unitary(native(cirq.X(m_qubit)))
        prep.append(cirq.PhasedXZGate.from_matrix(h_x).on(m_qubit))
    circuit = cirq.Circuit(prep)
    circuit.append(cirq.CircuitOperation(forward_part))
    if butterfly is not None:
        gate = cirq.PhasedXZGate.from_matrix(butterfly)  # hardware-native single-qubit gate
        circuit.append(gate.on(q) for q in butterfly_qubits)
    circuit.append(cirq.CircuitOperation(backward_part))
    circuit.append([native(cirq.H(m_qubit)), cirq.measure(m_qubit, key=MEASUREMENT_KEY)])
    return circuit


def build_otoc_circuit(
    forward: ForwardEvolution,
    system: SpinSystem,
    qubits: Sequence[cirq.Qid],
    bits: Sequence[int],
    sign: int,
    butterfly: Optional[np.ndarray],
    light_cone: bool = True,
    target_gateset: Optional[cirq.CompilationTargetGateset] = None,
) -> cirq.Circuit:
    """One OTOC circuit.

    Args:
        forward: U(t) and the final spin-to-qubit mapping.
        system: The spin system; spin i starts on qubits[i].
        qubits: The chain of qubits.
        bits: Initial bit (0 or 1) of every spin (the measurement spin's bit is ignored).
        sign: +1 prepares the measurement qubit in |+>, -1 in |->.
        butterfly: 2x2 rotation applied to every butterfly spin, or None (Loschmidt).
        light_cone: If True, removes gates that cannot affect the result. This preserves the
            infinite-temperature average over uniformly random bitstrings, not the
            expectation value of a single initial bitstring.
        target_gateset: Optional device gate set, e.g. cirq.CZTargetGateset() or
            compilation.fsim_target_gateset().

    Returns:
        The circuit, measuring the measurement qubit under MEASUREMENT_KEY.

    Raises:
        ValueError: If sign is not +1 or -1, if there is not one qubit and one initial bit
            per spin, or if a bit is neither 0 nor 1.
    """
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, received {sign}.")
    if len(qubits) != system.n_spins:
        raise ValueError(f"Need one qubit per spin ({system.n_spins}), received {len(qubits)}.")
    if len(bits) != system.n_spins:
        raise ValueError(f"Need one initial bit per spin ({system.n_spins}), received {len(bits)}.")
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError(f"Initial bits must be 0 or 1, received {np.asarray(bits).tolist()}.")
    blocks = _evolution_blocks(forward, system, qubits, light_cone, target_gateset)
    return _otoc_circuit_from_blocks(
        blocks, forward, system, qubits, bits, sign, butterfly, target_gateset
    )


class HardwareOTOCRunner:
    """Generates and runs OTOC circuits for a list of time points.

    For each time t and initial state, the circuit prepares the measurement
    qubit in |+> or |-> and the other qubits in a random bitstring, applies
    U(t), the butterfly rotation and U(t)^dag (each block a separate
    cirq.CircuitOperation so that U^dag U is never simplified away), and
    measures X on the measurement qubit. The Loschmidt control (no butterfly)
    always runs alongside.
    """

    def __init__(
        self,
        system: SpinSystem,
        qubits: Sequence[cirq.Qid],
        times: Sequence[float],
        circuit_factory: CircuitFactory,
        butterfly_angle: float,
        butterfly_axis: Sequence[float] = (1.0, 0.0, 0.0),
        n_initial_states: int = 20,
        light_cone: bool = True,
        target_gateset: Optional[cirq.CompilationTargetGateset] = None,
        seed: Optional[int] = None,
    ):
        """Initializes the experiment and validates its inputs.

        Args:
            system: The spin system (e.g. toluene_9q(only_c_h1=True)).
            qubits: Linear chain of qubits; qubits[i] holds spin i at the start.
            times: Evolution times in seconds.
            circuit_factory: Builds U(t), e.g. trotter.swap_network_factory(dt).
            butterfly_angle, butterfly_axis: The butterfly rotation on every methyl spin.
            n_initial_states: Number of random bitstrings per time point.
            light_cone: If True, removes gates that cannot affect the result.
            target_gateset: Optional device gate set for hardware runs, e.g.
                cirq.CZTargetGateset() or
                compilation.fsim_target_gateset() (needs calibrated two-pulse fSim gates).
            seed: Seed for the random bitstrings (reproducibility).

        Raises:
            ValueError: On inconsistent inputs.
        """
        if len(qubits) != system.n_spins:
            raise ValueError(f"Need {system.n_spins} qubits, received {len(qubits)}.")
        if len(set(qubits)) != len(qubits):
            raise ValueError("Qubits must be distinct.")
        # The swap network needs a line: consecutive qubits must be neighbours on the chip.
        if any(
            hasattr(a, "is_adjacent") and not a.is_adjacent(b) for a, b in zip(qubits, qubits[1:])
        ):
            raise ValueError("Consecutive qubits must be neighbours (a line of qubits).")
        if not all(np.isfinite(t) and t >= 0 for t in times):
            raise ValueError("Times must be finite and non-negative.")
        if n_initial_states < 1:
            raise ValueError("Need at least one initial state.")
        self.system = system
        self.qubits = tuple(qubits)
        self.times = np.asarray(times, dtype=float)
        self.circuit_factory = circuit_factory
        self.butterfly = rotation_matrix(butterfly_angle, butterfly_axis)
        self.n_initial_states = n_initial_states
        self.light_cone = light_cone
        self.target_gateset = target_gateset
        self._rng = np.random.default_rng(seed)
        self._circuits: Optional[Tuple[List[cirq.Circuit], List[Dict]]] = None

    def circuits(self) -> Tuple[List[cirq.Circuit], List[Dict]]:
        """All circuits and their metadata (built once, then cached).

        Returns:
            A new list of the circuits and a new list of copies of their metadata
            dictionaries: changing either list does not change the experiment.
        """
        if self._circuits is None:
            circuits, metadata = [], []
            for k, t in enumerate(self.times):
                forward = self.circuit_factory(self.system, self.qubits, t)
                # Filtering and compiling U(t) and U(t)^dag is the expensive part and is the
                # same for all circuits of a time point.
                blocks = _evolution_blocks(
                    forward, self.system, self.qubits, self.light_cone, self.target_gateset
                )
                for state in range(self.n_initial_states):
                    bits = self._rng.integers(0, 2, size=self.system.n_spins)
                    for sign in (1, -1):
                        for with_butterfly in (True, False):
                            circuits.append(
                                _otoc_circuit_from_blocks(
                                    blocks,
                                    forward,
                                    self.system,
                                    self.qubits,
                                    bits,
                                    sign,
                                    self.butterfly if with_butterfly else None,
                                    self.target_gateset,
                                )
                            )
                            metadata.append(
                                {
                                    "time_index": k,
                                    "time": t,
                                    "state": state,
                                    "sign": sign,
                                    "butterfly": with_butterfly,
                                }
                            )
            self._circuits = (circuits, metadata)
        circuits, metadata = self._circuits
        return list(circuits), [dict(meta) for meta in metadata]

    def run(
        self,
        sampler: cirq.Sampler,
        n_repetitions: int,
        transform: Optional[Callable[[cirq.Circuit], cirq.Circuit]] = None,
    ) -> "SampledOTOCResults":
        """Executes all circuits with sampler.run_batch.

        Args:
            sampler: Any cirq.Sampler: cirq.Simulator, a noisy simulator, or a
                Quantum Engine processor sampler.
            n_repetitions: Shots per circuit.
            transform: Optional rewrite of each flat circuit right before it is
                sent, e.g. compilation.to_calibrated_fsim_form for calibrated
                two-pulse fSim gates. It must not change the unitary.

        Returns:
            The SampledOTOCResults of this run.

        Raises:
            ValueError: If n_repetitions is smaller than 1.
        """
        if n_repetitions < 1:
            raise ValueError(f"Need at least one repetition, received {n_repetitions}.")
        circuits, metadata = self.circuits()
        # Unroll the protected blocks only now, after any compilation, so that noise models
        # and devices see the individual gates.
        flat = [cirq.unroll_circuit_op(c, deep=True, tags_to_check=None) for c in circuits]
        if transform is not None:
            flat = [transform(c) for c in flat]
        batch = sampler.run_batch(flat, repetitions=n_repetitions)
        measurements = [results[0].measurements[MEASUREMENT_KEY][:, 0] for results in batch]
        return SampledOTOCResults(self.times, measurements, metadata)


class SampledOTOCResults:
    """Estimates C(t) from measured X outcomes (lazy, cached like RCSResults)."""

    def __init__(
        self, times: Sequence[float], measurements: List[np.ndarray], metadata: List[Dict]
    ):
        """Stores the measured bits of all circuits.

        Args:
            times: Evolution times in seconds.
            measurements: The measured bits of every circuit.
            metadata: One dictionary per circuit, as returned by HardwareOTOCRunner.circuits.

        Raises:
            ValueError: If measurements and metadata differ in length.
        """
        if len(measurements) != len(metadata):
            raise ValueError(
                f"Need one metadata entry per circuit: received {len(measurements)} "
                f"measurements and {len(metadata)} metadata entries."
            )
        self.times = np.asarray(times, dtype=float)
        self.measurements = measurements
        self.metadata = metadata
        self._otoc: Optional[Dict[str, np.ndarray]] = None

    def otoc(self) -> Dict[str, np.ndarray]:
        """C(t), the Loschmidt echo and the normalized OTOC, with standard errors.

        The two circuits of an initial state (measurement qubit in |+> and in |->)
        are averaged first, which cancels the offset of an asymmetric readout error.
        The standard error is the one of the mean over the initial states; it is
        NaN if there is only one. The normalized OTOC is the ratio of the two means;
        its error treats the OTOC and the echo of an initial state as a pair. Where
        the echo is zero (smaller than 1e-12 in magnitude), the normalized OTOC and
        its error are NaN.

        Returns:
            Dict with arrays "times", "otoc", "otoc_err", "loschmidt",
            "loschmidt_err", "otoc_normalized" and "otoc_normalized_err".
        """
        if self._otoc is None:
            # (time index, butterfly) -> initial state -> sign * <X> of its circuits
            samples: Dict[Tuple[int, bool], Dict[int, List[float]]] = {}
            for bits, meta in zip(self.measurements, self.metadata):
                x_expectation = 1.0 - 2.0 * np.mean(bits)  # bit 0 -> X = +1, bit 1 -> X = -1
                by_state = samples.setdefault((meta["time_index"], meta["butterfly"]), {})
                by_state.setdefault(meta["state"], []).append(meta["sign"] * x_expectation)

            def mean_and_error(values: np.ndarray) -> Tuple[float, float]:
                error = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
                return values.mean(), error

            rows = []
            for k in range(len(self.times)):
                with_butterfly, without = samples[(k, True)], samples[(k, False)]
                # One value per initial state, in the same order for both quantities.
                otoc = np.array(
                    [np.mean(with_butterfly[state]) for state in sorted(with_butterfly)]
                )
                echo = np.array([np.mean(without[state]) for state in sorted(without)])
                paired = sorted(with_butterfly) == sorted(without)
                (otoc_mean, otoc_err), (echo_mean, echo_err) = (
                    mean_and_error(otoc),
                    mean_and_error(echo),
                )
                ratio, ratio_err = np.nan, np.nan
                if abs(echo_mean) > _ZERO_ECHO_TOLERANCE:
                    ratio = otoc_mean / echo_mean
                    if (
                        paired
                    ):  # the ratio of two means, linearized: deviations of otoc - ratio * echo
                        ratio_err = mean_and_error((otoc - ratio * echo) / echo_mean)[1]
                rows.append((otoc_mean, otoc_err, echo_mean, echo_err, ratio, ratio_err))
            columns = np.array(rows, dtype=float).reshape(len(self.times), 6).T
            names = (
                "otoc",
                "otoc_err",
                "loschmidt",
                "loschmidt_err",
                "otoc_normalized",
                "otoc_normalized_err",
            )
            self._otoc = {"times": self.times, **dict(zip(names, columns))}
        return {
            name: values.copy() for name, values in self._otoc.items()
        }  # the cache stays untouched

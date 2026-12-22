# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import Dict, Optional
import cirq
from nmrotoc.dataclasses import NMROTOCExperiment, OTOCCircuitObj
import pathlib
from typing import List, Literal, Sequence, Tuple
import numpy as np
from nmrotoc.chem.spin_system import SpinSystem, rotation_matrix
from nmrotoc.circuits.compilation import inverse_keeping_tags
from nmrotoc.circuits.gates import X
from nmrotoc.circuits.trotter import ForwardEvolution


def make_butterfly_circuit(
    experiment: NMROTOCExperiment,
    qubit_id_refs: Dict,
) -> cirq.Circuit:
    """Makes butterfly circuit for OTOC experiment, accounting for qubit rearrangement

    Args:
        experiment: data container for OTOC experiment. Needs to have bfly_ids
            set, and either bfly_gate or bfly_gate_list
        qubit_id_refs: double_ended dictionary mapping between spin indices and
            the qubits they are mapped to.
    """
    if experiment.bfly_gate_list is not None:
        butterfly = cirq.Circuit(
            [
                gate(qubit_id_refs[idx])
                for gate, idx in zip(experiment.bfly_gate_list, experiment.bfly_ids)
            ]
        )
    elif experiment.bfly_gate is not None:
        butterfly = cirq.Circuit(
            [experiment.bfly_gate(qubit_id_refs[idx]) for idx in experiment.bfly_ids]
        )
    else:
        raise ValueError("Either bfly_gate or bfly_gate_list needs to be defined")
    return butterfly


def make_OTOC_circuit(
    circuit_obj: OTOCCircuitObj, prep_circuit: Optional[cirq.Circuit] = None
):
    """Constructs the full OTOC circuit.

    This function assembles the complete Out-of-Time-Order Correlator (OTOC)
    circuit, including state preparation, unitary evolution, butterfly
    perturbation, and measurement basis change.

    Args:
        circuit_obj: An OTOCCircuitObj containing the unitary evolution,
            butterfly perturbation, measurement diagonalization, and
            measurement qubit.
        prep_circuit: An optional circuit for state preparation. If not
            provided, it defaults to the `prep_circuit` in `circuit_obj`.
            If `circuit_obj.prep_circuit` is also None, no state preparation
            is performed.

    Returns:
        A cirq.Circuit representing the full OTOC circuit.
    """

    if circuit_obj.inverse_unitary is not None:
        inverse_unitary = circuit_obj.inverse_unitary
    else:
        inverse_unitary = cirq.inverse(circuit_obj.unitary)

    if prep_circuit is None:
        if circuit_obj.prep_circuit is not None:
            prep_circuit = circuit_obj.prep_circuit
        else:
            prep_circuit = []

    OTOC_circuit = cirq.Circuit(
        [
            [prep_circuit if prep_circuit else []],
            circuit_obj.measurement_diagonalization.on(
                circuit_obj.measurement_qubit
            ),  # Change to appropriate basis so we get a signal
            circuit_obj.unitary,
            circuit_obj.butterfly,
            inverse_unitary,
            cirq.inverse(circuit_obj.measurement_diagonalization).on(
                circuit_obj.measurement_qubit
            ),  # Change to appropriate basis so we get a signal
        ]
    )
    return OTOC_circuit


# OTOC tools for the circuits of the molecular NMR-OTOC experiment (arXiv:2510.19550):
#   - light_cone_filter: exact double-sided light-cone pruning.
#   - circuit_otoc: noiseless OTOC of a circuit, to measure the Trotter error against the
#     exact reference.
#   - load_circuits: pre-built circuits from Cirq JSON or OpenQASM files.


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
        factors_x = [X if k == m else np.eye(2) for k in range(n)]
        v, x = np.ones((1, 1)), np.ones((1, 1))
        for fv, fx in zip(factors_v, factors_x):
            v, x = np.kron(v, fv), np.kron(x, fx)
        w = u.conj().T @ v @ u
        return float(np.trace(x @ w @ x @ w.conj().T).real / 2**n)

    simulator = cirq.Simulator(dtype=np.complex128)
    backward = inverse_keeping_tags(forward.circuit)
    rng = np.random.default_rng(seed)

    def evolve(circuit, state):
        if not list(circuit.all_operations()):
            return state
        return simulator.simulate(
            circuit, initial_state=state, qubit_order=qubits
        ).final_state_vector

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
        psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        psi /= np.linalg.norm(psi)
        phi = apply_w(psi, rotation.conj().T)
        phi = apply_1q(phi, X, m)
        phi = apply_w(phi, rotation)
        total += np.vdot(apply_1q(psi, X, m), phi).real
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

# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import itertools

import cirq
import cirq_google
import numpy as np
import pytest

import nmrotoc.chem.spin_system as spin_system
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.circuits.otocs as otocs
import nmrotoc.circuits.trotter as trotter
import nmrotoc.dataclasses as nmrotoc_dataclasses
import nmrotoc.hardware.runner as runner

DT = toluene_9q.TOLUENE_TROTTER_STEP_S
THETA = toluene_9q.TOLUENE_BUTTERFLY_ANGLE
AXIS = spin_system.BUTTERFLY_AXIS
QUBITS = cirq.LineQubit.range(9)


def _toluene():
    return toluene_9q.toluene_9q(only_c_h1=True)


def _two_qubit_ops(circuit):
    return [op for op in circuit.all_operations() if len(op.qubits) == 2]


def test_trotter_otoc_regression():
    """Noiseless Trotter OTOC at the first six NMR time points (RMSE to exact: about 0.05)."""
    system = _toluene()
    values = [
        otocs.circuit_otoc(
            trotter.swap_network_trotter_circuit(system, QUBITS, DT, k), system, QUBITS, THETA, AXIS
        )
        for k in range(1, 7)
    ]
    np.testing.assert_allclose(values, [0.9710, 0.7818, 0.5804, 0.5623, 0.5826, 0.5592], atol=1e-3)


def test_light_cone_filter_is_exact_and_matches_methods_gate_count():
    """Filtering keeps the OTOC unchanged; 5 steps keep 540 two-qubit gates, as in the Methods."""
    system = _toluene()
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 5)
    butterfly = [forward.final_qubits[b] for b in system.butterfly]
    fw, bw = otocs.light_cone_filter(forward.circuit, QUBITS[0], butterfly)
    assert len(_two_qubit_ops(fw)) + len(_two_qubit_ops(bw)) == 540

    rotation = spin_system.rotation_matrix(THETA, AXIS)
    v = np.ones((1, 1))
    x = np.ones((1, 1))
    for k in range(9):
        v = np.kron(v, rotation if QUBITS[k] in butterfly else np.eye(2))
        x = np.kron(x, np.array([[0, 1], [1, 0]]) if k == 0 else np.eye(2))
    kwargs = dict(qubit_order=QUBITS, qubits_that_should_be_present=QUBITS)
    w = bw.unitary(**kwargs) @ v @ fw.unitary(**kwargs)
    filtered = np.trace(x @ w @ x @ w.conj().T).real / 2**9
    assert filtered == pytest.approx(
        otocs.circuit_otoc(forward, system, QUBITS, THETA, AXIS), abs=1e-9
    )


def test_circuit_otoc_rejects_unknown_method_and_zero_states():
    system = _toluene()
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 1)
    with pytest.raises(ValueError, match="Unknown method"):
        otocs.circuit_otoc(forward, system, QUBITS, THETA, AXIS, method="mps")
    with pytest.raises(ValueError, match="at least one random state"):
        otocs.circuit_otoc(forward, system, QUBITS, THETA, AXIS, n_states=0)


@pytest.mark.parametrize("kind", ["swap_network", "seed"])
def test_circuit_otoc_typicality_agrees_with_dense(kind):
    """Random states against the full trace, with the spins in the initial and reversed order."""
    system = _toluene()
    if kind == "swap_network":
        forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 3)
    else:
        forward = trotter.alphaevolve_seed_factory(n_trotter_steps=1)(system, QUBITS, 2 * DT)
        assert forward.final_qubits == tuple(reversed(QUBITS))
    dense = otocs.circuit_otoc(forward, system, QUBITS, THETA, AXIS, method="dense")
    assert 0.5 < dense < 0.6
    n_states = 8
    estimate = otocs.circuit_otoc(
        forward, system, QUBITS, THETA, AXIS, method="typicality", n_states=n_states, seed=0
    )
    # For a Haar-random state and A = X W X W^dag, Var <psi|A|psi> <= (1 - C^2) / (2^n + 1) with
    # C = Tr A / 2^n. The tolerance is three standard deviations of the mean of n_states values.
    sigma = np.sqrt((1 - dense**2) / ((2**9 + 1) * n_states))
    assert abs(estimate - dense) < 3 * sigma < 0.04
    again = otocs.circuit_otoc(
        forward, system, QUBITS, THETA, AXIS, method="typicality", n_states=n_states, seed=0
    )
    assert again == pytest.approx(estimate, abs=1e-12)  # the seed fixes the states
    # With the empty circuit the butterfly commutes with the measured X: exactly 1 for every state.
    empty = trotter.ForwardEvolution(cirq.Circuit(), tuple(QUBITS))
    assert otocs.circuit_otoc(
        empty, system, QUBITS, THETA, AXIS, method="typicality", n_states=1, seed=0
    ) == pytest.approx(1.0, abs=1e-12)


def test_load_circuits_json_round_trip(tmp_path):
    """Pre-built circuits (e.g. AlphaEvolve output) load from Cirq JSON."""
    q = cirq.LineQubit.range(3)
    loaded = [cirq.Circuit(cirq.CZ(q[0], q[1])), cirq.Circuit(cirq.H(q[2]), cirq.CZ(q[1], q[2]))]
    path = tmp_path / "circuits.json"
    cirq.to_json(loaded, path)
    assert otocs.load_circuits(str(path)) == loaded


def test_load_circuits_qasm(tmp_path):
    """An OpenQASM 2 file with one CZ gate loads as a circuit with one operation."""
    pytest.importorskip("ply")  # cirq reads OpenQASM with it
    path = tmp_path / "circuit.qasm"
    path.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncz q[0],q[1];\n')
    (circuit,) = otocs.load_circuits(str(path))
    assert len(list(circuit.all_operations())) == 1


def test_load_circuits_rejects_unknown_type(tmp_path):
    """Files other than .json and .qasm raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported circuit file"):
        otocs.load_circuits(str(tmp_path / "circuit.txt"))


def test_load_circuits_accepts_upper_case_suffix_and_rejects_other_objects(tmp_path):
    circuit = cirq.Circuit(cirq.CZ(*cirq.LineQubit.range(2)))
    cirq.to_json(circuit.freeze(), tmp_path / "CIRCUIT.JSON")
    assert otocs.load_circuits(str(tmp_path / "CIRCUIT.JSON")) == [circuit]
    cirq.to_json([circuit, cirq.X], tmp_path / "mixed.json")
    with pytest.raises(ValueError, match="not Cirq circuits"):
        otocs.load_circuits(str(tmp_path / "mixed.json"))


# The two-pulse fSim tag exists in cirq_google from Cirq 1.7 on.
requires_two_pulse_fsim = pytest.mark.skipif(
    not hasattr(cirq_google, "TwoPulseFSimTag"),
    reason="needs cirq_google.TwoPulseFSimTag (Cirq 1.7 or later)",
)


@requires_two_pulse_fsim
def test_otoc_circuit_matches_make_otoc_circuit_for_every_initial_state():
    """For each basis state, build_otoc_circuit (without light cone) and make_OTOC_circuit give
    the same signed <X> of the measurement spin, and the mean over all states is circuit_otoc."""
    n, dt, theta = 5, 0.4, 1.3
    rng = np.random.default_rng(8)
    dq, zz = np.triu(rng.normal(size=(n, n)), 1), np.zeros((n, n))
    dq[0, :] = 0.0
    zz[0, 1] = rng.normal()  # the measurement spin couples only to spin 1, as in the molecules
    system = spin_system.SpinSystem(
        tuple(f"s{i}" for i in range(n)), 0, (n - 2, n - 1), dq + dq.T, zz + zz.T
    )
    qubits = cirq.LineQubit.range(n)
    m_qubit = qubits[system.measurement]
    forward = trotter.swap_network_trotter_circuit(system, qubits, dt, 2, "fsim")
    rotation = spin_system.rotation_matrix(theta, AXIS)

    experiment = spin_system.to_experiment(system)
    experiment.bfly_gate = cirq.MatrixGate(rotation)
    circuit_obj = nmrotoc_dataclasses.OTOCCircuitObj(
        unitary=forward.circuit,
        butterfly=otocs.make_butterfly_circuit(experiment, dict(enumerate(forward.final_qubits))),
        measurement_diagonalization=cirq.H,
        measurement_qubit=qubits[experiment.msmt_id],
        qubits=list(qubits),
    )
    simulator = cirq.Simulator(dtype=np.complex128)

    def signed_x(circuit, sign):
        # Both circuits end with H on the measurement qubit, so Z there is X before it.
        (value,) = simulator.simulate_expectation_values(
            circuit, observables=[cirq.Z(m_qubit)], qubit_order=qubits
        )
        return sign * value.real

    values = []
    for bits in itertools.product((0, 1), repeat=n):
        sign = -1 if bits[system.measurement] else 1  # |-> or |+> on the measurement qubit
        prep = cirq.Circuit(cirq.X(q) for q, bit in zip(qubits, bits) if bit)
        theirs = signed_x(otocs.make_OTOC_circuit(circuit_obj, prep), sign)
        ours = runner.build_otoc_circuit(
            forward, system, qubits, bits, sign, rotation, light_cone=False
        )
        ours = cirq.drop_terminal_measurements(
            cirq.unroll_circuit_op(ours, deep=True, tags_to_check=None)
        )
        assert signed_x(ours, sign) == pytest.approx(theirs, abs=1e-9)
        values.append(theirs)
    assert np.ptp(values) > 0.01  # the states differ, so the comparison is state by state
    exact_trace = otocs.circuit_otoc(forward, system, qubits, theta, AXIS, method="dense")
    assert np.mean(values) == pytest.approx(exact_trace, abs=1e-9)

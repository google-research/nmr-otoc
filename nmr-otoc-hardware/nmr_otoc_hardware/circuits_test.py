# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import cirq
import cirq_google
import numpy as np
import pytest
import scipy.linalg

import nmr_otoc_hardware.circuits as circuits
import nmr_otoc_hardware.molecules as molecules
import nmr_otoc_hardware.spin_system as spin_system

# ------ Tests for circuits.py ------
# The 9Q swap network against the paper (18 layers and 58 gates per Trotter step,
# conditional phases 1.02 / 2.04 rad as in SI VIII.E, 540 gates after the light cone as in the
# Methods), convergence to the exact evolution, equality of the three gate sets, the
# exactness of the light-cone filter, the 15Q placeholder and loading circuits from files.

DT = molecules.TOLUENE_TROTTER_STEP_S
THETA = molecules.TOLUENE_BUTTERFLY_ANGLE
AXIS = molecules.BUTTERFLY_AXIS
QUBITS = cirq.LineQubit.range(9)


def _toluene():
    return molecules.toluene_9q(only_c_h1=True)


def _two_qubit_ops(circuit):
    return [op for op in circuit.all_operations() if len(op.qubits) == 2]


def test_one_trotter_step_matches_fig_s49():
    """One step: 18 layers (13C-H1, 2 x 8 network layers, 13C-H1) and 2 + 2 x 28 gates."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1)
    assert len(forward.circuit) == 18
    assert len(_two_qubit_ops(forward.circuit)) == 58
    assert forward.final_qubits == tuple(QUBITS)  # two passes restore the order


def test_c_h1_conditional_phases_match_si():
    """Composite-fSim 13C-H1 gates: 1.02 rad at both ends, 2.04 rad in between, as in SI VIII.E."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 3, gate_set="fsim")
    phases = [abs(op.gate.phi) for op in forward.circuit.all_operations()
              if isinstance(op.gate, cirq.FSimGate) and op.gate.theta == 0]
    np.testing.assert_allclose(phases, [1.0186, 2.0372, 2.0372, 1.0186], atol=1e-3)


@pytest.mark.parametrize("gate_set", ["fsim", "cz"])
def test_gate_sets_have_the_same_unitary(gate_set):
    system = _toluene()
    reference = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 2).circuit.unitary(qubit_order=QUBITS)
    other = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 2, gate_set).circuit
    assert cirq.equal_up_to_global_phase(other.unitary(qubit_order=QUBITS), reference, atol=1e-6)


def test_fsim_gates_are_tagged_for_two_pulse_implementation():
    """Every fSim gate carries TwoPulseFSimTag, and the Quantum Engine serializer marks it."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim")
    fsim_ops = [op for op in forward.circuit.all_operations() if isinstance(op.gate, cirq.FSimGate)]
    assert len(fsim_ops) == 58
    assert all(circuits.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
    message = cirq_google.CIRCUIT_SERIALIZER.serialize(cirq.Circuit(fsim_ops[0]))
    assert "translate_to_two_pulse: true" in str(message)


def test_inverse_keeping_tags():
    """cirq.inverse drops tags; inverse_keeping_tags keeps them and still inverts U."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    backward = circuits.inverse_keeping_tags(forward)
    fsim_ops = [op for op in backward.all_operations() if isinstance(op.gate, cirq.FSimGate)]
    assert all(circuits.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
    identity = cirq.Circuit(forward, backward).unitary(qubit_order=QUBITS)
    assert cirq.equal_up_to_global_phase(identity, np.eye(2 ** 9), atol=1e-8)


def test_two_qubit_gate_inventory_of_deepest_circuit():
    """Deepest 9Q circuit: 540 fSim gates, 31 distinct (pair, angles) in U and 31 more in U^dag."""
    system = _toluene()
    forward = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 5, "fsim")
    fw, bw = circuits.light_cone_filter(forward.circuit, QUBITS[0],
                                        [forward.final_qubits[b] for b in system.butterfly])
    inventory = circuits.two_qubit_gate_inventory([fw, bw])
    assert sum(inventory.values()) == 540
    assert len(circuits.two_qubit_gate_inventory([fw])) == 31
    assert len(inventory) == 62


def test_two_qubit_gate_inventory_identifies_equal_gates():
    """The qubit order, CZ against FSim(0, pi) and numerical noise do not make a gate distinct."""
    a, b = cirq.LineQubit.range(2)
    same = [cirq.CZ(a, b), cirq.CZ(b, a), (cirq.CZ ** -1).on(a, b), cirq.FSimGate(0, np.pi).on(a, b),
            cirq.FSimGate(0, np.pi - 1e-9).on(b, a)]
    assert circuits.two_qubit_gate_inventory([cirq.Circuit(same)]) == {(a, b, 0.0, -3.141593): 5}
    assert circuits.two_qubit_gate_inventory([cirq.Circuit((cirq.CZ ** 1e-12).on(a, b))]) == {(a, b, 0.0, 0.0): 1}
    with pytest.raises(ValueError, match="Only fSim gates and CZ powers"):
        circuits.two_qubit_gate_inventory([cirq.Circuit(cirq.ISWAP(a, b))])


def test_calibrated_fsim_form_keeps_the_unitary_and_folds_the_angles():
    """U and U^dag of one Trotter step: same unitary, swap fSim in [0, pi/2] (tagged), CPHASE as untagged CZ**t."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    for circuit in (forward, circuits.inverse_keeping_tags(forward)):
        rewritten = circuits.to_calibrated_fsim_form(circuit)
        assert cirq.equal_up_to_global_phase(rewritten.unitary(qubit_order=QUBITS),
                                             circuit.unitary(qubit_order=QUBITS), atol=1e-7)
        fsim_ops = [op for op in rewritten.all_operations() if isinstance(op.gate, cirq.FSimGate)]
        cz_ops = [op for op in rewritten.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
        assert len(fsim_ops) == 56 and len(cz_ops) == 2
        assert len(fsim_ops) + len(cz_ops) == len(_two_qubit_ops(rewritten)) == 58
        assert all(0 < op.gate.theta <= np.pi / 2 + 1e-9 for op in fsim_ops)
        assert all(0 < op.gate.phi % (2 * np.pi) <= np.pi + 1e-9 for op in fsim_ops)
        assert all(circuits.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
        assert all(not op.tags for op in cz_ops)
        assert all(-1.0 <= op.gate.exponent < 0.0 for op in cz_ops)


def test_calibrated_fsim_form_lets_the_inverse_reuse_the_calibrations():
    """After the rewrite U^dag uses the same 30 gates as U (29 swap fSim + 1 CZ-power CPHASE), not 62."""
    system = _toluene()
    forward = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 5, "fsim")
    fw, bw = circuits.light_cone_filter(forward.circuit, QUBITS[0],
                                        [forward.final_qubits[b] for b in system.butterfly])
    unit = 2 * abs(system.zz[0, 1]) * DT  # conditional phase of the half-step 13C-H1 gate
    rewritten = [circuits.to_calibrated_fsim_form(c, angle_resolution=1e-4 * np.pi, cphase_unit=unit)
                 for c in (fw, bw)]

    def distinct(circuit):  # unordered qubit pair and angles (via two_qubit_gate_inventory)
        return {(frozenset((q0, q1)), theta, phi)
                for (q0, q1, theta, phi) in circuits.two_qubit_gate_inventory([circuit], decimals=6)}

    assert distinct(rewritten[0]) == distinct(rewritten[1])
    # 29 swap gates on seven pairs plus a single CPHASE (CZ**-t): the 2.04 rad gates are two 1.02 rad gates.
    assert len(distinct(rewritten[0])) == 30
    cphases = {phi for _, theta, phi in distinct(rewritten[0]) if theta == 0}
    assert cphases == {round(unit, 6)}
    assert unit == pytest.approx(1.0186, abs=1e-4)
    cz_ops = [op for c in rewritten for op in c.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 18  # 9 in U and 9 in U^dag (1.02 rad at ends, 2 x 1.02 rad in between)
    assert all(not op.tags and op.gate.exponent == pytest.approx(-unit / np.pi) for op in cz_ops)


@pytest.mark.parametrize("theta, phi", [(-0.7, np.pi), (2.4, -np.pi), (-2.4, np.pi), (0.0, -1.02),
                                        (0.0, 2.04), (0.0, -2.04), (np.pi / 2, np.pi)])
def test_calibrated_fsim_form_single_gates(theta, phi):
    """The identities for a negative theta, theta > pi/2, a negative and a doubled CPHASE."""
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.FSimGate(theta, phi).on(a, b).with_tags(circuits.two_pulse_fsim_tag()))
    rewritten = circuits.to_calibrated_fsim_form(circuit, cphase_unit=1.02)
    assert cirq.equal_up_to_global_phase(rewritten.unitary(qubit_order=[a, b]),
                                         circuit.unitary(qubit_order=[a, b]), atol=1e-7)
    two_q = _two_qubit_ops(rewritten)
    assert len(two_q) == (2 if abs(phi) == 2.04 else 1)
    if theta == 0.0:
        assert all(isinstance(op.gate, cirq.CZPowGate) and not op.tags for op in two_q)
        assert all(op.gate.exponent == pytest.approx(-1.02 / np.pi) for op in two_q)
    else:
        assert all(isinstance(op.gate, cirq.FSimGate) and circuits.two_pulse_fsim_tag() in op.tags for op in two_q)
        assert all(0 < op.gate.theta <= np.pi / 2 + 1e-9 and 0 < op.gate.phi % (2 * np.pi) <= np.pi + 1e-9
                   for op in two_q)


def test_fsim_gate_set_supports_tardis1_phase():
    """With dq_phase = pi/2 the fsim decomposition still equals the exact unitary."""
    system = _toluene()
    tardis1 = spin_system.SpinSystem(system.labels, 0, system.butterfly, system.dq, system.zz, np.pi / 2)
    exact = circuits.swap_network_trotter_circuit(tardis1, QUBITS, DT, 1).circuit.unitary(qubit_order=QUBITS)
    fsim = circuits.swap_network_trotter_circuit(tardis1, QUBITS, DT, 1, "fsim").circuit.unitary(qubit_order=QUBITS)
    assert cirq.equal_up_to_global_phase(fsim, exact, atol=1e-6)


def test_trotter_circuit_converges_to_exact_evolution():
    """First-order convergence to exp(-iHt): doubling the steps halves the error (all pairs covered)."""
    system = _toluene()
    exact = scipy.linalg.expm(-1j * DT * system.hamiltonian(dense=True))

    def distance(n_steps):
        u = circuits.swap_network_trotter_circuit(system, QUBITS, DT / n_steps, n_steps).circuit.unitary(
            qubit_order=QUBITS)
        overlap = np.trace(exact.conj().T @ u) / exact.shape[0]
        return np.linalg.norm(u * np.exp(-1j * np.angle(overlap)) - exact, 2)

    errors = [distance(n) for n in (2, 4, 8)]
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    np.testing.assert_allclose(ratios, 2.0, atol=0.1)  # first order: error ~ 1 / n_steps


def test_trotter_otoc_regression():
    """Noiseless Trotter OTOC at the first six NMR time points (RMSE to exact: about 0.05)."""
    system = _toluene()
    values = [circuits.circuit_otoc(circuits.swap_network_trotter_circuit(system, QUBITS, DT, k),
                                    system, QUBITS, THETA, AXIS) for k in range(1, 7)]
    np.testing.assert_allclose(values, [0.9710, 0.7818, 0.5804, 0.5623, 0.5826, 0.5592], atol=1e-3)


def test_light_cone_filter_is_exact_and_matches_methods_gate_count():
    """Filtering keeps the OTOC unchanged; 5 steps keep 540 two-qubit gates, as in the Methods."""
    system = _toluene()
    forward = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 5)
    butterfly = [forward.final_qubits[b] for b in system.butterfly]
    fw, bw = circuits.light_cone_filter(forward.circuit, QUBITS[0], butterfly)
    assert len(_two_qubit_ops(fw)) + len(_two_qubit_ops(bw)) == 540

    rotation = spin_system.rotation_matrix(THETA, AXIS)
    v = np.ones((1, 1))
    x = np.ones((1, 1))
    for k in range(9):
        v = np.kron(v, rotation if QUBITS[k] in butterfly else np.eye(2))
        x = np.kron(x, np.array([[0, 1], [1, 0]]) if k == 0 else np.eye(2))
    kwargs = dict(qubit_order=QUBITS, qubits_that_should_be_present=QUBITS)
    w = bw.unitary(**kwargs) @ v @ fw.unitary(**kwargs)
    filtered = np.trace(x @ w @ x @ w.conj().T).real / 2 ** 9
    assert filtered == pytest.approx(circuits.circuit_otoc(forward, system, QUBITS, THETA, AXIS), abs=1e-9)


def test_swap_network_validation():
    with pytest.raises(ValueError, match="only couple to spin 1"):
        circuits.swap_network_trotter_circuit(molecules.toluene_9q(), QUBITS, DT, 1)  # all C-H couplings
    with pytest.raises(ValueError, match="Need 9 qubits"):
        circuits.swap_network_trotter_circuit(_toluene(), QUBITS[:8], DT, 1)
    with pytest.raises(ValueError, match="not a multiple"):
        circuits.swap_network_factory(DT)(_toluene(), QUBITS, 0.5 * DT)


def test_alphaevolve_seed_circuit_is_a_reversed_trotter_step():
    """Seed circuit: CZ gates only, and for one step U = (qubit reversal) x Trotter step."""
    rng = np.random.default_rng(3)
    n = 4
    dq = np.triu(rng.normal(scale=300, size=(n, n)), 1)
    dq[0] = 0
    zz = np.zeros((n, n))
    zz[0, 1:] = rng.normal(scale=300, size=n - 1)
    system = spin_system.SpinSystem(tuple("abcd"), 0, (3,), dq + dq.T, zz + zz.T, np.pi / 2)
    t = 1e-5  # short time: Trotter error is small
    circuit = circuits.alphaevolve_seed_circuit(t, 1, system.dq, system.zz, np.zeros(n))
    assert all(isinstance(op.gate, cirq.CZPowGate) for op in _two_qubit_ops(circuit))
    qubits = cirq.LineQubit.range(n)
    reverse = cirq.unitary(cirq.QubitPermutationGate([3, 2, 1, 0]))
    exact = reverse @ scipy.linalg.expm(-1j * t * system.hamiltonian(dense=True))
    u = circuit.unitary(qubit_order=qubits)
    overlap = abs(np.trace(exact.conj().T @ u)) / 2 ** n
    assert overlap == pytest.approx(1.0, abs=1e-4)


def test_alphaevolve_seed_factory_for_dmbp():
    """One seed step for DMBP: within the 792-CZ budget after light-cone filtering, order reversed."""
    system = molecules.dmbp_15q()
    qubits = cirq.LineQubit.range(15)
    forward = circuits.alphaevolve_seed_factory(n_trotter_steps=1)(system, qubits, 2e-3)
    assert forward.final_qubits == tuple(reversed(qubits))
    fw, bw = circuits.light_cone_filter(forward.circuit, qubits[0],
                                        [forward.final_qubits[b] for b in system.butterfly])
    n_cz = sum(isinstance(op.gate, cirq.CZPowGate) for op in cirq.Circuit(fw, bw).all_operations())
    assert n_cz <= 792


def test_alphaevolve_seed_rejects_negative_time_and_missing_steps():
    zero = np.zeros((2, 2))
    with pytest.raises(ValueError, match="evolution time"):
        circuits.alphaevolve_seed_circuit(-1e-3, 1, zero, zero, np.zeros(2))
    for n_steps in (-1, 0):  # zero steps cannot cover t > 0
        with pytest.raises(ValueError, match="Trotter step"):
            circuits.alphaevolve_seed_circuit(1e-3, n_steps, zero, zero, np.zeros(2))
    assert circuits.alphaevolve_seed_circuit(0.0, 0, zero, zero, np.zeros(2)) == cirq.Circuit()
    with pytest.raises(ValueError, match="Trotter step"):
        circuits.alphaevolve_seed_factory(n_trotter_steps=0)
    with pytest.raises(ValueError, match="evolution time"):
        circuits.alphaevolve_seed_factory()(_toluene(), QUBITS, -DT)


def test_circuit_otoc_rejects_unknown_method_and_zero_states():
    system = _toluene()
    forward = circuits.swap_network_trotter_circuit(system, QUBITS, DT, 1)
    with pytest.raises(ValueError, match="Unknown method"):
        circuits.circuit_otoc(forward, system, QUBITS, THETA, AXIS, method="mps")
    with pytest.raises(ValueError, match="at least one random state"):
        circuits.circuit_otoc(forward, system, QUBITS, THETA, AXIS, n_states=0)


def test_load_circuits_json_round_trip(tmp_path):
    """Pre-built circuits (e.g. AlphaEvolve output) load from Cirq JSON."""
    q = cirq.LineQubit.range(3)
    loaded = [cirq.Circuit(cirq.CZ(q[0], q[1])), cirq.Circuit(cirq.H(q[2]), cirq.CZ(q[1], q[2]))]
    path = tmp_path / "circuits.json"
    cirq.to_json(loaded, path)
    assert circuits.load_circuits(str(path)) == loaded


def test_load_circuits_qasm(tmp_path):
    """An OpenQASM 2 file with one CZ gate loads as a circuit with one operation."""
    path = tmp_path / "circuit.qasm"
    path.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncz q[0],q[1];\n')
    (circuit,) = circuits.load_circuits(str(path))
    assert len(list(circuit.all_operations())) == 1


def test_load_circuits_rejects_unknown_type(tmp_path):
    """Files other than .json and .qasm raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported circuit file"):
        circuits.load_circuits(str(tmp_path / "circuit.txt"))


def test_load_circuits_accepts_upper_case_suffix_and_rejects_other_objects(tmp_path):
    circuit = cirq.Circuit(cirq.CZ(*cirq.LineQubit.range(2)))
    cirq.to_json(circuit.freeze(), tmp_path / "CIRCUIT.JSON")
    assert circuits.load_circuits(str(tmp_path / "CIRCUIT.JSON")) == [circuit]
    cirq.to_json([circuit, cirq.X], tmp_path / "mixed.json")
    with pytest.raises(ValueError, match="not Cirq circuits"):
        circuits.load_circuits(str(tmp_path / "mixed.json"))


def test_dynamical_decoupling_keeps_the_unitary_and_the_two_qubit_gates():
    """One Trotter step in calibrated form: same unitary, same fSim gates, pulses on the idle 13C qubit."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    calibrated = circuits.to_calibrated_fsim_form(forward)
    decoupled = circuits.with_dynamical_decoupling(calibrated)
    assert cirq.equal_up_to_global_phase(decoupled.unitary(qubit_order=QUBITS),
                                         calibrated.unitary(qubit_order=QUBITS), atol=1e-6)
    assert sorted(map(repr, _two_qubit_ops(decoupled))) == sorted(map(repr, _two_qubit_ops(calibrated)))
    assert not any(isinstance(op.gate, cirq.IdentityGate) for op in decoupled.all_operations())
    pulses = [op for op in decoupled.all_operations()
              if op.qubits == (QUBITS[0],) and isinstance(op.gate, cirq.XPowGate)]
    assert len(pulses) >= 10


def test_dynamical_decoupling_with_spacing_lowers_the_pulse_rate_of_one_qubit():
    """One Trotter step in hardware form: a spacing on the 13C qubit keeps the unitary and the pulses of
    the other qubits, puts no pulse into a two-qubit layer and leaves fewer pulses on the 13C qubit."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    separated = circuits.separate_single_qubit_moments(circuits.to_calibrated_fsim_form(forward))

    def pulses(circuit, qubit):
        return [(k, op) for k, moment in enumerate(circuit) for op in moment
                if op.qubits == (qubit,) and op not in separated[k]]

    every = circuits.with_dynamical_decoupling(separated, spacing={})
    assert len(pulses(every, QUBITS[0])) >= 10
    for n in (2, 3):
        spaced = circuits.with_dynamical_decoupling(separated, spacing={QUBITS[0]: n})
        assert cirq.equal_up_to_global_phase(spaced.unitary(qubit_order=QUBITS),
                                             separated.unitary(qubit_order=QUBITS), atol=1e-6)
        assert sorted(map(repr, _two_qubit_ops(spaced))) == sorted(map(repr, _two_qubit_ops(separated)))
        assert not any(len(op.qubits) == 2 for k, _ in pulses(spaced, QUBITS[0]) for op in spaced[k])
        assert all(pulses(spaced, q) == pulses(every, q) for q in QUBITS[1:])
        count = len(pulses(spaced, QUBITS[0]))
        assert count % 2 == 0 and 0 < count <= len(pulses(every, QUBITS[0])) // n
    with pytest.raises(ValueError, match="spacing"):
        circuits.with_dynamical_decoupling(separated, spacing={QUBITS[0]: 0})


def test_separate_single_qubit_moments_keeps_the_unitary_and_the_two_qubit_layers():
    """One Trotter step with X gates on the idle 13C inside the two-qubit moments: afterwards no
    moment mixes the two kinds of gates, the two-qubit layers are the same, and so is the unitary."""
    forward = circuits.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    calibrated = circuits.to_calibrated_fsim_form(forward)
    mixed = cirq.Circuit(
        moment.with_operation(cirq.X(QUBITS[0]))
        if QUBITS[0] not in moment.qubits and any(len(op.qubits) == 2 for op in moment) else moment
        for moment in calibrated)

    def mixed_moments(circuit):
        return sum(1 for moment in circuit
                   if any(len(op.qubits) == 2 for op in moment) and any(len(op.qubits) == 1 for op in moment))

    def layers(circuit):
        return [sorted(map(repr, (op for op in moment if len(op.qubits) == 2)))
                for moment in circuit if any(len(op.qubits) == 2 for op in moment)]

    assert mixed_moments(mixed) >= 10
    separated = circuits.separate_single_qubit_moments(mixed)
    assert mixed_moments(separated) == 0
    assert layers(separated) == layers(mixed)
    assert cirq.equal_up_to_global_phase(separated.unitary(qubit_order=QUBITS),
                                         mixed.unitary(qubit_order=QUBITS), atol=1e-6)
    assert mixed_moments(circuits.with_dynamical_decoupling(separated)) == 0


@pytest.mark.parametrize("theta, phi", [(np.pi, 1.0), (-np.pi, 1.0), (np.pi, -1.0), (np.pi - 1e-12, 2.5)])
def test_calibrated_fsim_form_recognizes_a_cphase_after_folding_theta(theta, phi):
    """theta = +-pi folds to theta = 0: the gate is a CPHASE and must not keep the two-pulse tag."""
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.FSimGate(theta, phi).on(a, b).with_tags(circuits.two_pulse_fsim_tag()))
    rewritten = circuits.to_calibrated_fsim_form(circuit)
    two_q = _two_qubit_ops(rewritten)
    assert two_q and all(isinstance(op.gate, cirq.CZPowGate) and not op.tags for op in two_q)
    assert cirq.equal_up_to_global_phase(rewritten.unitary(qubit_order=[a, b]),
                                         circuit.unitary(qubit_order=[a, b]), atol=1e-7)


def test_calibrated_fsim_form_with_angles_at_the_edges():
    """Angles that are zero up to numerical noise, and rounding that would leave the allowed ranges."""
    a, b = cirq.LineQubit.range(2)
    tag = circuits.two_pulse_fsim_tag()

    def rewrite(theta, phi, **kwargs):
        circuit = cirq.Circuit(cirq.FSimGate(theta, phi).on(a, b).with_tags(tag))
        return circuit, circuits.to_calibrated_fsim_form(circuit, **kwargs)

    circuit, rewritten = rewrite(0.5, -1e-12)  # phi numerically zero from below: no error, phi = 0
    (gate,) = _two_qubit_ops(rewritten)
    assert gate.gate.phi == 0 and tag in gate.tags
    assert cirq.equal_up_to_global_phase(rewritten.unitary(qubit_order=[a, b]),
                                         circuit.unitary(qubit_order=[a, b]), atol=1e-7)

    assert not list(rewrite(0.0, -1e-10)[1].all_operations())  # a negligible CPHASE leaves nothing behind

    _, rewritten = rewrite(1e-5, np.pi, angle_resolution=1e-4 * np.pi)  # theta rounds to 0: a CZ, no tag
    (gate,) = _two_qubit_ops(rewritten)
    assert gate.gate == cirq.CZ and not gate.tags

    # A grid that does not contain pi/2 and pi: rounding stops at these values.
    _, rewritten = rewrite(np.pi / 2, np.pi, angle_resolution=1e-4)
    (gate,) = _two_qubit_ops(rewritten)
    assert gate.gate.theta == np.pi / 2 and gate.gate.phi == -np.pi  # phi = pi, stored by Cirq as -pi


def test_calibrated_fsim_form_validation():
    a, b = cirq.LineQubit.range(2)
    gate = cirq.FSimGate(0.0, 1.0).on(a, b)
    with pytest.raises(ValueError, match="cphase_unit"):
        circuits.to_calibrated_fsim_form(cirq.Circuit(gate), cphase_unit=0.0)
    with pytest.raises(ValueError, match="angle_resolution"):
        circuits.to_calibrated_fsim_form(cirq.Circuit(gate), angle_resolution=0.0)
    with pytest.raises(ValueError, match="flat"):
        circuits.to_calibrated_fsim_form(cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(gate))))
    with pytest.raises(ValueError, match="Measurements"):  # it would otherwise move behind the X gate
        circuits.to_calibrated_fsim_form(cirq.Circuit(cirq.X(a), cirq.measure(a, key="m"), cirq.X(a)))
    kept = circuits.to_calibrated_fsim_form(cirq.Circuit(cirq.X(a), gate, cirq.measure(a, key="m")))
    assert cirq.is_measurement(list(kept.all_operations())[-1])


def test_swap_network_rejects_inputs_it_cannot_implement():
    system = _toluene()
    zz = system.zz.copy()
    zz[2, 3] = zz[3, 2] = 500.0  # a ZZ coupling between two protons
    with_proton_zz = spin_system.SpinSystem(system.labels, 0, system.butterfly, system.dq, zz, system.dq_phase)
    with pytest.raises(ValueError, match="ZZ couplings"):
        circuits.swap_network_trotter_circuit(with_proton_zz, QUBITS, DT, 1)
    with pytest.raises(ValueError, match="negative"):
        circuits.swap_network_trotter_circuit(system, QUBITS, DT, -1)
    with pytest.raises(ValueError, match="positive"):
        circuits.swap_network_factory(0.0)
    single = spin_system.SpinSystem(("a",), 0, (), np.zeros((1, 1)), np.zeros((1, 1)), 0.0)
    with pytest.raises(ValueError, match="two spins"):
        circuits.swap_network_trotter_circuit(single, QUBITS[:1], DT, 1)


def test_two_pulse_tag_is_created_on_request():
    """Importing the module does not create the tag; the old module attribute still works."""
    assert "TWO_PULSE_FSIM" not in vars(circuits)
    assert circuits.TWO_PULSE_FSIM == circuits.two_pulse_fsim_tag() == cirq_google.TwoPulseFSimTag()

# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import collections

import cirq
import cirq_google
import numpy as np
import pytest

import nmrotoc.chem.dmbp as dmbp
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.circuits.compilation as compilation
import nmrotoc.circuits.otocs as otocs
import nmrotoc.circuits.trotter as trotter

# The two-pulse fSim tag exists in cirq_google from Cirq 1.7 on.
requires_two_pulse_fsim = pytest.mark.skipif(
    not hasattr(cirq_google, "TwoPulseFSimTag"),
    reason="needs cirq_google.TwoPulseFSimTag (Cirq 1.7 or later)",
)

DT = toluene_9q.TOLUENE_TROTTER_STEP_S

QUBITS = cirq.LineQubit.range(9)


def _toluene():
    return toluene_9q.toluene_9q(only_c_h1=True)


def _two_qubit_ops(circuit):
    return [op for op in circuit.all_operations() if len(op.qubits) == 2]


def _echo_circuit(forward, qubits, bits):
    """Bit-string preparation, U, U^dag and an X measurement of the first qubit (as for an OTOC)."""
    return cirq.Circuit(
        [cirq.X(q) for q, bit in zip(qubits[1:], bits) if bit],
        cirq.H(qubits[0]),
        forward,
        compilation.inverse_keeping_tags(forward),
        cirq.H(qubits[0]),
        cirq.measure(qubits[0], key="m"),
    )


def _count_added_pulse_pairs(circuit, decoupled):
    """Checks that `decoupled` is `circuit` plus X / X^-1 pairs in free moments; counts them."""
    assert len(decoupled) == len(circuit)
    n_pulses = collections.Counter()
    for before, after in zip(circuit, decoupled):
        assert all(op in after for op in before)  # every gate is still there, unchanged
        added = [op for op in after if op not in before]
        assert all(
            isinstance(op.gate, cirq.XPowGate) and abs(op.gate.exponent) == 1 for op in added
        )
        assert not added or not any(len(op.qubits) > 1 or cirq.is_measurement(op) for op in after)
        n_pulses.update(op.qubits[0] for op in added)
    assert all(count % 2 == 0 for count in n_pulses.values())
    return sum(n_pulses.values())


@requires_two_pulse_fsim
def test_inverse_keeping_tags():
    """cirq.inverse drops tags; inverse_keeping_tags keeps them and still inverts U."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    backward = compilation.inverse_keeping_tags(forward)
    fsim_ops = [op for op in backward.all_operations() if isinstance(op.gate, cirq.FSimGate)]
    assert all(compilation.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
    identity = cirq.Circuit(forward, backward).unitary(qubit_order=QUBITS)
    assert cirq.equal_up_to_global_phase(identity, np.eye(2**9), atol=1e-8)


@requires_two_pulse_fsim
def test_inverse_keeping_tags_keeps_the_tags_inside_circuit_operations():
    """Blocks that are nested, repeated, on mapped qubits or already inverted: all tags stay."""
    a, b, c = cirq.LineQubit.range(3)
    tag = compilation.two_pulse_fsim_tag()
    inner = cirq.FrozenCircuit(cirq.FSimGate(0.3, 0.5).on(a, b).with_tags(tag), cirq.T(a))
    middle = cirq.FrozenCircuit(
        cirq.CircuitOperation(inner, repetitions=2).with_tags("inner block"),
        cirq.FSimGate(0.7, 1.1).on(b, c).with_tags(tag),
        cirq.S(c),
    )
    block = cirq.CircuitOperation(middle, qubit_map={a: b, b: a}).with_tags("outer block")
    circuit = cirq.Circuit(cirq.H(a), block, cirq.CircuitOperation(inner, repetitions=-1))
    backward = compilation.inverse_keeping_tags(circuit)

    identity = cirq.Circuit(circuit, backward).unitary(qubit_order=[a, b, c])
    assert cirq.equal_up_to_global_phase(identity, np.eye(8), atol=1e-8)
    (outer,) = [op for op in backward.all_operations() if op.tags]
    assert outer.tags == ("outer block",) and outer.untagged.qubit_map == {a: b, b: a}
    (nested,) = [op for op in outer.untagged.circuit.all_operations() if "inner block" in op.tags]
    assert nested.untagged.repetitions == 2
    flat = cirq.unroll_circuit_op(backward, deep=True, tags_to_check=None)
    fsim_ops = [op for op in flat.all_operations() if isinstance(op.gate, cirq.FSimGate)]
    assert len(fsim_ops) == 4 and all(tag in op.tags for op in fsim_ops)


@requires_two_pulse_fsim
def test_two_qubit_gate_inventory_of_deepest_circuit():
    """Deepest 9Q circuit: 540 fSim gates, 31 distinct (pair, angles) in U and 31 more in U^dag."""
    system = _toluene()
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 5, "fsim")
    fw, bw = otocs.light_cone_filter(
        forward.circuit, QUBITS[0], [forward.final_qubits[b] for b in system.butterfly]
    )
    inventory = compilation.two_qubit_gate_inventory([fw, bw])
    assert sum(inventory.values()) == 540
    assert len(compilation.two_qubit_gate_inventory([fw])) == 31
    assert len(inventory) == 62


def test_two_qubit_gate_inventory_identifies_equal_gates():
    """The qubit order, CZ against FSim(0, pi) and numerical noise do not make a gate distinct."""
    a, b = cirq.LineQubit.range(2)
    same = [
        cirq.CZ(a, b),
        cirq.CZ(b, a),
        (cirq.CZ**-1).on(a, b),
        cirq.FSimGate(0, np.pi).on(a, b),
        cirq.FSimGate(0, np.pi - 1e-9).on(b, a),
    ]
    assert compilation.two_qubit_gate_inventory([cirq.Circuit(same)]) == {(a, b, 0.0, -3.141593): 5}
    assert compilation.two_qubit_gate_inventory([cirq.Circuit((cirq.CZ**1e-12).on(a, b))]) == {
        (a, b, 0.0, 0.0): 1
    }
    with pytest.raises(ValueError, match="Only fSim gates and CZ powers"):
        compilation.two_qubit_gate_inventory([cirq.Circuit(cirq.ISWAP(a, b))])


@requires_two_pulse_fsim
def test_calibrated_fsim_form_keeps_the_unitary_and_folds_the_angles():
    """U and U^dag of one Trotter step: same unitary, swap fSim in [0, pi/2] (tagged), CPHASE as untagged CZ**t."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    for circuit in (forward, compilation.inverse_keeping_tags(forward)):
        rewritten = compilation.to_calibrated_fsim_form(circuit)
        assert cirq.equal_up_to_global_phase(
            rewritten.unitary(qubit_order=QUBITS), circuit.unitary(qubit_order=QUBITS), atol=1e-7
        )
        fsim_ops = [op for op in rewritten.all_operations() if isinstance(op.gate, cirq.FSimGate)]
        cz_ops = [op for op in rewritten.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
        assert len(fsim_ops) == 56 and len(cz_ops) == 2
        assert len(fsim_ops) + len(cz_ops) == len(_two_qubit_ops(rewritten)) == 58
        assert all(0 < op.gate.theta <= np.pi / 2 + 1e-9 for op in fsim_ops)
        assert all(0 < op.gate.phi % (2 * np.pi) <= np.pi + 1e-9 for op in fsim_ops)
        assert all(compilation.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
        assert all(not op.tags for op in cz_ops)
        assert all(-1.0 <= op.gate.exponent < 0.0 for op in cz_ops)


@requires_two_pulse_fsim
def test_calibrated_fsim_form_lets_the_inverse_reuse_the_calibrations():
    """After the rewrite U^dag uses the same 30 gates as U (29 swap fSim + 1 CZ-power CPHASE), not 62."""
    system = _toluene()
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 5, "fsim")
    fw, bw = otocs.light_cone_filter(
        forward.circuit, QUBITS[0], [forward.final_qubits[b] for b in system.butterfly]
    )
    unit = 2 * abs(system.zz[0, 1]) * DT  # conditional phase of the half-step 13C-H1 gate
    rewritten = [
        compilation.to_calibrated_fsim_form(c, angle_resolution=1e-4 * np.pi, cphase_unit=unit)
        for c in (fw, bw)
    ]

    def distinct(circuit):  # unordered qubit pair and angles (via two_qubit_gate_inventory)
        return {
            (frozenset((q0, q1)), theta, phi)
            for (q0, q1, theta, phi) in compilation.two_qubit_gate_inventory([circuit], decimals=6)
        }

    assert distinct(rewritten[0]) == distinct(rewritten[1])
    # 29 swap gates on seven pairs plus a single CPHASE (CZ**-t): the 2.04 rad gates are two 1.02 rad gates.
    assert len(distinct(rewritten[0])) == 30
    cphases = {phi for _, theta, phi in distinct(rewritten[0]) if theta == 0}
    assert cphases == {round(unit, 6)}
    assert unit == pytest.approx(1.0186, abs=1e-4)
    cz_ops = [
        op for c in rewritten for op in c.all_operations() if isinstance(op.gate, cirq.CZPowGate)
    ]
    assert len(cz_ops) == 18  # 9 in U and 9 in U^dag (1.02 rad at ends, 2 x 1.02 rad in between)
    assert all(not op.tags and op.gate.exponent == pytest.approx(-unit / np.pi) for op in cz_ops)


@requires_two_pulse_fsim
@pytest.mark.parametrize(
    "theta, phi",
    [
        (-0.7, np.pi),
        (2.4, -np.pi),
        (-2.4, np.pi),
        (0.0, -1.02),
        (0.0, 2.04),
        (0.0, -2.04),
        (np.pi / 2, np.pi),
    ],
)
def test_calibrated_fsim_form_single_gates(theta, phi):
    """The identities for a negative theta, theta > pi/2, a negative and a doubled CPHASE."""
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.FSimGate(theta, phi).on(a, b).with_tags(compilation.two_pulse_fsim_tag())
    )
    rewritten = compilation.to_calibrated_fsim_form(circuit, cphase_unit=1.02)
    assert cirq.equal_up_to_global_phase(
        rewritten.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]), atol=1e-7
    )
    two_q = _two_qubit_ops(rewritten)
    assert len(two_q) == (2 if abs(phi) == 2.04 else 1)
    if theta == 0.0:
        assert all(isinstance(op.gate, cirq.CZPowGate) and not op.tags for op in two_q)
        assert all(op.gate.exponent == pytest.approx(-1.02 / np.pi) for op in two_q)
    else:
        assert all(
            isinstance(op.gate, cirq.FSimGate) and compilation.two_pulse_fsim_tag() in op.tags
            for op in two_q
        )
        assert all(
            0 < op.gate.theta <= np.pi / 2 + 1e-9 and 0 < op.gate.phi % (2 * np.pi) <= np.pi + 1e-9
            for op in two_q
        )


@requires_two_pulse_fsim
def test_dynamical_decoupling_keeps_the_unitary_and_the_two_qubit_gates():
    """One Trotter step in calibrated form: same unitary, same fSim gates, pulses on the idle 13C qubit."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    calibrated = compilation.to_calibrated_fsim_form(forward)
    decoupled = compilation.with_dynamical_decoupling(calibrated)
    assert cirq.equal_up_to_global_phase(
        decoupled.unitary(qubit_order=QUBITS), calibrated.unitary(qubit_order=QUBITS), atol=1e-6
    )
    assert sorted(map(repr, _two_qubit_ops(decoupled))) == sorted(
        map(repr, _two_qubit_ops(calibrated))
    )
    assert not any(isinstance(op.gate, cirq.IdentityGate) for op in decoupled.all_operations())
    pulses = [
        op
        for op in decoupled.all_operations()
        if op.qubits == (QUBITS[0],) and isinstance(op.gate, cirq.XPowGate)
    ]
    assert len(pulses) >= 10


@requires_two_pulse_fsim
def test_dynamical_decoupling_with_spacing_lowers_the_pulse_rate_of_one_qubit():
    """One Trotter step in hardware form: a spacing on the 13C qubit keeps the unitary and the pulses of
    the other qubits, puts no pulse into a two-qubit layer and leaves fewer pulses on the 13C qubit."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    separated = compilation.separate_single_qubit_moments(
        compilation.to_calibrated_fsim_form(forward)
    )

    def pulses(circuit, qubit):
        return [
            (k, op)
            for k, moment in enumerate(circuit)
            for op in moment
            if op.qubits == (qubit,) and op not in separated[k]
        ]

    every = compilation.with_dynamical_decoupling(separated, spacing={})
    assert len(pulses(every, QUBITS[0])) >= 10
    for n in (2, 3):
        spaced = compilation.with_dynamical_decoupling(separated, spacing={QUBITS[0]: n})
        assert cirq.equal_up_to_global_phase(
            spaced.unitary(qubit_order=QUBITS), separated.unitary(qubit_order=QUBITS), atol=1e-6
        )
        assert sorted(map(repr, _two_qubit_ops(spaced))) == sorted(
            map(repr, _two_qubit_ops(separated))
        )
        assert not any(
            len(op.qubits) == 2 for k, _ in pulses(spaced, QUBITS[0]) for op in spaced[k]
        )
        assert all(pulses(spaced, q) == pulses(every, q) for q in QUBITS[1:])
        count = len(pulses(spaced, QUBITS[0]))
        assert count % 2 == 0 and 0 < count <= len(pulses(every, QUBITS[0])) // n
    with pytest.raises(ValueError, match="spacing"):
        compilation.with_dynamical_decoupling(separated, spacing={QUBITS[0]: 0})


@requires_two_pulse_fsim
def test_dynamical_decoupling_default_orders_the_pulses_as_cirq_does():
    """An echo circuit in hardware form: by default the pulses of cirq's X_XINV schema, gate by
    gate; spacing={} puts them into the same moments, but starts every idle period with X."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    echo = _echo_circuit(forward, QUBITS, [1, 0, 1, 1, 0, 0, 1, 0])
    separated = compilation.separate_single_qubit_moments(compilation.to_calibrated_fsim_form(echo))

    def gates(circuit):  # repr tells X from X^-1, which are equal for Cirq
        return [
            sorted(repr(op) for op in moment if not isinstance(op.gate, cirq.IdentityGate))
            for moment in circuit
        ]

    assert cirq.X == cirq.X**-1
    default = compilation.with_dynamical_decoupling(separated)
    restarted = compilation.with_dynamical_decoupling(separated, spacing={})
    assert gates(default) == gates(cirq.add_dynamical_decoupling(separated, schema="X_XINV"))
    assert default == restarted and gates(default) != gates(restarted)
    for decoupled in (default, restarted):
        assert _count_added_pulse_pairs(separated, decoupled) >= 20


@pytest.mark.parametrize("spacing", [None, {}])
@pytest.mark.parametrize("molecule", ["toluene", "dmbp"])
def test_dynamical_decoupling_of_cz_circuits_only_adds_pulse_pairs(molecule, spacing):
    """CZ echo circuits with a measurement (9Q swap network, 15Q seed circuit): no gate changes,
    only X / X^-1 pairs outside two-qubit and measurement moments, same depth, same final state."""
    if molecule == "toluene":
        qubits = QUBITS
        forward = trotter.swap_network_trotter_circuit(_toluene(), qubits, DT, 1, "cz").circuit
        echo = _echo_circuit(forward, qubits, [1, 0, 1, 1, 0, 0, 1, 0])
    else:
        qubits = cirq.LineQubit.range(15)
        forward = trotter.alphaevolve_seed_factory(1)(dmbp.dmbp_15q(), qubits, 2e-3).circuit
        echo = compilation.separate_single_qubit_moments(
            _echo_circuit(forward, qubits, [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0])
        )
    decoupled = compilation.with_dynamical_decoupling(echo, spacing=spacing)
    assert _count_added_pulse_pairs(echo, decoupled) >= 40
    assert all(moment.operations for moment in decoupled)
    simulator = cirq.Simulator(dtype=np.complex128)
    states = [
        simulator.simulate(cirq.Circuit(circuit[:-1]), qubit_order=qubits).final_state_vector
        for circuit in (echo, decoupled)
    ]  # without the final measurement moment
    np.testing.assert_allclose(states[1], states[0], atol=1e-8)


@pytest.mark.parametrize("spacing", [None, {}])
def test_dynamical_decoupling_next_to_measurements_and_empty_moments(spacing):
    """No pulse during a measurement, no changed gate after an odd idle period, no empty moment."""
    a, b, c = cirq.LineQubit.range(3)
    measured = cirq.Circuit(
        cirq.Moment(cirq.X(a), cirq.X(b), cirq.X(c)),
        cirq.Moment(cirq.CZ(a, b)),
        cirq.Moment(cirq.X(a)),
        cirq.Moment(cirq.X(a)),
        cirq.Moment(cirq.CZ(a, b)),
        cirq.Moment(cirq.X(a)),
        cirq.Moment(cirq.measure(a, key="m")),
        cirq.Moment(cirq.X(c)),
    )
    decoupled = compilation.with_dynamical_decoupling(measured, spacing)
    assert _count_added_pulse_pairs(measured, decoupled) == 4

    only_measurements = cirq.Circuit(
        cirq.Moment(cirq.H(a), cirq.H(b), cirq.H(c)),
        cirq.Moment(cirq.measure(a, key="m")),
        cirq.Moment(cirq.measure(b, key="n")),
        cirq.Moment(cirq.H(c)),
    )
    assert compilation.with_dynamical_decoupling(only_measurements, spacing) == only_measurements

    # Qubit c idles in three free moments before its CZ: one of them stays without a pulse.
    odd = cirq.Circuit(
        cirq.Moment(cirq.H(a), cirq.H(b), cirq.H(c)),
        cirq.Moment(cirq.H(a)),
        cirq.Moment(cirq.CZ(a, b)),
        cirq.Moment(cirq.H(a)),
        cirq.Moment(cirq.H(a)),
        cirq.Moment(cirq.CZ(b, c)),
        cirq.Moment(cirq.H(c), cirq.measure(a, b, key="m")),
    )
    assert _count_added_pulse_pairs(odd, compilation.with_dynamical_decoupling(odd, spacing)) == 4

    with_empty = cirq.Circuit(
        cirq.Moment(cirq.H(a), cirq.H(b)),
        cirq.Moment(),
        cirq.Moment(cirq.CZ(a, b)),
        cirq.Moment(),
        cirq.Moment(cirq.H(a)),
    )
    decoupled = compilation.with_dynamical_decoupling(with_empty, spacing)
    assert decoupled == cirq.drop_empty_moments(with_empty)


@requires_two_pulse_fsim
def test_separate_single_qubit_moments_keeps_the_unitary_and_the_two_qubit_layers():
    """One Trotter step with X gates on the idle 13C inside the two-qubit moments: afterwards no
    moment mixes the two kinds of gates, the two-qubit layers are the same, and so is the unitary."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    calibrated = compilation.to_calibrated_fsim_form(forward)
    mixed = cirq.Circuit(
        moment.with_operation(cirq.X(QUBITS[0]))
        if QUBITS[0] not in moment.qubits and any(len(op.qubits) == 2 for op in moment)
        else moment
        for moment in calibrated
    )

    def mixed_moments(circuit):
        return sum(
            1
            for moment in circuit
            if any(len(op.qubits) == 2 for op in moment)
            and any(len(op.qubits) == 1 for op in moment)
        )

    def layers(circuit):
        return [
            sorted(map(repr, (op for op in moment if len(op.qubits) == 2)))
            for moment in circuit
            if any(len(op.qubits) == 2 for op in moment)
        ]

    assert mixed_moments(mixed) >= 10
    separated = compilation.separate_single_qubit_moments(mixed)
    assert mixed_moments(separated) == 0
    assert layers(separated) == layers(mixed)
    assert cirq.equal_up_to_global_phase(
        separated.unitary(qubit_order=QUBITS), mixed.unitary(qubit_order=QUBITS), atol=1e-6
    )
    assert mixed_moments(compilation.with_dynamical_decoupling(separated)) == 0


@requires_two_pulse_fsim
@pytest.mark.parametrize(
    "theta, phi", [(np.pi, 1.0), (-np.pi, 1.0), (np.pi, -1.0), (np.pi - 1e-12, 2.5)]
)
def test_calibrated_fsim_form_recognizes_a_cphase_after_folding_theta(theta, phi):
    """theta = +-pi folds to theta = 0: the gate is a CPHASE and must not keep the two-pulse tag."""
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.FSimGate(theta, phi).on(a, b).with_tags(compilation.two_pulse_fsim_tag())
    )
    rewritten = compilation.to_calibrated_fsim_form(circuit)
    two_q = _two_qubit_ops(rewritten)
    assert two_q and all(isinstance(op.gate, cirq.CZPowGate) and not op.tags for op in two_q)
    assert cirq.equal_up_to_global_phase(
        rewritten.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]), atol=1e-7
    )


@requires_two_pulse_fsim
def test_calibrated_fsim_form_with_angles_at_the_edges():
    """Angles that are zero up to numerical noise, and rounding that would leave the allowed ranges."""
    a, b = cirq.LineQubit.range(2)
    tag = compilation.two_pulse_fsim_tag()

    def rewrite(theta, phi, **kwargs):
        circuit = cirq.Circuit(cirq.FSimGate(theta, phi).on(a, b).with_tags(tag))
        return circuit, compilation.to_calibrated_fsim_form(circuit, **kwargs)

    circuit, rewritten = rewrite(0.5, -1e-12)  # phi numerically zero from below: no error, phi = 0
    (gate,) = _two_qubit_ops(rewritten)
    assert gate.gate.phi == 0 and tag in gate.tags
    assert cirq.equal_up_to_global_phase(
        rewritten.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]), atol=1e-7
    )

    assert not list(
        rewrite(0.0, -1e-10)[1].all_operations()
    )  # a negligible CPHASE leaves nothing behind

    # One tolerance, 1e-6 rad, on both sides of phi = 0 and of phi = pi.
    for phi in (-1e-8, 1e-8):
        (gate,) = _two_qubit_ops(rewrite(0.5, phi)[1])
        assert gate.gate == cirq.FSimGate(0.5, 0.0) and tag in gate.tags
        assert not list(rewrite(0.0, phi)[1].all_operations())
    for phi in (np.pi - 1e-8, np.pi + 1e-8):
        (gate,) = _two_qubit_ops(rewrite(0.5, phi)[1])
        assert gate.gate.phi == -np.pi  # phi = pi, stored by Cirq as -pi
        assert list(rewrite(0.0, phi)[1].all_operations()) == [cirq.CZ(a, b)]
    for phi in (-1e-5, np.pi + 1e-5):  # outside the tolerance: phi in (pi, 2 pi)
        with pytest.raises(ValueError, match="phi > pi"):
            rewrite(0.5, phi)

    _, rewritten = rewrite(
        1e-5, np.pi, angle_resolution=1e-4 * np.pi
    )  # theta rounds to 0: a CZ, no tag
    (gate,) = _two_qubit_ops(rewritten)
    assert gate.gate == cirq.CZ and not gate.tags

    # A grid that does not contain pi/2 and pi: rounding stops at these values.
    _, rewritten = rewrite(np.pi / 2, np.pi, angle_resolution=1e-4)
    (gate,) = _two_qubit_ops(rewritten)
    assert (
        gate.gate.theta == np.pi / 2 and gate.gate.phi == -np.pi
    )  # phi = pi, stored by Cirq as -pi


def test_calibrated_fsim_form_validation():
    a, b = cirq.LineQubit.range(2)
    gate = cirq.FSimGate(0.0, 1.0).on(a, b)
    with pytest.raises(ValueError, match="cphase_unit"):
        compilation.to_calibrated_fsim_form(cirq.Circuit(gate), cphase_unit=0.0)
    with pytest.raises(ValueError, match="angle_resolution"):
        compilation.to_calibrated_fsim_form(cirq.Circuit(gate), angle_resolution=0.0)
    with pytest.raises(ValueError, match="flat"):
        compilation.to_calibrated_fsim_form(
            cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(gate)))
        )
    with pytest.raises(
        ValueError, match="Measurements"
    ):  # it would otherwise move behind the X gate
        compilation.to_calibrated_fsim_form(
            cirq.Circuit(cirq.X(a), cirq.measure(a, key="m"), cirq.X(a))
        )
    kept = compilation.to_calibrated_fsim_form(
        cirq.Circuit(cirq.X(a), gate, cirq.measure(a, key="m"))
    )
    assert cirq.is_measurement(list(kept.all_operations())[-1])
    controlled = cirq.Circuit(
        cirq.X(a), cirq.measure(a, key="m"), cirq.X(b).with_classical_controls("m")
    )
    with pytest.raises(ValueError, match="Classically controlled"):  # the measurement would pass it
        compilation.to_calibrated_fsim_form(controlled)


@requires_two_pulse_fsim
def test_two_pulse_tag_is_created_on_request():
    """Importing the module does not create the tag; the module attribute creates it on first access."""
    assert "TWO_PULSE_FSIM" not in vars(compilation)
    assert (
        compilation.TWO_PULSE_FSIM
        == compilation.two_pulse_fsim_tag()
        == cirq_google.TwoPulseFSimTag()
    )


@requires_two_pulse_fsim
def test_hardware_form_passes_the_layer_check_of_nmrotoc():
    """The hardware form of an echo circuit (calibrated fSim form, separated single-qubit moments,
    dynamical decoupling) passes check_separated_single_and_two_qubit_layers in its strict form."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim").circuit
    echo = cirq.Circuit(
        forward, compilation.inverse_keeping_tags(forward), cirq.measure(QUBITS[0], key="m")
    )
    with pytest.raises(TypeError, match="mixed"):  # control: as built, the circuit is not in it
        compilation.check_separated_single_and_two_qubit_layers([echo], strict=True)
    hardware_form = compilation.with_dynamical_decoupling(
        compilation.separate_single_qubit_moments(compilation.to_calibrated_fsim_form(echo))
    )
    compilation.check_separated_single_and_two_qubit_layers([hardware_form], strict=True)
    assert len(_two_qubit_ops(hardware_form)) == 2 * 58

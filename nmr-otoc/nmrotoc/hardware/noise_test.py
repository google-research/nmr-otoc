# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import cirq
import numpy as np
import pytest

import nmrotoc.hardware.noise as noise

# The rules from the RCS noise-model debugging (readout error before the measurement,
# T1 damping 1 - exp(-t / T1)), the extension for OTOC circuits (coherent errors fixed per
# unique gate, noiseless virtual Z gates, idle dephasing) and the readout flip rate in a
# simulation.

QUBITS = cirq.LineQubit.range(2)


def _ops(model, circuit, system_qubits=None):
    system_qubits = system_qubits or sorted(circuit.all_qubits())
    return list(cirq.Circuit(model.noisy_moments(circuit, system_qubits)).all_operations())


def test_readout_channel_is_a_valid_channel():
    kraus = cirq.kraus(noise.AsymmetricReadoutChannel(0.01, 0.03))
    np.testing.assert_allclose(sum(k.conj().T @ k for k in kraus), np.eye(2), atol=1e-12)


def test_readout_error_comes_before_the_measurement():
    model = noise.paper_noise_model(QUBITS, seed=1)
    ops = _ops(model, cirq.Circuit(cirq.H(QUBITS[0]), cirq.measure(QUBITS[0], key="m")))
    measure_index = next(i for i, op in enumerate(ops) if cirq.is_measurement(op))
    assert isinstance(ops[measure_index - 1].gate, noise.AsymmetricReadoutChannel)


def test_paper_noise_model_idle_damping_uses_one_minus_exp():
    model = noise.paper_noise_model(QUBITS)
    assert model.idle_gammas[QUBITS[0]] == pytest.approx(1 - np.exp(-92e-9 / 114.8e-6))


def test_two_qubit_error_is_the_xeb_cycle_error_without_its_single_qubit_gates():
    """SI VIII.A: an XEB cycle is one two-qubit gate and two single-qubit gates."""
    pair = (QUBITS[0], QUBITS[1])
    assert noise.paper_noise_model(QUBITS).two_errors[pair] == pytest.approx(
        1 - (1 - 0.0026) / (1 - 0.0002) ** 2
    )
    cz = noise.paper_noise_model(QUBITS, gate_set="cz")
    assert cz.two_errors[pair] == pytest.approx(1 - (1 - 0.0015) / (1 - 0.0002) ** 2)
    # A cycle error below that of its two single-qubit gates leaves nothing for the two-qubit gate.
    assert noise.paper_noise_model(QUBITS, two_qubit_error=0.0).two_errors[pair] == 0.0

    # The channels that the model adds to one cycle have the fidelity of the cycle.
    model = noise.paper_noise_model(QUBITS, seed=3, two_qubit_error=0.01, single_qubit_error=0.001)
    gate = cirq.FSimGate(np.pi / 2, np.pi).on(*QUBITS)
    ops = _ops(model, cirq.Circuit(cirq.X.on_each(*QUBITS), gate), QUBITS)
    fidelity = (
        abs(np.trace(cirq.Circuit(model.coherent_error(gate)).unitary(qubit_order=QUBITS))) ** 2
        / 16
    )
    channels = [op.gate for op in ops if cirq.has_kraus(op) and not cirq.has_unitary(op)]
    assert all(
        isinstance(channel, cirq.DepolarizingChannel) for channel in channels
    )  # no decay: no qubit is idle
    assert [cirq.num_qubits(channel) for channel in channels] == [1, 1, 2]
    for channel in channels:
        fidelity *= 1 - channel.p
    assert fidelity == pytest.approx(1 - 0.01, abs=1e-12)


def test_coherent_error_is_fixed_per_unique_gate():
    model = noise.paper_noise_model(QUBITS, seed=5)
    gate = cirq.FSimGate(np.pi / 2, np.pi).on(*QUBITS)
    first = model.coherent_error(gate)
    assert model.coherent_error(gate) == first
    assert model.coherent_error(cirq.FSimGate(np.pi / 3, np.pi).on(*QUBITS)) != first


def test_coherent_error_does_not_depend_on_the_order_of_the_gates():
    """Two models with the same seed agree gate by gate, whichever gate they meet first."""
    gates = [cirq.FSimGate(theta, np.pi).on(*QUBITS) for theta in (np.pi / 2, np.pi / 3, np.pi / 5)]
    forward, backward = (
        noise.paper_noise_model(QUBITS, seed=5),
        noise.paper_noise_model(QUBITS, seed=5),
    )
    errors = [forward.coherent_error(gate) for gate in gates]
    assert [backward.coherent_error(gate) for gate in reversed(gates)] == errors[::-1]
    assert noise.paper_noise_model(QUBITS, seed=6).coherent_error(gates[0]) != errors[0]
    unseeded = [noise.paper_noise_model(QUBITS).coherent_error(gates[0]) for _ in range(2)]
    assert unseeded[0] != unseeded[1]


def test_cz_coherent_error_depends_only_on_the_qubit_pair():
    """SI IX.C: unique CZ gates are specified by the qubit pair alone (also CZ**-1 in U(t)^dag)."""
    model = noise.paper_noise_model(QUBITS, gate_set="cz", seed=5)
    a, b = QUBITS
    first = model.coherent_error(cirq.CZ(a, b))
    assert model.coherent_error(cirq.CZ(b, a)) == first
    assert model.coherent_error((cirq.CZ**-1).on(a, b)) == first
    assert len(model._coherent) == 1


def test_two_qubit_gate_gets_coherent_and_depolarizing_error():
    model = noise.paper_noise_model(QUBITS, seed=1)
    ops = _ops(model, cirq.Circuit(cirq.CZ(*QUBITS)))
    assert any(isinstance(op.gate, cirq.FSimGate) for op in ops)  # coherent error
    assert any(isinstance(op.gate, cirq.DepolarizingChannel) and len(op.qubits) == 2 for op in ops)


def test_virtual_z_gates_are_noiseless():
    model = noise.paper_noise_model(QUBITS, seed=1)
    circuit = cirq.Circuit(cirq.rz(0.3).on(QUBITS[0]), cirq.S.on(QUBITS[1]))
    assert _ops(model, circuit) == list(circuit.all_operations())


def test_idle_qubits_dephase():
    model = noise.paper_noise_model(QUBITS, seed=1)
    ops = _ops(model, cirq.Circuit(cirq.X(QUBITS[0])), QUBITS)
    idle = [op.gate for op in ops if op.qubits == (QUBITS[1],)]
    assert any(isinstance(g, cirq.AmplitudeDampingChannel) for g in idle)
    assert any(isinstance(g, cirq.PhaseDampingChannel) for g in idle)


def test_virtual_z_in_mixed_moment_still_gets_idle_decay():
    """A qubit with only a virtual Z gate during a physical moment still idles for the moment."""
    model = noise.paper_noise_model(QUBITS, seed=1)
    circuit = cirq.Circuit([cirq.Moment(cirq.X(QUBITS[0]), cirq.rz(0.3).on(QUBITS[1]))])
    q1_gates = [op.gate for op in _ops(model, circuit, QUBITS) if op.qubits == (QUBITS[1],)]
    assert not any(isinstance(g, cirq.DepolarizingChannel) for g in q1_gates)
    assert any(isinstance(g, cirq.AmplitudeDampingChannel) for g in q1_gates)
    assert any(isinstance(g, cirq.PhaseDampingChannel) for g in q1_gates)


def test_single_qubit_moments_have_shorter_idle_decay():
    """Idle decay is scaled with the moment duration, independent of how gates are packed."""
    model = noise.paper_noise_model(QUBITS, seed=1)

    def idle_gamma(circuit):
        ops = _ops(model, circuit, QUBITS)
        return [
            op.gate.gamma
            for op in ops
            if op.qubits == (QUBITS[1],) and isinstance(op.gate, cirq.AmplitudeDampingChannel)
        ][0]

    q2 = cirq.LineQubit(2)
    two_qubit = noise.paper_noise_model([*QUBITS, q2], seed=1)
    ops = list(
        cirq.Circuit(
            two_qubit.noisy_moments(cirq.Circuit(cirq.CZ(QUBITS[0], q2)), [*QUBITS, q2])
        ).all_operations()
    )
    gamma_2q = [
        op.gate.gamma
        for op in ops
        if op.qubits == (QUBITS[1],) and isinstance(op.gate, cirq.AmplitudeDampingChannel)
    ][0]
    gamma_1q = idle_gamma(cirq.Circuit(cirq.X(QUBITS[0])))
    assert gamma_2q == pytest.approx(1 - np.exp(-92e-9 / 114.8e-6))
    assert gamma_1q == pytest.approx(1 - np.exp(-25e-9 / 114.8e-6))


def test_readout_flip_rate_in_simulation():
    """|0> is read as 1 with the 0->1 readout error (about 0.54 %) plus tiny gate noise."""
    q = QUBITS[0]
    circuit = cirq.Circuit(cirq.H(q), cirq.H(q), cirq.measure(q, key="m"))
    simulator = cirq.DensityMatrixSimulator(noise=noise.paper_noise_model([q], seed=1), seed=1)
    ones = simulator.run(circuit, repetitions=40000).measurements["m"].mean()
    assert 0.0035 < ones < 0.008


def test_calibration_parameters():
    """Own Z-phase sigma, decay during gates, per-qubit T2 and the two-qubit error override."""
    cz = cirq.Circuit(cirq.CZ(*QUBITS))
    wide = noise.paper_noise_model(QUBITS, "cz", seed=3, z_phase_sigma_rad=0.5)
    narrow = noise.paper_noise_model(QUBITS, "cz", seed=3)
    z_wide = [op.gate._rads for op in _ops(wide, cz) if isinstance(op.gate, cirq.Rz)]
    z_narrow = [op.gate._rads for op in _ops(narrow, cz) if isinstance(op.gate, cirq.Rz)]
    np.testing.assert_allclose(
        np.array(z_wide), 100 * np.array(z_narrow)
    )  # same draws, sigma 0.5 vs 0.005

    def damped(model):
        return {
            op.qubits[0]
            for op in _ops(model, cz)
            if isinstance(op.gate, cirq.AmplitudeDampingChannel)
        }

    assert damped(narrow) == set()  # both qubits are busy
    assert damped(
        noise.paper_noise_model(QUBITS, "cz", seed=3, decoherence_during_gates=True)
    ) == set(QUBITS)

    # Arbitrary round values, not those of a device: the test only checks that an override reaches the model.
    short = noise.paper_noise_model(QUBITS, seed=3, t2_by_qubit={QUBITS[0]: 50e-6})
    assert short.idle_dephasing[QUBITS[0]] == pytest.approx(
        1 - np.exp(-2 * 92e-9 * (1 / 50e-6 - 1 / (2 * 114.8e-6)))
    )
    assert short.idle_dephasing[QUBITS[1]] == narrow.idle_dephasing[QUBITS[1]]

    custom = noise.paper_noise_model(
        QUBITS,
        seed=3,
        t1_by_qubit={QUBITS[0]: 100e-6},
        t2_by_qubit={QUBITS[0]: 20e-6},
        single_qubit_error=0.001,
        readout_error=0.01,
    )
    assert custom.idle_gammas[QUBITS[0]] == pytest.approx(1 - np.exp(-92e-9 / 100e-6))
    assert custom.idle_dephasing[QUBITS[0]] == pytest.approx(
        1 - np.exp(-2 * 92e-9 * (1 / 20e-6 - 1 / (2 * 100e-6)))
    )
    assert custom.single_errors[QUBITS[0]] == 0.001
    assert custom.zero_measurement_error[QUBITS[0]] + custom.one_measurement_error[
        QUBITS[0]
    ] == pytest.approx(2 * 0.01)


def test_z_rotation_written_as_phased_xz_is_virtual():
    """Compilation writes Z rotations as PhasedXZ gates without an X rotation: no error, no duration."""
    model = noise.paper_noise_model(QUBITS, seed=1)
    z_rotation = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.2)
    circuit = cirq.Circuit(z_rotation.on(QUBITS[0]), z_rotation.on(QUBITS[1]))
    assert _ops(model, circuit) == list(circuit.all_operations())
    pulse = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.2)
    ops = _ops(model, cirq.Circuit(pulse.on(QUBITS[0]), z_rotation.on(QUBITS[1])), QUBITS)
    depolarized = {op.qubits[0] for op in ops if isinstance(op.gate, cirq.DepolarizingChannel)}
    damped = {op.qubits[0] for op in ops if isinstance(op.gate, cirq.AmplitudeDampingChannel)}
    assert depolarized == {QUBITS[0]} and damped == {
        QUBITS[1]
    }  # the qubit with the Z rotation idles


def test_coherent_error_ignores_numerical_noise_and_qubit_order():
    """U(t) and U(t)^dag must share the error of a gate that they both use."""
    model = noise.paper_noise_model(QUBITS, seed=5)
    a, b = QUBITS
    first = model.coherent_error((cirq.CZ**-0.3242358).on(a, b))
    assert model.coherent_error((cirq.CZ**-0.3242358000000002).on(a, b)) == first
    assert model.coherent_error((cirq.CZ**-0.3242358).on(b, a)) == first
    assert len(model._coherent) == 1
    fsim = model.coherent_error(cirq.FSimGate(0.7, np.pi).on(a, b))
    assert model.coherent_error(cirq.FSimGate(0.7 + 1e-15, np.pi).on(b, a)) == fsim
    assert fsim != first and len(model._coherent) == 2


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        noise.paper_noise_model(QUBITS, seed=-1)


def _process_fidelity(*channels):
    """Process fidelity of single-qubit channels applied one after the other."""
    kraus = [np.eye(2)]
    for channel in channels:
        kraus = [k2 @ k1 for k1 in kraus for k2 in cirq.kraus(channel)]
    return sum(abs(np.trace(k)) ** 2 for k in kraus) / 4


@pytest.mark.parametrize("during_gates", [True, False])
def test_depolarizing_error_is_what_the_other_channels_leave(during_gates):
    """Coherent error, decay during the gate and depolarizing channel together give the error of the gate."""
    model = noise.paper_noise_model(
        QUBITS,
        seed=3,
        two_qubit_error=0.01,
        decoherence_during_gates=during_gates,
        t2_by_qubit={QUBITS[0]: 40e-6},
    )
    gate_error = model.two_errors[
        (QUBITS[0], QUBITS[1])
    ]  # the cycle error without its two single-qubit gates
    assert 0.009 < gate_error < 0.01
    gate = cirq.FSimGate(np.pi / 2, np.pi).on(*QUBITS)
    ops = _ops(model, cirq.Circuit(gate), QUBITS)
    (depolarizing,) = [op.gate.p for op in ops if isinstance(op.gate, cirq.DepolarizingChannel)]
    error_ops = model.coherent_error(gate)
    coherent = abs(np.trace(cirq.Circuit(error_ops).unitary(qubit_order=QUBITS))) ** 2 / 16
    decay = 1.0
    for q in QUBITS:
        channels = [
            op.gate
            for op in ops
            if op.qubits == (q,) and cirq.has_kraus(op) and not cirq.has_unitary(op)
        ]
        assert len(channels) == (2 if during_gates else 0)
        decay *= _process_fidelity(*channels)
    assert coherent * decay * (1 - depolarizing) == pytest.approx(1 - gate_error, abs=1e-12)
    assert depolarizing < gate_error and (during_gates or depolarizing > 0.009)


def test_no_depolarizing_channel_when_the_decay_alone_exceeds_the_error():
    short = {q: 2e-6 for q in QUBITS}
    model = noise.paper_noise_model(
        QUBITS, seed=3, decoherence_during_gates=True, t2_by_qubit=short
    )
    ops = _ops(model, cirq.Circuit(cirq.CZ(*QUBITS)), QUBITS)
    assert not any(isinstance(op.gate, cirq.DepolarizingChannel) for op in ops)
    assert noise.OTOCNoiseModel._remaining_error(0.01, 0.0) == 0.0  # no division by zero


@pytest.mark.parametrize("n_measured", [1, 2])
def test_measurement_moment_has_no_decay(n_measured):
    """The errors of a measurement are in its readout error, whatever the number of measured qubits."""
    qubits = cirq.LineQubit.range(3)
    model = noise.paper_noise_model(qubits, seed=1, decoherence_during_gates=True)
    ops = _ops(model, cirq.Circuit(cirq.measure(*qubits[:n_measured], key="m")), qubits)
    assert sum(isinstance(op.gate, noise.AsymmetricReadoutChannel) for op in ops) == n_measured
    assert not any(
        isinstance(op.gate, (cirq.AmplitudeDampingChannel, cirq.PhaseDampingChannel)) for op in ops
    )


@pytest.mark.parametrize("during_gates", [True, False])
def test_measured_qubit_does_not_decay_next_to_a_gate(during_gates):
    """In a moment with a gate the other qubits decay, the measured one does not."""
    qubits = cirq.LineQubit.range(3)
    model = noise.paper_noise_model(qubits, seed=1, decoherence_during_gates=during_gates)
    moment = cirq.Moment(cirq.measure(qubits[0], key="m"), cirq.X(qubits[1]))
    ops = _ops(model, cirq.Circuit(moment), qubits)
    damped = {op.qubits[0] for op in ops if isinstance(op.gate, cirq.AmplitudeDampingChannel)}
    assert damped == ({qubits[1], qubits[2]} if during_gates else {qubits[2]})


def test_gate_on_qubits_that_are_not_neighbours_gets_the_two_qubit_error():
    qubits = cirq.LineQubit.range(3)
    model = noise.paper_noise_model(qubits, seed=1)
    ops = _ops(model, cirq.Circuit(cirq.CZ(qubits[0], qubits[2])), qubits)
    assert any(isinstance(op.gate, cirq.DepolarizingChannel) and len(op.qubits) == 2 for op in ops)


def test_idle_noise_comes_in_sorted_qubit_order():
    """The order must not depend on the hash of the qubits, which differs between processes."""
    qubits = [cirq.NamedQubit(name) for name in "dbeac"]
    model = noise.paper_noise_model(qubits, seed=1)
    ops = _ops(model, cirq.Circuit(cirq.X(qubits[0])), qubits)
    damped = [op.qubits[0] for op in ops if isinstance(op.gate, cirq.AmplitudeDampingChannel)]
    assert damped == sorted(qubits[1:])


def test_readout_channel_equality_and_input_checks():
    assert noise.AsymmetricReadoutChannel(0.01, 0.02) == noise.AsymmetricReadoutChannel(0.01, 0.02)
    assert noise.AsymmetricReadoutChannel(0.01, 0.02) != noise.AsymmetricReadoutChannel(0.02, 0.01)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        noise.AsymmetricReadoutChannel(1.2, 0.0)
    with pytest.raises(ValueError, match="readout error"):
        noise.paper_noise_model(QUBITS, readout_error=0.7)
    with pytest.raises(ValueError, match="positive"):
        noise.paper_noise_model(QUBITS, t1_by_qubit={QUBITS[0]: 0.0})

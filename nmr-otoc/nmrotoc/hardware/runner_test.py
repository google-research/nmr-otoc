# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import warnings

import cirq
import cirq_google
import numpy as np
import pytest

import nmrotoc.chem.spin_system as spin_system
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.circuits.compilation as compilation
import nmrotoc.circuits.otocs as otocs
import nmrotoc.circuits.trotter as trotter
import nmrotoc.hardware.runner as runner

# The two-pulse fSim tag exists in cirq_google from Cirq 1.7 on.
requires_two_pulse_fsim = pytest.mark.skipif(
    not hasattr(cirq_google, "TwoPulseFSimTag"),
    reason="needs cirq_google.TwoPulseFSimTag (Cirq 1.7 or later)",
)

# The structure of one OTOC circuit, input validation, the number of circuits and their
# metadata, and the estimator: on a noiseless simulator the measured OTOC agrees with the
# noiseless Trotter OTOC within its error bar, and the Loschmidt echo is exactly 1.

DT = toluene_9q.TOLUENE_TROTTER_STEP_S
THETA = toluene_9q.TOLUENE_BUTTERFLY_ANGLE
AXIS = spin_system.BUTTERFLY_AXIS
QUBITS = cirq.LineQubit.range(9)


def _experiment(times, n_states=8, seed=2026):
    return runner.HardwareOTOCRunner(
        toluene_9q.toluene_9q(only_c_h1=True),
        QUBITS,
        times,
        trotter.swap_network_factory(DT, "fsim"),
        THETA,
        AXIS,
        n_initial_states=n_states,
        seed=seed,
    )


@requires_two_pulse_fsim
def test_build_otoc_circuit_structure():
    """Protected U and U^dag blocks, butterfly on the methyl qubits, one measurement of the 13C."""
    system = toluene_9q.toluene_9q(only_c_h1=True)
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 1, "fsim")
    rotation = spin_system.rotation_matrix(THETA, AXIS)
    circuit = runner.build_otoc_circuit(forward, system, QUBITS, np.zeros(9, int), 1, rotation)
    assert sum(isinstance(op, cirq.CircuitOperation) for op in circuit.all_operations()) == 2
    butterfly_ops = [
        op for op in circuit.all_operations() if isinstance(op.gate, cirq.PhasedXZGate)
    ]
    assert {op.qubits[0] for op in butterfly_ops} == set(QUBITS[6:9])
    measurements = [op for op in circuit.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1 and measurements[0].qubits == (QUBITS[0],)
    loschmidt = runner.build_otoc_circuit(forward, system, QUBITS, np.zeros(9, int), 1, None)
    assert not any(isinstance(op.gate, cirq.PhasedXZGate) for op in loschmidt.all_operations())


def test_experiment_validation():
    system = toluene_9q.toluene_9q(only_c_h1=True)
    factory = trotter.swap_network_factory(DT)
    with pytest.raises(ValueError, match="Need 9 qubits"):
        runner.HardwareOTOCRunner(system, QUBITS[:8], [DT], factory, THETA)
    with pytest.raises(ValueError, match="neighbours"):
        runner.HardwareOTOCRunner(
            system,
            [cirq.GridQubit(0, k) for k in (0, 1, 3, 4, 5, 6, 7, 8, 9)],
            [DT],
            factory,
            THETA,
        )
    with pytest.raises(ValueError, match="non-negative"):
        runner.HardwareOTOCRunner(system, QUBITS, [-DT], factory, THETA)
    with pytest.raises(ValueError, match="at least one"):
        runner.HardwareOTOCRunner(system, QUBITS, [DT], factory, THETA, n_initial_states=0)
    for bad_time in (np.nan, np.inf):  # a NaN passes any comparison with zero
        with pytest.raises(ValueError, match="finite"):
            runner.HardwareOTOCRunner(system, QUBITS, [0.0, bad_time], factory, THETA)


def test_run_rejects_less_than_one_repetition():
    exp = _experiment([0.0], n_states=1)
    for n_repetitions in (0, -5):
        with pytest.raises(ValueError, match="at least one repetition"):
            exp.run(cirq.Simulator(seed=1), n_repetitions=n_repetitions)


@requires_two_pulse_fsim
def test_circuit_count_and_metadata():
    """Four circuits per time and bitstring: both signs, with and without butterfly."""
    exp = _experiment([0.0, DT], n_states=3)
    circuits_, metadata = exp.circuits()
    assert len(circuits_) == len(metadata) == 2 * 3 * 2 * 2
    assert all(a is b for a, b in zip(exp.circuits()[0], circuits_))  # cached
    assert {m["sign"] for m in metadata} == {1, -1}
    assert sum(m["butterfly"] for m in metadata) == len(metadata) // 2


@requires_two_pulse_fsim
def test_circuits_returns_new_lists():
    """Changing the returned lists or metadata does not change the cached experiment."""
    exp = _experiment([0.0, DT], n_states=2)
    circuits_, metadata = exp.circuits()
    del circuits_[0], metadata[0]
    metadata[0]["sign"] = 99
    again_circuits, again_metadata = exp.circuits()
    assert len(again_circuits) == len(again_metadata) == 2 * 2 * 2 * 2
    assert [m["sign"] for m in again_metadata[:4]] == [1, 1, -1, -1]


@requires_two_pulse_fsim
def test_circuits_of_a_time_point_share_blocks_and_match_build_otoc_circuit():
    """U and U^dag are filtered and compiled once per time point, and every circuit equals the
    one that build_otoc_circuit gives for its metadata."""
    system = toluene_9q.toluene_9q(only_c_h1=True)
    factory = trotter.swap_network_factory(DT, "fsim")
    for gateset in (None, compilation.fsim_target_gateset()):
        exp = runner.HardwareOTOCRunner(
            system,
            QUBITS,
            [DT, 2 * DT],
            factory,
            THETA,
            AXIS,
            n_initial_states=2,
            seed=3,
            target_gateset=gateset,
        )
        rng = np.random.default_rng(3)
        blocks = {}
        for k, (circuit, meta) in enumerate(zip(*exp.circuits())):
            if k % 4 == 0:  # one draw of bits per initial state, in the order of the circuits
                bits = rng.integers(0, 2, size=9)
            expected = runner.build_otoc_circuit(
                factory(system, QUBITS, meta["time"]),
                system,
                QUBITS,
                bits,
                meta["sign"],
                exp.butterfly if meta["butterfly"] else None,
                target_gateset=gateset,
            )
            assert circuit == expected
            ops = [
                op.circuit
                for op in circuit.all_operations()
                if isinstance(op, cirq.CircuitOperation)
            ]
            first = blocks.setdefault(meta["time_index"], ops)
            assert len(ops) == 2 and all(a is b for a, b in zip(first, ops))
        assert len(blocks) == 2


def test_target_gateset_gives_device_native_circuits():
    """With a CZ target the circuits contain only CZ, PhasedXZ, Z and the measurement, and the
    separately compiled blocks still give a perfect noiseless Loschmidt echo."""
    exp = runner.HardwareOTOCRunner(
        toluene_9q.toluene_9q(only_c_h1=True),
        QUBITS,
        [2 * DT],
        trotter.swap_network_factory(DT, "cz"),
        THETA,
        AXIS,
        n_initial_states=1,
        seed=1,
        target_gateset=cirq.CZTargetGateset(),
    )
    allowed = (cirq.CZPowGate, cirq.PhasedXZGate, cirq.ZPowGate, cirq.MeasurementGate)
    for circuit in exp.circuits()[0]:
        flat = cirq.unroll_circuit_op(circuit, deep=True, tags_to_check=None)
        assert all(isinstance(op.gate, allowed) for op in flat.all_operations())
    otoc = exp.run(cirq.Simulator(seed=1), n_repetitions=200).otoc()
    assert otoc["loschmidt"][0] == pytest.approx(1.0)


@requires_two_pulse_fsim
def test_fsim_target_gateset_keeps_two_pulse_gates():
    """With the fSim target the circuits contain only tagged fSim, PhasedXZ, Z and the
    measurement (U^dag included), and the noiseless Loschmidt echo stays 1."""
    exp = runner.HardwareOTOCRunner(
        toluene_9q.toluene_9q(only_c_h1=True),
        QUBITS,
        [2 * DT],
        trotter.swap_network_factory(DT, "fsim"),
        THETA,
        AXIS,
        n_initial_states=1,
        seed=1,
        target_gateset=compilation.fsim_target_gateset(),
    )
    for circuit in exp.circuits()[0]:
        flat = cirq.unroll_circuit_op(circuit, deep=True, tags_to_check=None)
        for op in flat.all_operations():
            if isinstance(op.gate, cirq.FSimGate):
                assert compilation.two_pulse_fsim_tag() in op.tags
            else:
                assert isinstance(op.gate, (cirq.PhasedXZGate, cirq.ZPowGate, cirq.MeasurementGate))
    otoc = exp.run(cirq.Simulator(seed=1), n_repetitions=200).otoc()
    assert otoc["loschmidt"][0] == pytest.approx(1.0)


@requires_two_pulse_fsim
def test_run_with_calibrated_fsim_form():
    """The hardware form (calibrated angles rounded as on a device, single-qubit and two-qubit
    gates in separate moments, dynamical decoupling) is applied to U and U^dag alike: the
    noiseless Loschmidt echo stays 1 and the OTOC stays within the sampling error."""
    system = toluene_9q.toluene_9q(only_c_h1=True)
    exp = runner.HardwareOTOCRunner(
        system,
        QUBITS,
        [2 * DT],
        trotter.swap_network_factory(DT, "fsim"),
        THETA,
        AXIS,
        n_initial_states=4,
        seed=1,
        target_gateset=compilation.fsim_target_gateset(),
    )
    seen, mixed_before = [], []

    def mixed_moments(circuit):
        return sum(
            1
            for moment in circuit
            if any(len(op.qubits) == 2 for op in moment)
            and any(len(op.qubits) == 1 and cirq.has_unitary(op) for op in moment)
        )

    def transform(circuit):
        calibrated = compilation.to_calibrated_fsim_form(
            circuit, angle_resolution=1e-4 * np.pi, cphase_unit=2 * abs(system.zz[0, 1]) * DT
        )
        mixed_before.append(mixed_moments(calibrated))
        rewritten = compilation.with_dynamical_decoupling(
            compilation.separate_single_qubit_moments(calibrated)
        )
        seen.append(rewritten)
        return rewritten

    otoc = exp.run(cirq.Simulator(seed=1), n_repetitions=2000, transform=transform).otoc()
    assert len(seen) == 16
    assert min(mixed_before) > 0  # the compiled circuits do mix the two kinds of gates
    assert all(mixed_moments(circuit) == 0 for circuit in seen)
    for circuit in seen:
        for op in circuit.all_operations():
            if isinstance(op.gate, cirq.FSimGate):
                assert (
                    0 <= op.gate.theta <= np.pi / 2 + 1e-9
                    and 0 < op.gate.phi % (2 * np.pi) <= np.pi + 1e-9
                )
    assert otoc["loschmidt"][0] == pytest.approx(1.0, abs=1e-6)
    ideal = otocs.circuit_otoc(
        trotter.swap_network_trotter_circuit(system, QUBITS, DT, 2), system, QUBITS, THETA, AXIS
    )
    assert abs(otoc["otoc"][0] - ideal) < 5 * otoc["otoc_err"][0] + 0.02


@requires_two_pulse_fsim
def test_noiseless_estimate_matches_trotter_otoc():
    """Sampled OTOC on cirq.Simulator agrees with the noiseless Trotter OTOC; Loschmidt is 1."""
    times = [0.0, 2 * DT, 4 * DT]
    exp = _experiment(times, n_states=12)
    results = exp.run(cirq.Simulator(seed=2026), n_repetitions=3000)
    assert results._otoc is None  # computed lazily
    otoc = results.otoc()
    system = toluene_9q.toluene_9q(only_c_h1=True)
    ideal = [
        otocs.circuit_otoc(
            trotter.swap_network_trotter_circuit(system, QUBITS, DT, k), system, QUBITS, THETA, AXIS
        )
        for k in (0, 2, 4)
    ]
    np.testing.assert_allclose(otoc["loschmidt"], 1.0, atol=1e-9)
    for value, error, expected in zip(otoc["otoc"], otoc["otoc_err"], ideal):
        assert abs(value - expected) < 4 * error + 0.01


def _results(values_by_state, n_shots=10):
    """SampledOTOCResults for one time point from sign * <X> per initial state: [(plus, minus), ...]."""
    measurements, metadata = [], []
    for state, pair in enumerate(values_by_state):
        for sign, value in zip((1, -1), pair):
            ones = int(round(n_shots * (1 - sign * value) / 2))  # <X> = 1 - 2 * (share of ones)
            for butterfly in (True, False):
                measurements.append(np.array([1] * ones + [0] * (n_shots - ones)))
                metadata.append(
                    {
                        "time_index": 0,
                        "time": 0.0,
                        "state": state,
                        "sign": sign,
                        "butterfly": butterfly,
                    }
                )
    return runner.SampledOTOCResults([0.0], measurements, metadata)


def test_standard_error_is_taken_over_the_initial_states():
    """The two signs of an initial state are one sample, not two independent ones."""
    otoc = _results([(0.8, 0.6), (0.4, 0.2)]).otoc()
    assert otoc["otoc"][0] == pytest.approx(0.5)
    assert otoc["otoc_err"][0] == pytest.approx(np.std([0.7, 0.3], ddof=1) / np.sqrt(2))
    # An offset between the two signs (asymmetric readout error) does not enter the error.
    assert _results([(0.9, 0.5), (0.9, 0.5), (0.9, 0.5)]).otoc()["otoc_err"][0] == pytest.approx(
        0.0, abs=1e-12
    )
    assert np.isnan(
        _results([(0.8, 0.6)]).otoc()["otoc_err"][0]
    )  # one initial state: no error estimate


def test_otoc_returns_copies_and_handles_no_time_points():
    results = _results([(0.8, 0.6), (0.4, 0.2)])
    results.otoc()["otoc"][0] = 999.0
    assert results.otoc()["otoc"][0] == pytest.approx(0.5)
    empty = runner.SampledOTOCResults([], [], []).otoc()
    assert all(len(values) == 0 for values in empty.values())


def _paired_results(otoc_values, echo_values, n_shots=1000):
    """SampledOTOCResults for one time point from sign * <X> per initial state, with and without butterfly."""
    measurements, metadata = [], []
    for state, pair in enumerate(zip(otoc_values, echo_values)):
        for butterfly, value in zip((True, False), pair):
            for sign in (1, -1):
                ones = int(round(n_shots * (1 - sign * value) / 2))
                measurements.append(np.array([1] * ones + [0] * (n_shots - ones)))
                metadata.append(
                    {
                        "time_index": 0,
                        "time": 0.0,
                        "state": state,
                        "sign": sign,
                        "butterfly": butterfly,
                    }
                )
    return runner.SampledOTOCResults([0.0], measurements, metadata)


def test_normalized_otoc_error_pairs_otoc_and_echo_of_an_initial_state():
    """OTOC / Loschmidt is the ratio of the two means; its error uses otoc - ratio * echo per initial state."""
    proportional = _paired_results(
        [0.4, 0.2, 0.3], [0.8, 0.4, 0.6]
    ).otoc()  # the OTOC is half the echo in every state
    assert proportional["otoc_normalized"][0] == pytest.approx(0.5)
    assert proportional["otoc_normalized_err"][0] == pytest.approx(0.0, abs=1e-12)
    assert proportional["otoc_err"][0] > 0.05
    constant_echo = _paired_results([0.2, 0.3, 0.4], [0.5, 0.5, 0.5]).otoc()
    assert constant_echo["otoc_normalized"][0] == pytest.approx(0.6)
    assert constant_echo["otoc_normalized_err"][0] == pytest.approx(
        constant_echo["otoc_err"][0] / 0.5
    )


def test_normalized_otoc_is_nan_without_a_warning_where_the_echo_is_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        otoc = _paired_results([0.4, 0.2], [0.2, -0.2]).otoc()
    assert otoc["loschmidt"][0] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(otoc["otoc_normalized"][0]) and np.isnan(otoc["otoc_normalized_err"][0])


def test_normalized_otoc_is_nan_where_the_echo_cancels_up_to_rounding():
    """Echo values 0.2, 0.4 and -0.6 have a mean of about -4e-17, not exactly zero."""
    otoc = _paired_results([0.4, 0.2, 0.3], [0.2, 0.4, -0.6]).otoc()
    assert 0 < abs(otoc["loschmidt"][0]) < 1e-15
    assert np.isnan(otoc["otoc_normalized"][0]) and np.isnan(otoc["otoc_normalized_err"][0])
    assert otoc["otoc"][0] == pytest.approx(0.3)


def test_results_reject_measurements_and_metadata_of_different_length():
    results = _results([(0.8, 0.6), (0.4, 0.2)])
    with pytest.raises(ValueError, match="one metadata entry per circuit"):
        runner.SampledOTOCResults([0.0], results.measurements[:-1], results.metadata)
    with pytest.raises(ValueError, match="one metadata entry per circuit"):
        runner.SampledOTOCResults([0.0], results.measurements, results.metadata[:-1])


@requires_two_pulse_fsim
def test_build_otoc_circuit_rejects_invalid_sign_and_bits():
    system = toluene_9q.toluene_9q(only_c_h1=True)
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 1, "fsim")
    with pytest.raises(ValueError, match="sign must be"):
        runner.build_otoc_circuit(forward, system, QUBITS, np.zeros(9, int), 0, None)
    with pytest.raises(ValueError, match="one initial bit per spin"):
        runner.build_otoc_circuit(forward, system, QUBITS, np.zeros(8, int), 1, None)
    with pytest.raises(ValueError, match="one qubit per spin"):
        runner.build_otoc_circuit(
            forward, system, QUBITS + [cirq.LineQubit(9)], np.zeros(9, int), 1, None
        )
    for bad_bits in ([0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, -1], [0.5] + 8 * [0]):
        with pytest.raises(ValueError, match="must be 0 or 1"):
            runner.build_otoc_circuit(forward, system, QUBITS, bad_bits, 1, None)
    # Booleans are valid bits.
    runner.build_otoc_circuit(forward, system, QUBITS, [True] + 8 * [False], 1, None)


@requires_two_pulse_fsim
def test_both_signs_give_circuits_of_the_same_depth():
    """|+> and |-> are prepared with one gate each, also when compiled for a device."""
    system = toluene_9q.toluene_9q(only_c_h1=True)
    forward = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 1, "fsim")
    for gateset in (None, compilation.fsim_target_gateset()):
        plus, minus = (
            runner.build_otoc_circuit(
                forward, system, QUBITS, np.zeros(9, int), sign, None, target_gateset=gateset
            )
            for sign in (1, -1)
        )
        assert len(plus) == len(minus)
    np.testing.assert_allclose(
        cirq.unitary(cirq.ry(-np.pi / 2)), cirq.unitary(cirq.H) @ cirq.unitary(cirq.X), atol=1e-12
    )

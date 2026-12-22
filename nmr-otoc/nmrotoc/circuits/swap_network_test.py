# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import cirq
import cirq_google
import numpy as np
import pytest
import scipy.linalg

import nmrotoc.chem.dmbp as dmbp
import nmrotoc.chem.spin_system as spin_system
import nmrotoc.chem.toluene_9q as toluene_9q
import nmrotoc.circuits.compilation as compilation
import nmrotoc.circuits.gates as gates
import nmrotoc.circuits.otocs as otocs
import nmrotoc.circuits.trotter as trotter
import nmrotoc.dataclasses as nmrotoc_dataclasses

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


def test_one_trotter_step_matches_fig_s49():
    """One step: 18 layers (13C-H1, 2 x 8 network layers, 13C-H1) and 2 + 2 x 28 gates."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1)
    assert len(forward.circuit) == 18
    assert len(_two_qubit_ops(forward.circuit)) == 58
    assert forward.final_qubits == tuple(QUBITS)  # two passes restore the order


@requires_two_pulse_fsim
def test_c_h1_conditional_phases_match_si():
    """Composite-fSim 13C-H1 gates: 1.02 rad at both ends, 2.04 rad in between, as in SI VIII.E."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 3, gate_set="fsim")
    phases = [
        abs(op.gate.phi)
        for op in forward.circuit.all_operations()
        if isinstance(op.gate, cirq.FSimGate) and op.gate.theta == 0
    ]
    np.testing.assert_allclose(phases, [1.0186, 2.0372, 2.0372, 1.0186], atol=1e-3)


@requires_two_pulse_fsim
@pytest.mark.parametrize("gate_set", ["fsim", "cz"])
def test_gate_sets_have_the_same_unitary(gate_set):
    system = _toluene()
    reference = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 2).circuit.unitary(
        qubit_order=QUBITS
    )
    other = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 2, gate_set).circuit
    assert cirq.equal_up_to_global_phase(other.unitary(qubit_order=QUBITS), reference, atol=1e-6)


@requires_two_pulse_fsim
def test_fsim_gates_are_tagged_for_two_pulse_implementation():
    """Every fSim gate carries TwoPulseFSimTag, and the Quantum Engine serializer marks it."""
    forward = trotter.swap_network_trotter_circuit(_toluene(), QUBITS, DT, 1, "fsim")
    fsim_ops = [op for op in forward.circuit.all_operations() if isinstance(op.gate, cirq.FSimGate)]
    assert len(fsim_ops) == 58
    assert all(compilation.two_pulse_fsim_tag() in op.tags for op in fsim_ops)
    message = cirq_google.CIRCUIT_SERIALIZER.serialize(cirq.Circuit(fsim_ops[0]))
    assert "translate_to_two_pulse: true" in str(message)


@requires_two_pulse_fsim
def test_fsim_gate_set_supports_tardis1_phase():
    """With dq_phase = pi/2 the fsim decomposition still equals the exact unitary."""
    system = _toluene()
    tardis1 = spin_system.SpinSystem(
        system.labels, 0, system.butterfly, system.dq, system.zz, np.pi / 2
    )
    exact = trotter.swap_network_trotter_circuit(tardis1, QUBITS, DT, 1).circuit.unitary(
        qubit_order=QUBITS
    )
    fsim = trotter.swap_network_trotter_circuit(tardis1, QUBITS, DT, 1, "fsim").circuit.unitary(
        qubit_order=QUBITS
    )
    assert cirq.equal_up_to_global_phase(fsim, exact, atol=1e-6)


def test_trotter_circuit_converges_to_exact_evolution():
    """First-order convergence to exp(-iHt): doubling the steps halves the error (all pairs covered)."""
    system = _toluene()
    exact = scipy.linalg.expm(-1j * DT * system.hamiltonian(dense=True))

    def distance(n_steps):
        u = trotter.swap_network_trotter_circuit(
            system, QUBITS, DT / n_steps, n_steps
        ).circuit.unitary(qubit_order=QUBITS)
        overlap = np.trace(exact.conj().T @ u) / exact.shape[0]
        return np.linalg.norm(u * np.exp(-1j * np.angle(overlap)) - exact, 2)

    errors = [distance(n) for n in (2, 4, 8)]
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    np.testing.assert_allclose(ratios, 2.0, atol=0.1)  # first order: error ~ 1 / n_steps


def test_swap_network_validation():
    with pytest.raises(ValueError, match="only couple to spin 1"):
        trotter.swap_network_trotter_circuit(
            toluene_9q.toluene_9q(), QUBITS, DT, 1
        )  # all C-H couplings
    with pytest.raises(ValueError, match="Need 9 qubits"):
        trotter.swap_network_trotter_circuit(_toluene(), QUBITS[:8], DT, 1)
    with pytest.raises(ValueError, match="not a multiple"):
        trotter.swap_network_factory(DT)(_toluene(), QUBITS, 0.5 * DT)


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
    circuit = trotter.alphaevolve_seed_circuit(t, 1, system.dq, system.zz, np.zeros(n))
    assert all(isinstance(op.gate, cirq.CZPowGate) for op in _two_qubit_ops(circuit))
    qubits = cirq.LineQubit.range(n)
    reverse = cirq.unitary(cirq.QubitPermutationGate([3, 2, 1, 0]))
    exact = reverse @ scipy.linalg.expm(-1j * t * system.hamiltonian(dense=True))
    u = circuit.unitary(qubit_order=qubits)
    overlap = abs(np.trace(exact.conj().T @ u)) / 2**n
    assert overlap == pytest.approx(1.0, abs=1e-4)


def test_alphaevolve_seed_factory_for_dmbp():
    """One seed step for DMBP: within the 792-CZ budget after light-cone filtering, order reversed."""
    system = dmbp.dmbp_15q()
    qubits = cirq.LineQubit.range(15)
    forward = trotter.alphaevolve_seed_factory(n_trotter_steps=1)(system, qubits, 2e-3)
    assert forward.final_qubits == tuple(reversed(qubits))
    fw, bw = otocs.light_cone_filter(
        forward.circuit, qubits[0], [forward.final_qubits[b] for b in system.butterfly]
    )
    n_cz = sum(isinstance(op.gate, cirq.CZPowGate) for op in cirq.Circuit(fw, bw).all_operations())
    assert n_cz <= 792


def test_alphaevolve_seed_rejects_negative_time_and_missing_steps():
    zero = np.zeros((2, 2))
    with pytest.raises(ValueError, match="evolution time"):
        trotter.alphaevolve_seed_circuit(-1e-3, 1, zero, zero, np.zeros(2))
    for n_steps in (-1, 0):  # zero steps cannot cover t > 0
        with pytest.raises(ValueError, match="Trotter step"):
            trotter.alphaevolve_seed_circuit(1e-3, n_steps, zero, zero, np.zeros(2))
    assert trotter.alphaevolve_seed_circuit(0.0, 0, zero, zero, np.zeros(2)) == cirq.Circuit()
    with pytest.raises(ValueError, match="Trotter step"):
        trotter.alphaevolve_seed_factory(n_trotter_steps=0)
    with pytest.raises(ValueError, match="evolution time"):
        trotter.alphaevolve_seed_factory()(_toluene(), QUBITS, -DT)


def test_alphaevolve_seed_factory_needs_one_qubit_per_spin():
    """Too many qubits would be dropped silently, too few are not a KeyError."""
    for n_qubits in (8, 10):
        with pytest.raises(ValueError, match="Need 9 qubits"):
            trotter.alphaevolve_seed_factory()(_toluene(), cirq.LineQubit.range(n_qubits), DT)


def test_alphaevolve_seed_circuit_is_empty_at_time_zero():
    """t = 0 gives no gates and the initial spin order, also when a number of steps is asked for."""
    zero = np.zeros((3, 3))
    assert trotter.alphaevolve_seed_circuit(0.0, 1, zero, zero, np.zeros(3)) == cirq.Circuit()
    forward = trotter.alphaevolve_seed_factory(n_trotter_steps=1)(_toluene(), QUBITS, 0.0)
    assert forward.circuit == cirq.Circuit() and forward.final_qubits == tuple(QUBITS)


def test_alphaevolve_seed_circuit_with_onsite_terms_converges_to_exact_evolution():
    """All three kinds of terms: first-order convergence to exp(-iHt); odd step numbers reverse."""
    rng = np.random.default_rng(5)
    n = 4
    dq = np.triu(rng.normal(scale=300, size=(n, n)), 1)
    zz = np.triu(rng.normal(scale=300, size=(n, n)), 1)
    onsite = rng.normal(scale=300, size=n)
    system = spin_system.SpinSystem(tuple("abcd"), 0, (3,), dq + dq.T, zz + zz.T, np.pi / 2)
    qubits = cirq.LineQubit.range(n)
    kwargs = dict(qubit_order=qubits, qubits_that_should_be_present=qubits)
    z_terms = sum(h * cirq.Circuit(cirq.Z(q)).unitary(**kwargs) for h, q in zip(onsite, qubits))
    t = 1e-3  # long enough for a clear Trotter error: |H| t is about 2
    without_onsite = scipy.linalg.expm(-1j * t * system.hamiltonian(dense=True))
    exact = scipy.linalg.expm(-1j * t * (system.hamiltonian(dense=True) + z_terms))
    reverse = cirq.unitary(cirq.QubitPermutationGate([3, 2, 1, 0]))

    def distance(n_steps, target):
        circuit = trotter.alphaevolve_seed_circuit(t, n_steps, system.dq, system.zz, onsite)
        assert all(isinstance(op.gate, cirq.CZPowGate) for op in _two_qubit_ops(circuit))
        u = circuit.unitary(qubit_order=qubits)
        overlap = np.trace(target.conj().T @ u) / 2**n
        return np.linalg.norm(u * np.exp(-1j * np.angle(overlap)) - target, 2)

    errors = [distance(n_steps, exact) for n_steps in (4, 8, 16)]
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    np.testing.assert_allclose(ratios, 2.0, atol=0.1)  # first order: error ~ 1 / n_steps
    assert distance(16, without_onsite) > 5 * errors[-1]  # the on-site terms are in the circuit
    odd = distance(3, reverse @ exact)  # three steps end in the reversed order
    assert distance(2, exact) > odd > errors[0] and distance(3, exact) > 3 * odd


def test_swap_network_rejects_inputs_it_cannot_implement():
    system = _toluene()
    zz = system.zz.copy()
    zz[2, 3] = zz[3, 2] = 500.0  # a ZZ coupling between two protons
    with_proton_zz = spin_system.SpinSystem(
        system.labels, 0, system.butterfly, system.dq, zz, system.dq_phase
    )
    with pytest.raises(ValueError, match="ZZ couplings"):
        trotter.swap_network_trotter_circuit(with_proton_zz, QUBITS, DT, 1)
    with pytest.raises(ValueError, match="negative"):
        trotter.swap_network_trotter_circuit(system, QUBITS, DT, -1)
    with pytest.raises(ValueError, match="positive"):
        trotter.swap_network_factory(0.0)
    single = spin_system.SpinSystem(("a",), 0, (), np.zeros((1, 1)), np.zeros((1, 1)), 0.0)
    with pytest.raises(ValueError, match="two spins"):
        trotter.swap_network_trotter_circuit(single, QUBITS[:1], DT, 1)


def _random_spin_system(n, dq_phase, seed, only_c_h1):
    """Random couplings; with only_c_h1, spin 0 couples only to spin 1 (ZZ), as in the molecules."""
    rng = np.random.default_rng(seed)
    dq, zz = (np.triu(rng.normal(size=(n, n)), 1) for _ in range(2))
    if only_c_h1:
        dq[0, :] = 0.0
        zz[0, 2:] = 0.0
        zz[1:, :] = 0.0
    return spin_system.SpinSystem(
        labels=tuple(f"s{i}" for i in range(n)),
        measurement=0,
        butterfly=(n - 1,),
        dq=dq + dq.T,
        zz=zz + zz.T,
        dq_phase=dq_phase,
    )


def _gate_unitary(circuit, q0, q1):
    qubits = [q0, q1]
    return cirq.Circuit(circuit).unitary(qubit_order=qubits, qubits_that_should_be_present=qubits)


def test_gate_unitaries_are_those_of_dq_gate_fsim():
    """Up to a global phase, dq_swap_unitary and zz_unitary are the unitaries of dq_gate_fsim."""
    rng = np.random.default_rng(2026)
    q0, q1 = cirq.LineQubit.range(2)
    for _ in range(20):
        c, z, dt = rng.normal(), rng.normal(), rng.uniform(0.1, 1.5)
        swap_gate = _gate_unitary(gates.dq_gate_fsim(dt, q0, q1, het=z, hom=c, swap=True), q0, q1)
        zz_gate = _gate_unitary(gates.dq_gate_fsim(dt, q0, q1, het=z, hom=0.0, swap=False), q0, q1)
        assert cirq.equal_up_to_global_phase(
            gates.dq_swap_unitary(c, 0.0, dt, zz=z), swap_gate, atol=1e-9
        )
        assert cirq.equal_up_to_global_phase(gates.zz_unitary(z, dt), zz_gate, atol=1e-9)
        # Control: the comparison can tell the sign of the coupling.
        assert not cirq.equal_up_to_global_phase(
            gates.dq_swap_unitary(-c, 0.0, dt, zz=z), swap_gate, atol=1e-3
        )


def test_tardis1_gate_is_dq_gate_fsim_between_the_z_rotations_of_the_xyyx_network():
    """With dq_phase = pi/2, dq_swap_unitary is the gate that nmrotoc's swap network builds for
    xyyx_flag: rz(pi/2), dq_gate_fsim with the opposite sign of hom, rz(-pi/2)."""
    rng = np.random.default_rng(2026)
    q0, q1 = cirq.LineQubit.range(2)
    for _ in range(20):
        c, z, dt = rng.normal(), rng.normal(), rng.uniform(0.1, 1.5)
        dressed = [
            cirq.rz(np.pi / 2).on(q0),
            gates.dq_gate_fsim(dt, q0, q1, het=z, hom=-c, swap=True),
            cirq.rz(-np.pi / 2).on(q1),
        ]
        tardis1_gate = gates.dq_swap_unitary(c, np.pi / 2, dt, zz=z)
        assert cirq.equal_up_to_global_phase(
            tardis1_gate, _gate_unitary(dressed, q0, q1), atol=1e-9
        )


def _trotter_step_from_nmrotoc_formulas(system, qubits, dt, n_steps):
    """The step of swap_network_trotter_circuit as a nested product formula of nmrotoc.

    Per step: the gate between spins 0 and 1 for dt/2, two passes of nmrotoc's swap network over
    the other spins (dt/2 each), and the gate between spins 0 and 1 for dt/2 (dt between steps).
    """
    n = system.n_spins
    others = spin_system.SpinSystem(
        system.labels[1:], 0, (), system.dq[1:, 1:], system.zz[1:, 1:], system.dq_phase
    )
    network = trotter.first_order_trotterize_dq_hamiltonian(
        spin_system.to_experiment(others), dt, 2
    )
    network.generating_function = trotter.make_product_formula_swap_network_dq_hamiltonian
    network.alternate_order = bool((n - 1) % 2)  # both passes start with the same layer

    def zz_gate(duration):
        def generate(formula, pair, return_pairs=False):
            gate = gates.dq_gate_fsim(duration, *pair, het=system.zz[0, 1], hom=0.0, swap=False)
            return gate, dict(enumerate(pair))

        return nmrotoc_dataclasses.ProductFormulaObj(generating_function=generate)

    sub_terms, qid_list = [zz_gate(dt / 2)], [[0, 1]]
    for step in range(n_steps):
        sub_terms += [network, zz_gate(dt if step < n_steps - 1 else dt / 2)]
        qid_list += [list(range(1, n)), [0, 1]]
    formula = nmrotoc_dataclasses.NestedProductFormulaObj(
        sub_terms=sub_terms, qid_list=qid_list, num_steps=1, concatenate=False
    )
    circuit, spin_or_qubit = trotter.compile_nested_product_formula(formula, list(qubits))
    return circuit, tuple(spin_or_qubit[spin] for spin in range(n))


@requires_two_pulse_fsim
@pytest.mark.parametrize(
    "n_spins, dq_phase, n_steps", [(5, 0.0, 2), (4, 0.0, 2), (5, np.pi / 2, 1)]
)
def test_trotter_step_is_a_nested_product_formula_of_nmrotoc(n_spins, dq_phase, n_steps):
    """Up to a global phase, swap_network_trotter_circuit has the unitary of the same step
    composed from the swap network and the gates of nmrotoc (small random systems)."""
    system = _random_spin_system(n_spins, dq_phase, seed=4, only_c_h1=True)
    qubits = cirq.LineQubit.range(n_spins)
    ours = trotter.swap_network_trotter_circuit(system, qubits, 0.4, n_steps, "fsim")
    circuit, final_qubits = _trotter_step_from_nmrotoc_formulas(system, qubits, 0.4, n_steps)
    assert final_qubits == ours.final_qubits
    assert cirq.equal_up_to_global_phase(
        circuit.unitary(qubit_order=qubits), ours.circuit.unitary(qubit_order=qubits), atol=1e-8
    )


@requires_two_pulse_fsim
def test_toluene_trotter_step_is_a_nested_product_formula_of_nmrotoc():
    """The same for one Trotter step of the 9Q toluene circuit in the fsim gate set."""
    system = _toluene()
    ours = trotter.swap_network_trotter_circuit(system, QUBITS, DT, 1, "fsim")
    circuit, final_qubits = _trotter_step_from_nmrotoc_formulas(system, QUBITS, DT, 1)
    assert final_qubits == ours.final_qubits
    assert len(_two_qubit_ops(circuit)) == len(_two_qubit_ops(ours.circuit)) == 58
    assert cirq.equal_up_to_global_phase(
        circuit.unitary(qubit_order=QUBITS), ours.circuit.unitary(qubit_order=QUBITS), atol=1e-8
    )


@pytest.mark.parametrize("n_spins, dq_phase", [(4, 0.0), (5, np.pi / 2)])
def test_alphaevolve_seed_step_is_the_swap_network_of_nmrotoc(n_spins, dq_phase):
    """One step of the seed circuit has, up to a global phase, the unitary of nmrotoc's
    first-order swap network over all spins, and leaves the spins in the same reversed order."""
    system = _random_spin_system(n_spins, dq_phase, seed=6, only_c_h1=False)
    qubits = cirq.LineQubit.range(n_spins)
    ours = trotter.alphaevolve_seed_factory(1)(system, qubits, 0.3)
    formula = trotter.first_order_trotterize_dq_hamiltonian(
        spin_system.to_experiment(system), 0.3, 1
    )
    circuit, spin_or_qubit = trotter.make_product_formula_swap_network_dq_hamiltonian(
        formula, qubits
    )
    final_qubits = tuple(spin_or_qubit[spin] for spin in range(n_spins))
    assert final_qubits == ours.final_qubits == tuple(reversed(qubits))
    assert cirq.equal_up_to_global_phase(
        circuit.unitary(qubit_order=qubits), ours.circuit.unitary(qubit_order=qubits), atol=1e-6
    )

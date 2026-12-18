# nmr-otoc-hardware

Cirq circuits of the molecular NMR-OTOC experiment, for simulators and Google Quantum processors:

> *Quantum computation of molecular geometry via many-body nuclear spin echoes*, [arXiv:2510.19550](https://arxiv.org/abs/2510.19550) (2025).

The package builds the 9-qubit `[4-13C]`-toluene swap-network circuits (TARDIS-2, composite two-pulse fSim gates) and a 15-qubit `[1-13C]`-DMBP reference and CZ seed interface (TARDIS-1), simulates them in Cirq (noiseless and with a hardware-targeted noise model), and runs them on Google Quantum processors via the Quantum Engine API. Error mitigation (Pauli-path ZNE) is not part of the package.

A tutorial notebook that uses the package is part of [ReCirq](https://github.com/quantumlib/ReCirq) (`docs/nmr_otoc/nmr_otoc_demo.ipynb`).

## Installation

From the root of the repository:

```bash
pip install -e ./nmr-otoc-hardware
```

or directly from GitHub:

```bash
pip install "nmr-otoc-hardware @ git+https://github.com/google-research/nmr-otoc.git#subdirectory=nmr-otoc-hardware"
```

Tested with Python 3.12, Cirq 1.7, and qsimcirq 0.22. To run the unit tests:

```bash
pip install -e "./nmr-otoc-hardware[testing]"
(cd nmr-otoc-hardware && pytest)
```

## Quick start

```python
import cirq
from nmr_otoc_hardware import (
    BUTTERFLY_AXIS,
    TOLUENE_BUTTERFLY_ANGLE,
    TOLUENE_TROTTER_STEP_S as DT,
    NMROTOCExperiment,
    swap_network_factory,
    toluene_9q,
)

experiment = NMROTOCExperiment(
    toluene_9q(only_c_h1=True),
    cirq.LineQubit.range(9),
    [0, DT, 2 * DT],
    swap_network_factory(DT, "fsim"),
    TOLUENE_BUTTERFLY_ANGLE,
    BUTTERFLY_AXIS,
)
print(experiment.run(cirq.Simulator(), n_repetitions=1000).otoc()["otoc"])
```

## Layout

| File | Description |
| :--- | :--- |
| `nmr_otoc_hardware/spin_system.py` | `SpinSystem`, TARDIS-1/2 conversion (`from_nmr_couplings`), sparse/dense Hamiltonian |
| `nmr_otoc_hardware/molecules.py` | 9Q toluene (SI Table III) and 15Q DMBP (SI Table IV) couplings, time steps, butterfly angles |
| `nmr_otoc_hardware/reference.py` | `exact_otoc` — Trotter-free reference via dense diagonalization (9Q) or Haar typicality (15Q) |
| `nmr_otoc_hardware/circuits.py` | 9Q swap-network Trotter circuit, double-sided `light_cone_filter`, two-pulse fSim hardware transforms, 15Q CZ seed circuit, JSON/QASM circuit loader |
| `nmr_otoc_hardware/nmr_otoc_experiment.py` | `build_otoc_circuit`, `NMROTOCExperiment`, `NMROTOCResults` |
| `nmr_otoc_hardware/noise.py` | `HardwareTargetedAsymmetricNoise` (from the RCS tutorial), `OTOCNoiseModel`, `paper_noise_model` |
| `nmr_otoc_hardware/*_test.py` | Unit tests verifying Hamiltonians, gate counts, Trotter OTOCs, hardware transforms, and noise channels |

## Hardware path (9Q two-pulse fSim)

- **Block protection:** $U(t)$ and $U(t)^\dagger$ are compiled separately with `fsim_target_gateset()` and wrapped as `cirq.CircuitOperation` blocks so optimizers never cancel $U^\dagger U \to I$ for the Loschmidt control.
- **Calibrated gate form (`to_calibrated_fsim_form`):** folds swap-type fSim angles into $\theta \in (0, \pi/2]$ and $\phi \in [0, \pi]$ (preserving `cirq_google.TwoPulseFSimTag`), and emits CPHASE ($\theta = 0$) as untagged `cirq.CZ ** (-phi / pi)` so only the conditional-phase pulse is played. $U(t)^\dagger$ reuses the calibrations of $U(t)$, reducing the 5-step circuit from 62 to 30 distinct calibrated two-qubit gates (29 swap fSim + 1 CPHASE).
- **Moment separation & decoupling:** `separate_single_qubit_moments` isolates single-qubit gates from two-qubit layers, and `with_dynamical_decoupling` inserts $X / X^{-1}$ pulses on idle qubits (its option `spacing` lowers the pulse rate of single qubits).

## Conventions

- Spin $i$ starts on `qubits[i]` with qubit 0 as the 13C measurement spin (big-endian ordering).
- Couplings in rad/s, times in seconds, NMR inputs ($D_{ij}, J_{ij}$) in Hz; one TARDIS cycle per step ($378\,\mu\text{s}$ for TARDIS-2, $252\,\mu\text{s}$ for TARDIS-1).
- Pauli Hamiltonian (Eq. S110): $H = \sum_{i<j} c_{ij}[\cos a\,(X_iX_j - Y_iY_j) + \sin a\,(X_iY_j + Y_iX_j)] + \sum_{i<j} z_{ij} Z_iZ_j$, with $z_{Ci} = \tfrac{\pi}{9}(D_{Ci} + J_{Ci}/2)$, $c_{ij} = -\tfrac{\pi}{2}D_{ij}$, $a = 0$ (TARDIS-2) and $z_{Ci} = \tfrac{\pi}{3}(D_{Ci} + J_{Ci}/2)$, $c_{ij} = \tfrac{1}{2}D_{ij}$, $a = \pi/2$ (TARDIS-1).
- OTOC: $C(t) = \mathrm{Tr}[X_C\, W X_C W^\dagger]/2^n$ with $W = U(t)^\dagger V_H U(t)$, estimated by averaging $\mathrm{sign} \times \langle X_C \rangle$ over 13C in $|\pm\rangle$ and random proton bitstrings alongside the Loschmidt echo ($V_H = I$).
- Noise model: gate errors are Pauli errors. `paper_noise_model` takes the two-qubit error as the XEB cycle error (one two-qubit gate and two single-qubit gates, SI VIII.A) and removes the two single-qubit gates.

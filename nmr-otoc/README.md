# nmr-otoc

Contains files to assist in the generation of molecular Hamiltonians, the simulation of OTOCs in real NMR systems, and to generate and test different Trotterization/product formula methods.

# Contents

```text
nmr-otoc/
├─ pyproject.toml             Package installation and dependencies
├─ nmrotoc/                   Core Python package
│  ├─ dataclasses.py          Shared dataclasses (see also chem/molecule.py)
│  ├─ chem/                   Chemistry and PDB structure utilities
│  │  ├─ check_quality.py     Checking PDB structures for clashes and missing residues
│  │  ├─ clean_pdb.py         Filtering, conformer averaging, and fixing PDB files
│  │  ├─ dmbp.py              Couplings of [1-13C]-DMBP (15 spins, arXiv:2510.19550)
│  │  ├─ hamiltonians.py      Generating spin Hamiltonians from molecular data
│  │  ├─ manipulation.py      Manipulating molecules (e.g., choosing/shifting submolecules)
│  │  ├─ molecule.py          Dataclasses for representing molecules
│  │  ├─ pdb_extraction.py    Querying RCSB PDB and extracting atomic coordinates
│  │  ├─ spin_system.py       Effective spin Hamiltonian from NMR couplings (no OpenFermion)
│  │  ├─ toluene.py           Classes for representing toluene (molecule in experiment)
│  │  └─ toluene_9q.py        Couplings of [4-13C]-toluene (9 spins, arXiv:2510.19550)
│  ├─ circuits/               Quantum circuit generation
│  │  ├─ compilation.py       Optimizing circuits for the device
│  │  ├─ gates.py             Quantum gate definitions
│  │  ├─ otocs.py             OTOC circuit generation
│  │  ├─ time_evolution.py    Detailed time evolution (DREAM pulses)
│  │  └─ trotter.py           Representing and generating Trotter circuits
│  ├─ hardware/               Running the experiment on Google Quantum processors
│  │  ├─ noise.py             Noise model for the hardware circuits
│  │  └─ runner.py            Circuits, execution and estimate of the sampled OTOC
│  ├─ math/                   Fundamental math routines
│  │  ├─ exact_otoc.py        Exact OTOC reference (dense or random states, no OpenFermion)
│  │  ├─ graphs.py            Graph algorithms
│  │  └─ operators.py         Linear algebra and operator generation
│  └─ scripts/                Simulation runner routines
│     └─ otocs.py             Infinite-temperature OTOC simulation runner
└─ tutorials/                 Jupyter notebook tutorials
   └─ trotter_tutorial.ipynb  Walkthrough of Trotterization methods
```

# Recommended tutorials

- tutorials/trotter_tutorial.ipynb  --- explains how Trotter methods here work
- tutorials/toluene_data_generation.ipynb --- shows how to generate data from the molecule class

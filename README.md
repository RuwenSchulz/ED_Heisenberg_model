# ED_Heisenberg_model

Exact diagonalisation for spin chains. You give it a chain of spins, spin 1/2, 1, 3/2 or any mix
of them. It builds the Heisenberg Hamiltonian, finds the lowest states and tells you how
entangled they are.

![Entanglement spectrum of the spin-1 chain across the Haldane to large-D transition](docs/entanglement_pairs.png)

This is the picture the code was written for. In the Haldane phase of the spin-1 chain every
level of the entanglement spectrum comes in pairs, and that pairing is how the topological phase
shows itself. A strong single-ion anisotropy D pushes the chain into the trivial large-D phase,
and unpaired levels appear.

I wrote the code in 2021 for my bachelor thesis on topological phases of the spin-1 Heisenberg
chain and cleaned it up in 2026.

[![Open the tutorial in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuwenSchulz/ED_Heisenberg_model/blob/main/ed_1D_spinchain/Tutorial.ipynb)

## Getting started

```sh
pip install .
```

```python
import ed_1D_spinchain as ed

basis = ed.Basis([1] * 12, sz=0)          # twelve spin-1 sites, total S^z = 0
H = ed.hamiltonian(basis, D=0.3, bc=1)    # Heisenberg ring with single-ion anisotropy
E, psi = ed.lowest_states(H, k=4)         # four lowest energies and states

ground = psi[:, 0]
print(ed.entanglement_spectrum(ground, basis, n_left=6))
print(ed.entanglement_entropy(ground, basis, n_left=6))
```

The [tutorial](ed_1D_spinchain/Tutorial.ipynb) goes through the figures of the thesis one by one.
It runs in Colab with the button above.

## The model

$$
H = \sum_i \Big[ J_z S^z_i S^z_{i+1} + J_{xy} \big(S^x_i S^x_{i+1} + S^y_i S^y_{i+1}\big)
    + D (S^z_i)^2 - h S^z_i - g S^x_i \Big]
$$

Every term has its own keyword, and all of them can be switched off. `bc` sets the bond between
the last and the first site, so `bc=0` is an open chain and `bc=1` a ring. With `twist=np.pi`
that bond flips the sign of its $S^x$ and $S^y$ parts, which is the twisted ring of the thesis and
of the figure above.

## How it works

The Hamiltonian keeps the total $S^z$ fixed, so it falls apart into blocks. The code builds the
block you ask for directly and never touches the rest.

<p align="center"><img src="docs/hamiltonian_blocks.png" width="620" alt="The Hamiltonian of three spin-1 sites, before and after sorting the basis by the total S^z"></p>

Each basis state is stored as one integer with one digit per site. Looking up states, building
operators and cutting the chain in two then become array operations. For the entanglement
spectrum the state vector is reshaped into a matrix, left half of the chain as rows and right
half as columns, and its singular values are the Schmidt values.

## Speed

<p align="center"><img src="docs/speed.png" width="520" alt="Run time of the 2021 code and of the current code for the spin-1 chain"></p>

The 2021 version looped over every basis state in Python. Now a spin-1 chain of 14 sites takes a
few seconds, and almost all of that time goes into scipy's eigenvalue solver.

## Tests

`pytest` runs the tests. They compare the code with results that are known independently, such
as free fermions, the Bethe ansatz and a Hamiltonian built by brute force from Kronecker
products.

## Coming from the 2021 version

The function names changed, and there is no global state any more. The new code gives the same
Hamiltonians as the old one, bit for bit. Watch out for one thing. The 2021 `bc=-1` flipped the
whole boundary bond, $S^zS^z$ included, while the thesis flips only $S^x$ and $S^y$
(`bc=1, twist=np.pi`).

[docs/DETAILS.md](docs/DETAILS.md) has the old and new names side by side, the conventions, the
bugs the old code had and the full timings. The DMRG calculations of the thesis are in
`DMRG_Tenpy.ipynb` and use [TeNPy](https://github.com/tenpy/tenpy).

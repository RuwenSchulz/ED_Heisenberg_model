# ED_Heisenberg_model

Exact diagonalisation of one-dimensional chains of spins. Every site can carry its own spin
S = 1/2, 1, 3/2, …. The package builds the Heisenberg chain with an Ising anisotropy, a
single-ion anisotropy, longitudinal and transverse fields and a tunable bond between the last
and the first site. It restricts the chain to a sector of fixed S^z_tot, finds the lowest
states, and computes Schmidt values, entanglement spectra, entropies, correlations and the
action of spin rotations and of the reflection.

The code was written in 2021 for a bachelor thesis on topological phases of the spin-1
Heisenberg chain and was rewritten in 2026. The rewrite gives the same Hamiltonians bit for bit.
For the spin-1 chain at L = 14 a ground-state and entanglement calculation takes 5 s instead of
400 s (see [Speed](#speed)). The 2021 version is commit `d45a5ed`.

[![Open the tutorial in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuwenSchulz/ED_Heisenberg_model/blob/main/ed_1D_spinchain/Tutorial.ipynb)

## Installation

```sh
pip install .                  # numpy, scipy, threadpoolctl
pip install ".[test,tutorial]" # pytest, matplotlib, jupyter
```

The package needs Python 3.9 or newer. It can also be used without installing, from the
repository root.

## Example

```python
import numpy as np
import ed_1D_spinchain as ed

basis = ed.Basis([1] * 12, sz=0)                 # spin-1 chain, L = 12, S^z_tot = 0
H = ed.hamiltonian(basis, J_z=1, J_xy=1, D=0.3, bc=1)
E, psi = ed.lowest_states(H, k=4)                # energies ascending, states as columns
gs = psi[:, 0]

lam = ed.entanglement_spectrum(gs, basis, n_left=6)          # eigenvalues of rho, largest first
lam, sz_left = ed.entanglement_spectrum(gs, basis, 6, return_sz=True)
S = ed.entanglement_entropy(gs, basis, n_left=6)
zz = ed.correlation_zz(basis, gs)                            # <S^z_i S^z_j>
Rz = ed.rotation(basis, "z", np.pi)                          # exp(-i pi S^z_tot)
print(E, S, ed.expectation(Rz, gs))
```

Mixed chains work the same way, e.g. `ed.Basis([0.5, 1, 1, 1, 0.5])`.

## The model

$$
H = \sum_{i=0}^{L-2} \Big[ J_z S^z_i S^z_{i+1} + \tfrac{J_{xy}}{2}\big(S^+_i S^-_{i+1} + S^-_i S^+_{i+1}\big) \Big]
  + bc\,\Big[ J_z S^z_{L-1} S^z_0 + \tfrac{J_{xy}}{2}\big(e^{i\theta} S^+_{L-1} S^-_0 + e^{-i\theta} S^-_{L-1} S^+_0\big) \Big]
  + \sum_{i=0}^{L-1} \Big[ D (S^z_i)^2 - h S^z_i - g S^x_i \Big]
  - \sum_{(i,p)\,\in\,\text{pins}} p\, S^z_i
$$

`hamiltonian(basis, J_z, J_xy, D, h, g, bc, twist, pins)` returns this as a sparse matrix, with
θ = `twist`. The exchange term equals J_xy (S^x S^x + S^y S^y).

The boundary bond is set by two numbers. `bc` multiplies the whole bond, so `bc=0` is an open
chain and `bc=1` a ring. `twist` puts a phase on its x-y part only. The twisted ring of the
thesis (anti-periodic boundary conditions, APBC, Sec. 4.2), with S^x S^x and S^y S^y flipped and
S^z S^z kept, is `bc=1, twist=np.pi`. The 2021 code had no twist and used `bc=-1` for APBC,
which flips S^z S^z as well. Both versions give a half-chain entanglement spectrum in exact pairs
in the Haldane phase; `tests/test_entanglement.py` checks that for both.

The transverse field `g` breaks S^z_tot conservation, so it needs the full basis.

## Conventions

A basis state is a list of local levels n_i = S_i + m_i, with n = 0 meaning m = −S. It is stored
as the integer code Σ n_i w_i, with site 0 as the most significant digit. The states are
therefore ordered lexicographically in (n_0, n_1, …), as in 2021. `Basis(spins, sz=...)` keeps
only the states with that S^z_tot, in the same order, and is built site by site without listing
the full Hilbert space. `sz` may be a half-integer.

Matrices follow `O[row, col] = <row|O|col>`, so `sp(basis, i)` raises m_i.

An entanglement cut is given by `n_left`, the number of sites in the left block. The 2021
functions took `cut`, the index of the last left site, so `n_left = cut + 1`. Because of the
digit order a state vector reshapes into the coefficient matrix C[left, right]. Its singular
values are the Schmidt values Λ_α, and `entanglement_spectrum` returns λ_α = Λ_α², the
eigenvalues of the reduced density matrices. In a sector C is block diagonal in the S^z of the
left block. The decomposition is done block by block, and `return_sz=True` gives that quantum
number for every value.

`lowest_states` uses dense `eigh` below 500 states and Lanczos (`eigsh`) above. The Lanczos
start vector comes from `seed`, so a run is reproducible even when the lowest level is
degenerate. It caps BLAS at one thread during Lanczos (`blas_threads`), because Lanczos does only
vector-sized BLAS work. With 24 threads on a busy machine it was 6 times slower.

## What is where

| module | contents |
|---|---|
| `basis.py` | `Basis`: codes, sectors, index lookup, `two_m`, `configurations`, `sz_order`, `label`, `find` |
| `operators.py` | `sz`, `sp`, `sm`, `sx`, `sy`, `sz_sz`, `exchange` (S^+_i S^-_j), `sz_total`, `spin_squared`, `spin_squared_total`, `expectation`, `correlation_zz`, `correlation_pm` |
| `hamiltonian.py` | `hamiltonian`, `lowest_states` |
| `entanglement.py` | `coefficient_matrix`, `schmidt_values`, `entanglement_spectrum`, `entanglement_entropy`, `reduced_density_matrix` |
| `states.py` | `product_state`, `random_state`, `embed` (a sector vector into the full basis) |
| `symmetry.py` | `rotation` (operator), `rotate` (on a vector, site by site), `reflection`, `reflection_permutation`, `parity_basis` (even or odd subspace of the reflection), `local_spin_matrices` |
| `Tutorial.ipynb` | the exact-diagonalisation figures of the thesis, numbered by thesis section |
| `bench/bench.py` | timings, optionally against the 2021 code |
| `tests/` | the checks below |

## Tests

```sh
pytest
```

Most of the 46 tests compare with answers that do not come from this code. The Hamiltonian is checked
entry by entry against a Kronecker-product construction for seven chains, mixed spins, fields,
pins and twists included. The XX chain and the transverse-field Ising chain are checked against
their free-fermion ground-state energies, and the spin-1/2 ring at L = 4, 6, 8 against the
Bethe-ansatz energies. The sectors must partition the full basis and rebuild its spectrum.
The spin operators must obey [S^x, S^y] = i S^z and S² = S(S+1). The Schmidt values must match
both reduced density matrices, a singlet must give ln 2, and the twisted spin-1 ring must give
an entanglement spectrum in exact pairs. The reflection must commute with H, and its even
sector of the open spin-1 chain at L = 6 must have dimension 74 and the ground-state energy
−7.370274969424623 of the 2021 tutorial.

Separately, the rewrite was run against the 2021 code on 15 Hamiltonians (spin 1/2, 1 and
mixed chains up to spin 3/2, full basis and sectors, every coupling, `bc` = 0, 1, −1, −0.3,
pins). All 15 matrices and their basis orders are identical bit for bit. On six states the
coefficient matrices are identical, and the reduced density matrices and entanglement spectra
agree to 2·10⁻¹⁵.

## Speed

Open Heisenberg chain (J_z = J_xy = 1), sector S^z_tot = 0, the three lowest states and the
entanglement spectrum of the half chain. Measured with `python bench/bench.py --old <checkout of
d45a5ed>` on an AMD Ryzen 9 9900X, one BLAS thread for both versions, on a machine busy with other
jobs; the short cases are the best of three runs. The 2021 code builds the full basis first and
filters it inside `Hamiltonian`, so its "basis" column is the full enumeration. It was not run
where the full Hilbert space exceeds 5·10⁶ states, since it keeps that basis in Python
dictionaries.

| S | L | dim | basis | H | 3 lowest | ES | total | 2021 basis | 2021 H + 3 lowest | 2021 ES | 2021 total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 141 | 0.05 ms | 0.16 ms | 0.53 ms | 0.13 ms | 0.86 ms | 4.66 ms | 5.83 ms | 4.27 ms | 14.8 ms |
| 1 | 8 | 1,107 | 0.10 ms | 0.33 ms | 4.85 ms | 0.22 ms | 5.5 ms | 41.4 ms | 32.2 ms | 17.8 ms | 91.4 ms |
| 1 | 10 | 8,953 | 0.40 ms | 1.77 ms | 24.3 ms | 0.69 ms | 27.2 ms | 414 ms | 310 ms | 202 ms | 926 ms |
| 1 | 12 | 73,789 | 2.84 ms | 17.8 ms | 232 ms | 4.92 ms | 258 ms | 3.98 s | 3.67 s | 8.24 s | 15.9 s |
| 1 | 14 | 616,227 | 24.7 ms | 262 ms | 4.91 s | 52.6 ms | 5.25 s | 39.7 s | 50 s | 311 s | 401 s |
| 0.5 | 12 | 924 | 0.17 ms | 0.49 ms | 16.8 ms | 0.31 ms | 17.8 ms | 30.1 ms | 29.7 ms | 14.1 ms | 73.9 ms |
| 0.5 | 16 | 12,870 | 0.59 ms | 2.88 ms | 30.1 ms | 0.95 ms | 34.5 ms | 555 ms | 649 ms | 655 ms | 1.86 s |
| 0.5 | 20 | 184,756 | 7.38 ms | 54.9 ms | 558 ms | 13.9 ms | 634 ms | 9.42 s | 11.6 s | 37.7 s | 58.7 s |
| 0.5 | 24 | 2,704,156 | 125 ms | 2.56 s | 14.6 s | 334 ms | 17.6 s | – | – | – | – |

For the spin-1 chain at L = 14 the basis is 1600 times faster and the entanglement spectrum 5900
times. The whole run takes 5.2 s instead of 401 s. Lanczos (`scipy.sparse.linalg.eigsh`, the same
in both versions) now takes 94 % of that, so a further gain would have to come from more symmetry
sectors (momentum, parity, spin flip) or a faster matrix-vector product.

## Changes from the 2021 version

The 2021 code kept the basis as dictionaries keyed by `str(list)` in a module of global
variables, and built every operator with a Python loop over all basis states. The entanglement
functions built one sparse projector per state of a block and looped over the whole basis for
each. The rewrite keeps the basis as sorted integer codes, builds every operator with array
operations, and reads the Schmidt decomposition off the reshaped state vector. There is no
global state; every function takes the basis it works on.

The old names map as follows.

| 2021 | now |
|---|---|
| `createbasis(spins)`, `createbasis_fast` | `basis = Basis(spins)` |
| `createbasis_block(2M, spins)`, `filter_basisstates(2M)`, `Hamiltonian(block=2M)` | `Basis(spins, sz=M)` |
| `sort_basis_s_z()` | `p = basis.sz_order()`, then `H[p][:, p]` |
| `Hamiltonian(bc, D, J_z, J_xy, h, g, k, state, block, pin)` | `H = hamiltonian(basis, bc=…, D=…, J_z=…, J_xy=…, h=…, g=…, pins=…)`, then `E, v = lowest_states(H, k)` |
| `variables.spectrum`, `variables.states`, `variables.groundstate` | `E`, `v`, `v[:, 0]` |
| `S_z_i(i)`, `S_x_i(i)` | `sz(basis, i)`, `sx(basis, i)` |
| `S_up_i_neu(i)`, `S_down_i_neu(i)` | `sm(basis, i)`, `sp(basis, i)` (the 2021 names were swapped) |
| `S_y_i2(i)` | `-sy(basis, i)` |
| `S_down_up_i(i)` | `exchange(basis, i, i + 1).T` |
| `S_z_tot()`, `casimir_operator_tot()` | `sz_total(basis)`, `spin_squared_total(basis)` |
| `expectation(O)`, `expectationvalue_S_z_i(i)` | `expectation(O, psi)` |
| `correlation_matrix_S_z_i_S_z_j()` | `correlation_zz(basis, psi)` |
| `correlation_matrix_S_up_i_S_down_j()` | `correlation_pm(basis, psi)` |
| `rotation_z(a)`, `rotation_x(a)` | `rotation(basis, "z", -np.pi * a)`, `rotation(basis, "x", -np.pi * a)` |
| `rotation_z_i(a, i)`, `rotation_x_i(a, i)` | the same with `sites=[i]` |
| `densitymatrix_left(cut)`, `densitymatrix_right(cut)` | `reduced_density_matrix(psi, basis, cut + 1, keep="left" / "right")` |
| `entanglement_spectrum(cut, k=k)` | `entanglement_spectrum(psi, basis, cut + 1)[:k]` |
| `entanglement_entropy(cut)` | `entanglement_entropy(psi, basis, cut + 1)` |
| tutorial `schmidt_basis_cij(cut)` | `coefficient_matrix(psi, basis, cut + 1)` |
| `random_state(spins)` | `random_state(basis, kind="uniform")` |
| `back_to_full_basis(psi)` | `embed(psi, sector_basis, full_basis)` |
| tutorial `bond_centered_inversion(cut)` | `reflection_permutation(basis)` |

The comparison with the 2021 code turned up these faults in it. None of them touches the
Hamiltonian, the energies or the entanglement spectra of a given state.

- `S_up_i_neu` built S^- and `S_down_i_neu` built S^+, and `S_y_i2` was −S^y. `S_x_i` was correct.
- `S_y_i` returned (S^x)², and `time_reversal` used it and applied site 0 twice.
- `casimir_operator_tot` computed (S^x_tot)² − (S^y_tot)² + 2 (S^z_tot)². On the chain
  (1/2, 1, 3/2) it differs from S_tot² by up to 9.
- `correlation_matrix_S_up_i_S_down_j` and its conjugate ignored j. Every row held the
  nearest-neighbour exchange ⟨S^-_i S^+_{i+1}⟩.
- `entanglement_entropy` failed on a full basis; in a sector it was right.
- `entanglement_spectrum` and the projectors left the global chain length and basis size at the
  values of a block, so a later call without `createbasis` used the wrong chain.
- An empty sector (e.g. S^z_tot = 1/2 for integer total spin) gave an empty matrix; it now raises.
- `eigsh` started from a random vector, so a degenerate ground state came back as a different
  vector in every run.
- With current numpy and scipy the correlation matrices and the rotations no longer ran.

Six cells of the 2021 tutorial could not run. Four called `createbasiss`, which does not exist
(one also used the renamed `variables.mapbasisstates`), one used `timeit` without importing it,
and with current scipy the parity cell fails on `eigsh(…, k=0.6 * L)`. The degeneracy plots
showed −2 ln λ_α, twice the usual entanglement energies −2 ln Λ_α = −ln λ_α shown now; the
degeneracies are the same. They also used the full basis, where the ground state is a degenerate
multiplet and the plotted spectrum depended on the random start vector; they now use
S^z_tot = 0. The random state of the
area-law figure has all amplitudes in [0, 1), so it contains the equal-weight superposition of
all basis states; the figure now also shows a Gaussian random state.

## DMRG notebook

`DMRG_Tenpy.ipynb` holds the DMRG calculations of the thesis with
[TeNPy](https://github.com/tenpy/tenpy). They cover a finite chain with a tunable boundary bond,
the order parameters of time reversal and Z2×Z2 on infinite MPS, the Haldane and surface gaps,
the correlation length from the transfer matrix, the entanglement entropy, correlation functions
and the string order parameter. The notebook was not changed. Its boundary bond with `bc = -1`
flips only S^x S^x and S^y S^y, as the thesis defines APBC, which is `bc=1, twist=np.pi` here.

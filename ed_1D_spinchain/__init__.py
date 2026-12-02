"""Exact diagonalisation of one-dimensional chains of spins of any size S.

Quick start::

    from ed_1D_spinchain import Basis, hamiltonian, lowest_states, entanglement_spectrum

    basis = Basis([1] * 10, sz=0)             # spin-1 chain, L = 10, sector S^z_tot = 0
    H = hamiltonian(basis, J_z=1, J_xy=1, D=0.5)
    E, psi = lowest_states(H, k=4)
    lam = entanglement_spectrum(psi[:, 0], basis, n_left=5)

See README.md for the model, the conventions and a table from the 2021 functions.
"""
from .basis import Basis
from .entanglement import (coefficient_matrix, entanglement_entropy, entanglement_spectrum,
                           reduced_density_matrix, schmidt_values)
from .hamiltonian import hamiltonian, lowest_states
from .operators import (correlation_pm, correlation_zz, exchange, expectation, sm, sp,
                        spin_squared, spin_squared_total, sx, sy, sz, sz_sz, sz_total)
from .states import embed, product_state, random_state
from .symmetry import (local_spin_matrices, parity_basis, reflection, reflection_permutation,
                       rotate, rotation)

__version__ = "2.0.0"

__all__ = [
    "Basis", "hamiltonian", "lowest_states",
    "sz", "sp", "sm", "sx", "sy", "sz_sz", "exchange", "sz_total", "spin_squared",
    "spin_squared_total", "expectation", "correlation_zz", "correlation_pm",
    "coefficient_matrix", "schmidt_values", "entanglement_spectrum", "entanglement_entropy",
    "reduced_density_matrix",
    "product_state", "random_state", "embed",
    "local_spin_matrices", "rotation", "rotate", "reflection_permutation", "reflection",
    "parity_basis",
]

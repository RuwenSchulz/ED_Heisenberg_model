"""Schmidt decomposition of a chain state across one bond.

The chain is cut into a left block (the first ``n_left`` sites) and a right block (the rest).
Because site 0 is the most significant digit of a basis code, the code splits as

    code = left_code * dim_right + right_code,

so a state vector ``psi`` is the coefficient matrix C[left_code, right_code]. Its singular values
are the Schmidt values Lambda_a, and Lambda_a^2 are the eigenvalues of both reduced density
matrices. In an S^z_tot sector C is block diagonal in the S^z of the left block, and the
decomposition is done block by block.

The 2021 functions took ``cut`` = index of the last site of the left block; here
``n_left = cut + 1``.
"""
from __future__ import annotations

import numpy as np

from .basis import Basis

__all__ = [
    "coefficient_matrix", "schmidt_values", "entanglement_spectrum", "entanglement_entropy",
    "reduced_density_matrix",
]


def _split(basis: Basis, psi, n_left: int):
    if not 0 < n_left < basis.L:
        raise ValueError(f"n_left must be between 1 and L-1 = {basis.L - 1}, got {n_left}")
    psi = np.asarray(psi).ravel()
    if psi.size != basis.dim:
        raise ValueError(f"state has {psi.size} components, basis has {basis.dim}")
    dim_right = int(basis.weights[n_left - 1])
    dim_left = int(np.prod(basis.dims[:n_left]))
    left, right = np.divmod(basis.states, dim_right)
    return psi, left, right, dim_left, dim_right


def coefficient_matrix(psi, basis: Basis, n_left: int) -> np.ndarray:
    """Dense C with psi = sum C[l, r] |l>|r>; rows and columns in the full block bases.

    This is the matrix the 2021 tutorial called ``schmidt_basis_cij``.
    """
    psi, left, right, dl, dr = _split(basis, psi, n_left)
    C = np.zeros((dl, dr), dtype=psi.dtype)
    C[left, right] = psi
    return C


def reduced_density_matrix(psi, basis: Basis, n_left: int, keep: str = "left") -> np.ndarray:
    """Dense reduced density matrix of the left (``keep='left'``) or right block."""
    C = coefficient_matrix(psi, basis, n_left)
    if keep == "left":
        return C @ C.conj().T
    if keep == "right":
        return C.T @ C.conj()
    raise ValueError("keep must be 'left' or 'right'")


def schmidt_values(psi, basis: Basis, n_left: int, return_sz: bool = False):
    """Schmidt values Lambda_a across the cut after ``n_left`` sites, largest first.

    With ``return_sz=True`` also returns the S^z of the left block for each value; that needs
    a basis with fixed S^z_tot. Values are not truncated, so tiny ones (~1e-16) appear where
    the state has lower Schmidt rank.
    """
    psi, left, right, dl, dr = _split(basis, psi, n_left)
    if basis.is_full:
        if return_sz:
            raise ValueError("S^z labels need a basis with fixed S^z_tot")
        C = np.zeros((dl, dr), dtype=psi.dtype)
        C[left, right] = psi
        s = np.linalg.svd(C, compute_uv=False)
        return s
    two_m_left = np.zeros(basis.dim, dtype=np.int64)
    for i in range(n_left):
        two_m_left += basis.two_m(i)
    vals, labels = [], []
    for t in np.unique(two_m_left):
        sel = two_m_left == t
        lu, li = np.unique(left[sel], return_inverse=True)
        ru, ri = np.unique(right[sel], return_inverse=True)
        B = np.zeros((lu.size, ru.size), dtype=psi.dtype)
        B[li, ri] = psi[sel]
        s = np.linalg.svd(B, compute_uv=False)
        vals.append(s)
        labels.append(np.full(s.size, t / 2.0))
    vals, labels = np.concatenate(vals), np.concatenate(labels)
    order = np.argsort(-vals, kind="stable")
    return (vals[order], labels[order]) if return_sz else vals[order]


def entanglement_spectrum(psi, basis: Basis, n_left: int, return_sz: bool = False):
    """Eigenvalues lambda_a = Lambda_a^2 of the reduced density matrix, largest first.

    The 2021 ``entanglement_spectrum(cut, k=k)`` returned the first ``k`` of these, with
    ``n_left = cut + 1``. The "entanglement energies" are ``-log(lambda_a)``.
    """
    out = schmidt_values(psi, basis, n_left, return_sz=return_sz)
    if return_sz:
        return out[0] ** 2, out[1]
    return out**2


def entanglement_entropy(psi, basis: Basis, n_left: int) -> float:
    """Von Neumann entropy -sum_a lambda_a log(lambda_a), natural log."""
    lam = entanglement_spectrum(psi, basis, n_left)
    lam = lam[lam > 1e-300]
    return float(-np.sum(lam * np.log(lam)))

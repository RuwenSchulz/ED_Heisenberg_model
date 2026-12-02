"""Spin rotations and the reflection i -> L-1-i of the chain.

Rotations are products of single-site rotations exp(-i angle S^a_i). They are built from the
(2S+1)-dimensional site matrices and never by exponentiating a matrix of the size of the
Hilbert space. Rotations about z are diagonal and work in a sector; rotations about x or y need
the full basis.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from .basis import Basis

__all__ = [
    "local_spin_matrices", "rotation", "rotate", "reflection_permutation", "reflection",
    "parity_basis",
]


def local_spin_matrices(two_s: int):
    """(S^x, S^y, S^z) of one spin S = two_s/2, rows and columns ordered m = -S, ..., S."""
    m = (np.arange(two_s + 1) * 2 - two_s) / 2.0
    S = two_s / 2.0
    sp = np.diag(np.sqrt(S * (S + 1) - m[:-1] * (m[:-1] + 1)), k=-1)  # <m+1|S^+|m>
    sx = (sp + sp.T) / 2
    sy = (sp - sp.T) / 2j
    return sx, sy, np.diag(m)


def _local_rotation(two_s: int, axis: str, angle: float) -> np.ndarray:
    sx, sy, sz = local_spin_matrices(two_s)
    gen = {"x": sx, "y": sy, "z": sz}[axis]
    return sla.expm(-1j * angle * gen)


def _sites(basis, sites):
    return range(basis.L) if sites is None else list(sites)


def rotation(basis: Basis, axis: str, angle: float, sites=None) -> sps.csr_matrix:
    """exp(-i angle sum_{i in sites} S^axis_i) as a sparse matrix (all sites by default).

    About x or y the matrix is dense in the full basis; for anything but short chains use
    :func:`rotate` on a vector instead.
    """
    sites = _sites(basis, sites)
    if axis == "z":
        ph = np.zeros(basis.dim)
        for i in sites:
            ph += basis.two_m(i) / 2.0
        return sps.diags(np.exp(-1j * angle * ph), format="csr")
    if not basis.is_full:
        raise ValueError(f"a rotation about {axis} changes S^z_tot; use a full basis")
    sel = set(sites)
    out = sps.identity(1, dtype=complex, format="csr")
    for i in range(basis.L):
        loc = (_local_rotation(int(basis.two_s[i]), axis, angle) if i in sel
               else np.eye(basis.dims[i]))
        out = sps.kron(out, sps.csr_matrix(loc), format="csr")
    out.eliminate_zeros()
    return out


def rotate(psi, basis: Basis, axis: str, angle: float, sites=None) -> np.ndarray:
    """Apply exp(-i angle sum_{i in sites} S^axis_i) to a vector, site by site."""
    psi = np.asarray(psi).ravel()
    sites = _sites(basis, sites)
    if axis == "z":
        ph = np.zeros(basis.dim)
        for i in sites:
            ph += basis.two_m(i) / 2.0
        return np.exp(-1j * angle * ph) * psi
    if not basis.is_full:
        raise ValueError(f"a rotation about {axis} changes S^z_tot; use a full basis")
    T = psi.astype(complex).reshape(tuple(basis.dims))
    for i in sites:
        R = _local_rotation(int(basis.two_s[i]), axis, angle)
        T = np.moveaxis(np.tensordot(R, T, axes=([1], [i])), 0, i)
    return T.reshape(-1)


def reflection_permutation(basis: Basis) -> np.ndarray:
    """``perm[k]`` is the index of the mirror image (site i -> L-1-i) of state ``k``.

    The spins must read the same backwards. The 2021 tutorial's ``bond_centered_inversion(cut)``
    is this map for every ``cut``: reversing the two halves and swapping them reverses the
    whole chain.
    """
    if tuple(basis.two_s) != tuple(basis.two_s[::-1]):
        raise ValueError("the reflection needs a chain whose spins read the same backwards")
    mirrored = np.zeros(basis.dim, dtype=np.int64)
    for i in range(basis.L):
        mirrored += basis.level(i) * basis.weights[basis.L - 1 - i]
    return basis.index(mirrored)


def reflection(basis: Basis) -> sps.csr_matrix:
    """The reflection as a sparse permutation matrix."""
    perm = reflection_permutation(basis)
    n = basis.dim
    return sps.csr_matrix((np.ones(n), (perm, np.arange(n))), shape=(n, n))


def parity_basis(basis: Basis, parity: int = 1) -> sps.csr_matrix:
    """Isometry U (dim x dim_p) onto the states with reflection eigenvalue ``parity`` (+1 or -1).

    ``U.T @ H @ U`` is H restricted to that subspace. The columns are (|k> + parity |P k>)/sqrt 2
    for every mirror pair and |k> for every mirror-symmetric state (those only for parity +1).
    """
    if parity not in (1, -1):
        raise ValueError("parity must be +1 or -1")
    perm = reflection_permutation(basis)
    k = np.arange(basis.dim)
    fixed = k[perm == k]
    pair = k[k < perm]
    cols_f = np.arange(fixed.size) if parity == 1 else np.zeros(0, dtype=int)
    nf = cols_f.size
    cols_p = nf + np.arange(pair.size)
    r = 1 / np.sqrt(2)
    rows = np.concatenate([fixed[:nf], pair, perm[pair]])
    cols = np.concatenate([cols_f, cols_p, cols_p])
    vals = np.concatenate([np.ones(nf), np.full(pair.size, r), np.full(pair.size, parity * r)])
    return sps.csr_matrix((vals, (rows, cols)), shape=(basis.dim, nf + pair.size))

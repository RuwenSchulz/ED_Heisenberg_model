"""Spin operators on a :class:`~ed_1D_spinchain.basis.Basis`, as sparse matrices.

Every operator is built with array operations over all basis states at once; there is no
Python loop over states. Matrix elements follow ``O[row, col] = <row|O|col>``, so
``sp(basis, i)`` raises m_i by one.

Operators that change S^z_tot (S^+, S^-, S^x, S^y) need the full basis. Operators that keep it
(S^z, S^+_i S^-_j, S^2_tot) work in a sector too.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from .basis import Basis

__all__ = [
    "sz", "sp", "sm", "sx", "sy", "sz_sz", "exchange", "sz_total", "spin_squared",
    "spin_squared_total", "expectation", "correlation_zz", "correlation_pm",
]


def _ladder_amp(two_s: int, two_m: np.ndarray, up: bool) -> np.ndarray:
    """sqrt(S(S+1) - m(m±1)), from integers so that no rounding enters before the sqrt."""
    if up:
        num = two_s * (two_s + 2) - two_m * (two_m + 2)
    else:
        num = two_s * (two_s + 2) - two_m * (two_m - 2)
    return np.sqrt(num / 4.0)


def _need_full(basis: Basis, name: str) -> None:
    if not basis.is_full:
        raise ValueError(f"{name} changes S^z_tot; build it on a full basis (Basis(spins))")


def _from_moves(basis: Basis, cols, new_codes, amps) -> sps.csr_matrix:
    rows = basis.index(new_codes)
    return sps.csr_matrix((amps, (rows, cols)), shape=(basis.dim, basis.dim))


def sz(basis: Basis, i: int) -> sps.csr_matrix:
    """S^z_i (diagonal)."""
    return sps.diags(basis.two_m(i) / 2.0, format="csr")


def sp(basis: Basis, i: int) -> sps.csr_matrix:
    """S^+_i."""
    _need_full(basis, "S^+")
    lev = basis.level(i)
    ok = np.nonzero(lev < basis.two_s[i])[0]
    amp = _ladder_amp(basis.two_s[i], 2 * lev[ok] - basis.two_s[i], up=True)
    return _from_moves(basis, ok, basis.states[ok] + basis.weights[i], amp)


def sm(basis: Basis, i: int) -> sps.csr_matrix:
    """S^-_i."""
    _need_full(basis, "S^-")
    lev = basis.level(i)
    ok = np.nonzero(lev > 0)[0]
    amp = _ladder_amp(basis.two_s[i], 2 * lev[ok] - basis.two_s[i], up=False)
    return _from_moves(basis, ok, basis.states[ok] - basis.weights[i], amp)


def sx(basis: Basis, i: int) -> sps.csr_matrix:
    """S^x_i = (S^+_i + S^-_i) / 2."""
    return ((sp(basis, i) + sm(basis, i)) * 0.5).tocsr()


def sy(basis: Basis, i: int) -> sps.csr_matrix:
    """S^y_i = (S^+_i - S^-_i) / (2i), complex."""
    return ((sp(basis, i) - sm(basis, i)) * (-0.5j)).tocsr()


def exchange_moves(basis: Basis, i: int, j: int):
    """Columns, new codes and amplitudes of S^+_i S^-_j (i != j); used by the Hamiltonian too."""
    li, lj = basis.level(i), basis.level(j)
    ok = np.nonzero((li < basis.two_s[i]) & (lj > 0))[0]
    amp = (_ladder_amp(basis.two_s[j], 2 * lj[ok] - basis.two_s[j], up=False)
           * _ladder_amp(basis.two_s[i], 2 * li[ok] - basis.two_s[i], up=True))
    new = basis.states[ok] + basis.weights[i] - basis.weights[j]
    return ok, new, amp


def exchange(basis: Basis, i: int, j: int) -> sps.csr_matrix:
    """S^+_i S^-_j. Keeps S^z_tot, so it works in a sector. For i == j it is diagonal."""
    if i == j:
        tm = basis.two_m(i)
        # S^+ S^- = S(S+1) - m^2 + m
        return sps.diags(basis.two_s[i] * (basis.two_s[i] + 2) / 4.0 - tm**2 / 4.0 + tm / 2.0,
                         format="csr")
    cols, new, amp = exchange_moves(basis, i, j)
    return _from_moves(basis, cols, new, amp)


def sz_sz(basis: Basis, i: int, j: int) -> sps.csr_matrix:
    """S^z_i S^z_j (diagonal)."""
    return sps.diags(basis.two_m(i) * basis.two_m(j) / 4.0, format="csr")


def sz_total(basis: Basis) -> sps.csr_matrix:
    """S^z_tot (diagonal)."""
    return sps.diags(basis.two_sz_total() / 2.0, format="csr")


def spin_squared(basis: Basis, i: int) -> sps.csr_matrix:
    """S_i^2 = S_i(S_i+1) times the identity."""
    t = basis.two_s[i]
    return sps.identity(basis.dim, format="csr") * (t * (t + 2) / 4.0)


def spin_squared_total(basis: Basis) -> sps.csr_matrix:
    """(S_tot)^2 = (S^z_tot)^2 + sum_{i,j} (S^+_i S^-_j + S^-_i S^+_j) / 2. Works in a sector."""
    out = sps.diags((basis.two_sz_total() / 2.0) ** 2, format="csr")
    for i in range(basis.L):
        for j in range(basis.L):
            e = exchange(basis, i, j)
            out = out + 0.5 * (e + e.T)
    return out.tocsr()


def expectation(op, psi: np.ndarray):
    """<psi|op|psi> for a normalised ``psi``. Real when op is Hermitian and psi is real."""
    psi = np.asarray(psi).ravel()
    val = np.vdot(psi, op @ psi)
    return val.real if np.isrealobj(psi) and np.isrealobj(op.data if sps.issparse(op) else op) else val


def correlation_zz(basis: Basis, psi: np.ndarray) -> np.ndarray:
    """Matrix of <S^z_i S^z_j> in one pass over the state."""
    p = np.abs(np.asarray(psi).ravel()) ** 2
    M = basis.two_m_all().astype(np.float64) / 2.0
    return (M * p[:, None]).T @ M


def correlation_pm(basis: Basis, psi: np.ndarray) -> np.ndarray:
    """Matrix of <S^+_i S^-_j>.

    For i != j the two operators commute, so <S^-_i S^+_j> is entry [j, i] of this matrix.
    The diagonal holds <S^+_i S^-_i> = <S_i^2 - (S^z_i)^2 + S^z_i>.
    """
    psi = np.asarray(psi).ravel()
    out = np.empty((basis.L, basis.L), dtype=np.result_type(psi, np.float64))
    for i in range(basis.L):
        for j in range(basis.L):
            out[i, j] = np.vdot(psi, exchange(basis, i, j) @ psi)
    return out.real if np.isrealobj(psi) else out

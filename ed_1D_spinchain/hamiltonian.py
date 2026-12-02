"""The spin-S Heisenberg chain with anisotropy, fields and a tunable boundary bond.

.. math::

    H = \\sum_{i=0}^{L-2} h_{i,i+1}
        + bc \\, \\big[ J_z S^z_{L-1} S^z_0
                       + \\tfrac{J_{xy}}{2} (e^{i\\theta} S^+_{L-1} S^-_0 + \\mathrm{h.c.}) \\big]
        + \\sum_{i=0}^{L-1} \\big[ D (S^z_i)^2 - h S^z_i - g S^x_i \\big]
        - \\sum_{(i, p) \\in \\mathrm{pins}} p \\, S^z_i ,

    h_{i,j} = J_z S^z_i S^z_j + \\tfrac{J_{xy}}{2} (S^+_i S^-_j + S^-_i S^+_j)
            = J_z S^z_i S^z_j + J_{xy} (S^x_i S^x_j + S^y_i S^y_j).

``bc`` scales the whole boundary bond: 0 is an open chain, 1 periodic, and -1 a boundary bond of
opposite sign (also in S^z S^z). ``twist`` = theta puts a phase on the x-y part only;
``bc=1, twist=pi`` is the twisted (anti-periodic) chain of the thesis, Sec. 4.2.
"""
from __future__ import annotations

import contextlib

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
from scipy.sparse.linalg import eigsh

from .basis import Basis
from .operators import _ladder_amp, exchange_moves

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

__all__ = ["hamiltonian", "lowest_states"]


def _phase(twist: float):
    c, s = np.cos(twist), np.sin(twist)
    if abs(s) < 1e-14:
        return float(np.round(c))
    return complex(c, s)


def hamiltonian(basis: Basis, *, J_z: float = 1.0, J_xy: float = 1.0, D: float = 0.0,
                h: float = 0.0, g: float = 0.0, bc: float = 0.0, twist: float = 0.0,
                pins=()) -> sps.csr_matrix:
    """Sparse Hamiltonian on ``basis`` (see the module docstring for the formula).

    Parameters
    ----------
    basis : Basis
        Full basis or one S^z_tot sector. A transverse field ``g`` needs the full basis.
    J_z, J_xy : float
        Ising and exchange couplings of every bond.
    D : float
        Single-ion anisotropy, D (S^z_i)^2 on every site.
    h, g : float
        Longitudinal and transverse field, -h S^z_i - g S^x_i on every site.
    bc : float
        Strength of the bond between the last and the first site (0 open, 1 periodic).
    twist : float
        Phase theta on the x-y part of that bond, in radians.
    pins : iterable of (site, strength)
        Extra local fields, -strength * S^z_site.

    Returns
    -------
    scipy.sparse.csr_matrix, real unless the twist makes it complex.
    """
    L, n = basis.L, basis.dim
    if g != 0 and not basis.is_full:
        raise ValueError("a transverse field g breaks S^z_tot conservation; use a full basis")
    bonds = [(i, i + 1, 1.0, False) for i in range(L - 1)]
    if bc != 0 and L >= 2:
        bonds.append((L - 1, 0, bc, True))
    phase = _phase(twist)

    # Diagonal, summed in the order of the 2021 code so that the matrices agree bit for bit.
    tm = [basis.two_m(i) / 2.0 for i in range(L)]
    diag = np.zeros(n)
    for site, strength in pins:
        diag -= strength * tm[site]
    for i in range(L):
        if h != 0:
            diag -= h * tm[i]
        if D != 0:
            diag += D * (tm[i] * tm[i])
        if i < L - 1 and J_z != 0:
            diag += J_z * (tm[i] * tm[i + 1])
    if bc != 0 and J_z != 0 and L >= 2:
        diag += (J_z * bc) * (tm[L - 1] * tm[0])

    rows, cols, vals = [np.arange(n)], [np.arange(n)], [diag]
    if J_xy != 0:
        for i, j, f, boundary in bonds:
            c = 0.5 * J_xy * f
            if boundary:
                c = c * phase
            col, new, amp = exchange_moves(basis, i, j)
            row = basis.index(new)
            rows += [row, col]                      # c S^+_i S^-_j  and its conjugate
            cols += [col, row]
            vals += [c * amp, np.conj(c) * amp]
    if g != 0:
        for i in range(L):
            lev = basis.level(i)
            ok = np.nonzero(lev < basis.two_s[i])[0]
            amp = _ladder_amp(basis.two_s[i], 2 * lev[ok] - basis.two_s[i], up=True)
            row = basis.index(basis.states[ok] + basis.weights[i])
            v = -(g * (0.5 * amp))
            rows += [row, ok]                       # -g/2 (S^+_i + S^-_i)
            cols += [ok, row]
            vals += [v, v]

    dtype = np.complex128 if any(np.iscomplexobj(v) for v in vals) else np.float64
    H = sps.coo_matrix((np.concatenate(vals).astype(dtype), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n, n)).tocsr()
    H.sum_duplicates()
    return H


def lowest_states(H, k: int = 3, *, seed: int = 0, dense_below: int = 500, blas_threads=1):
    """The ``k`` lowest eigenvalues and eigenvectors of a Hermitian matrix, in ascending order.

    Small matrices (fewer than ``dense_below`` rows) go to dense ``eigh``; larger ones to
    Lanczos (``eigsh``) with a start vector drawn from ``seed``, so that a run is reproducible
    even when the lowest level is degenerate.

    Lanczos does only vector-sized BLAS work, which many BLAS threads slow down (6x for the
    spin-1 chain at L = 12 with 24 threads on a busy machine). ``blas_threads`` caps them during
    the call; ``None`` leaves the setting alone.

    Returns
    -------
    energies : ndarray, shape (k,)
    states : ndarray, shape (dim, k); column ``a`` is the eigenvector of ``energies[a]``.
    """
    n = H.shape[0]
    k = min(k, n)
    if n < dense_below or k >= n - 1:
        A = H.toarray() if sps.issparse(H) else np.asarray(H)
        return sla.eigh(A, subset_by_index=[0, k - 1])
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n)
    if np.iscomplexobj(H.data if sps.issparse(H) else H):
        v0 = v0 + 1j * rng.standard_normal(n)
    limit = (threadpool_limits(limits=blas_threads, user_api="blas")
             if blas_threads is not None and threadpool_limits is not None else contextlib.nullcontext())
    with limit:
        w, v = eigsh(H, k=k, which="SA", v0=v0)
    order = np.argsort(w)
    return w[order], v[:, order]

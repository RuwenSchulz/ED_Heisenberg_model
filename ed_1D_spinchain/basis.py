"""Product basis of a chain of spins, optionally restricted to one S^z_tot sector.

A basis state is a list of local levels n_i = S_i + m_i in 0..2S_i. It is stored as one integer,
the mixed-radix number with site 0 as the most significant digit::

    code = sum_i n_i * w_i,    w_i = prod_{j>i} (2 S_j + 1)

So the states are ordered as in the 2021 code: lexicographically in (n_0, n_1, ...), with
n = 0 meaning m = -S. A sector keeps that order and drops the states with the wrong S^z_tot.
Spins are given as numbers (1, 0.5, 1.5, ...) and kept internally as the integers 2S, so
half-integer spins carry no rounding.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Iterable, Sequence

import numpy as np

__all__ = ["Basis"]


def _twice(x, what: str) -> int:
    """Return 2*x as an int, refusing anything that is not a multiple of 1/2."""
    two = Fraction(x).limit_denominator(1000) * 2
    if two.denominator != 1 or abs(float(two) - 2 * float(x)) > 1e-12:
        raise ValueError(f"{what} must be a multiple of 1/2, got {x!r}")
    return int(two)


class Basis:
    """Product basis of ``len(spins)`` spins, optionally only the states with S^z_tot = ``sz``.

    Parameters
    ----------
    spins : sequence of numbers
        The spin of every site, e.g. ``[1] * 10`` or ``[0.5, 1, 1, 0.5]``.
    sz : number or None
        Keep only the states with this total S^z (0, 1, 0.5, ...). ``None`` keeps all.

    Attributes
    ----------
    L : int
        Number of sites.
    two_s : ndarray of int
        2 S_i per site.
    dims : ndarray of int
        Local dimension 2 S_i + 1 per site.
    weights : ndarray of int
        Place value of each site in the integer code (site 0 is the most significant).
    states : ndarray of int64
        Integer codes of the basis states, sorted ascending.
    two_sz : int or None
        2 S^z_tot of the sector, or None for the full basis.
    """

    def __init__(self, spins: Iterable, sz=None):
        spins = list(spins)
        if not spins:
            raise ValueError("a chain needs at least one site")
        self.spins = tuple(spins)
        self.two_s = np.array([_twice(s, "spin") for s in spins], dtype=np.int64)
        if np.any(self.two_s < 1):
            raise ValueError("every spin must be at least 1/2")
        self.L = len(spins)
        self.dims = self.two_s + 1
        full = int(np.prod(self.dims.astype(object)))  # exact, may exceed int64
        if full >= 2**62:
            raise ValueError(f"the full Hilbert space ({full} states) is too large to index")
        self.full_dim = full
        self.weights = np.ones(self.L, dtype=np.int64)
        for i in range(self.L - 2, -1, -1):
            self.weights[i] = self.weights[i + 1] * self.dims[i + 1]

        if sz is None:
            self.two_sz = None
            self.states = np.arange(full, dtype=np.int64)
        else:
            self.two_sz = _twice(sz, "sz")
            self.states = self._sector_states(self.two_sz)
            if self.states.size == 0:
                raise ValueError(f"no state of spins {self.spins} has S^z_tot = {sz}")

    # ------------------------------------------------------------------ construction
    def _sector_states(self, two_sz: int) -> np.ndarray:
        """All codes with sum_i 2 m_i = two_sz, built site by site.

        Prefixes that can no longer reach the target are dropped after every site, so memory
        scales with the sector, not with the full Hilbert space. Appending a digit to a sorted
        list of prefixes row by row keeps the codes sorted.
        """
        total = two_sz + int(self.two_s.sum())  # = 2 * sum_i n_i
        if total % 2 or total < 0:
            return np.zeros(0, dtype=np.int64)
        target = total // 2
        rest = np.concatenate([np.cumsum(self.two_s[::-1])[::-1][1:], [0]])  # max sum n of later sites
        codes = np.zeros(1, dtype=np.int64)
        nsum = np.zeros(1, dtype=np.int64)
        for i in range(self.L):
            levels = np.arange(self.dims[i], dtype=np.int64)
            codes = (codes[:, None] * self.dims[i] + levels[None, :]).ravel()
            nsum = (nsum[:, None] + levels[None, :]).ravel()
            keep = (nsum <= target) & (nsum + rest[i] >= target)
            codes, nsum = codes[keep], nsum[keep]
        return codes

    # ------------------------------------------------------------------ basic queries
    def __len__(self) -> int:
        return int(self.states.size)

    @property
    def dim(self) -> int:
        return int(self.states.size)

    @property
    def is_full(self) -> bool:
        return self.two_sz is None

    @property
    def sz(self):
        return None if self.two_sz is None else self.two_sz / 2

    def __repr__(self) -> str:
        sector = "full" if self.is_full else f"S^z_tot = {self.two_sz / 2:g}"
        return f"Basis(L={self.L}, spins={list(self.spins)}, {sector}, dim={self.dim})"

    def level(self, site: int, codes: np.ndarray | None = None) -> np.ndarray:
        """Local level n = S + m of ``site`` for every state (or for the given codes)."""
        c = self.states if codes is None else codes
        return (c // self.weights[site]) % self.dims[site]

    def two_m(self, site: int, codes: np.ndarray | None = None) -> np.ndarray:
        """2 m of ``site`` for every state, as integers."""
        return 2 * self.level(site, codes) - self.two_s[site]

    def m(self, site: int) -> np.ndarray:
        """m of ``site`` for every state."""
        return self.two_m(site) / 2

    def two_m_all(self) -> np.ndarray:
        """(dim, L) array of 2 m_i, as int16."""
        out = np.empty((self.dim, self.L), dtype=np.int16)
        for i in range(self.L):
            out[:, i] = self.two_m(i)
        return out

    def configurations(self) -> np.ndarray:
        """(dim, L) array of m_i, as floats."""
        return self.two_m_all() / 2

    def two_sz_total(self) -> np.ndarray:
        """2 S^z_tot of every state."""
        tot = np.zeros(self.dim, dtype=np.int64)
        for i in range(self.L):
            tot += self.two_m(i)
        return tot

    def sz_order(self) -> np.ndarray:
        """Permutation that sorts the states by S^z_tot, keeping their order inside a sector.

        ``H[p][:, p]`` with ``p = basis.sz_order()`` shows the block structure (2021:
        ``sort_basis_s_z``).
        """
        return np.argsort(self.two_sz_total(), kind="stable")

    def label(self, index: int) -> str:
        """Ket of state ``index`` as m values, e.g. ``'|1,0,-1>'``."""
        ms = [self.two_m(i, self.states[index : index + 1])[0] for i in range(self.L)]
        return "|" + ",".join(f"{t // 2}" if t % 2 == 0 else f"{t}/2" for t in ms) + ">"

    # ------------------------------------------------------------------ lookup
    def index(self, codes, check: bool = True) -> np.ndarray:
        """Position of each code in ``states``.

        With ``check=False`` codes that are not in the basis return -1 instead of raising.
        """
        codes = np.asarray(codes, dtype=np.int64)
        if self.is_full:
            idx = codes.copy()
            bad = (codes < 0) | (codes >= self.full_dim)
        else:
            idx = np.searchsorted(self.states, codes)
            idx_c = np.minimum(idx, self.dim - 1)
            bad = self.states[idx_c] != codes
            idx = idx_c
        if np.any(bad):
            if check:
                raise KeyError("some codes are not in this basis")
            idx = np.where(bad, -1, idx)
        return idx

    def code(self, levels: Sequence[int]) -> int:
        """Integer code of the state with local levels ``levels`` (n_i = S_i + m_i)."""
        levels = np.asarray(levels, dtype=np.int64)
        if levels.shape != (self.L,) or np.any(levels < 0) or np.any(levels >= self.dims):
            raise ValueError(f"levels must be {self.L} integers with 0 <= n_i <= 2 S_i")
        return int(levels @ self.weights)

    def find(self, ms: Sequence) -> int:
        """Index of the product state with magnetisations ``ms`` (e.g. ``[1, 0, -1]``)."""
        two = [(_twice(m, "m") + int(t)) for m, t in zip(ms, self.two_s)]
        if len(two) != self.L or any(x % 2 for x in two):
            raise ValueError(f"{list(ms)} is not a list of allowed m for spins {list(self.spins)}")
        return int(self.index([self.code([x // 2 for x in two])])[0])

    # ------------------------------------------------------------------ sub-chains
    def block(self, sites: slice) -> "Basis":
        """Full basis of the sub-chain ``spins[sites]``."""
        return Basis(self.spins[sites])

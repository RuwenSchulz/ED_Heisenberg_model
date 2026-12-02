"""Building and moving state vectors."""
from __future__ import annotations

import numpy as np

from .basis import Basis

__all__ = ["product_state", "random_state", "embed"]


def product_state(basis: Basis, ms) -> np.ndarray:
    """Unit vector of the product state with magnetisations ``ms``, e.g. ``[1, 0, -1]``."""
    v = np.zeros(basis.dim)
    v[basis.find(ms)] = 1.0
    return v


def random_state(basis: Basis, seed=None, kind: str = "uniform") -> np.ndarray:
    """Normalised random vector on ``basis``.

    ``kind='uniform'`` draws every amplitude from [0, 1), as the 2021 code did. That state has
    a large overlap with the equal-weight superposition of all basis states, so it is not a
    typical state. ``kind='gaussian'`` draws real normal amplitudes, which is the usual random
    state and has volume-law entanglement.
    """
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        v = rng.random(basis.dim)
    elif kind == "gaussian":
        v = rng.standard_normal(basis.dim)
    else:
        raise ValueError("kind must be 'uniform' or 'gaussian'")
    return v / np.linalg.norm(v)


def embed(psi, source: Basis, target: Basis) -> np.ndarray:
    """Write a vector on ``source`` (e.g. a sector) into ``target`` (e.g. the full basis).

    Both bases must belong to the same spins. Replaces the 2021 ``back_to_full_basis``.
    """
    if tuple(source.two_s) != tuple(target.two_s):
        raise ValueError("the two bases belong to different chains")
    psi = np.asarray(psi).ravel()
    out = np.zeros(target.dim, dtype=psi.dtype)
    out[target.index(source.states)] = psi
    return out

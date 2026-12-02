"""The Hamiltonian against answers that do not come from this code."""
import numpy as np
import pytest
from scipy.special import comb

import ed_1D_spinchain as ed


def site_ops(S):
    """S^x, S^y, S^z of one spin S, ordered m = -S..S, written out independently of the package."""
    m = np.arange(-S, S + 1)
    d = m.size
    sp = np.zeros((d, d))
    for a in range(d - 1):
        sp[a + 1, a] = np.sqrt(S * (S + 1) - m[a] * (m[a] + 1))
    return (sp + sp.T) / 2, (sp - sp.T) / 2j, np.diag(m), sp


def kron_chain(spins, ops_at):
    """Kronecker product over the chain with ops_at[i] on site i (identity elsewhere)."""
    out = np.eye(1)
    for i, S in enumerate(spins):
        out = np.kron(out, ops_at.get(i, np.eye(int(round(2 * S)) + 1)))
    return out


def brute_force_H(spins, J_z=1.0, J_xy=1.0, D=0.0, h=0.0, g=0.0, bc=0.0, twist=0.0, pins=()):
    L = len(spins)
    ops = [site_ops(S) for S in spins]
    dim = int(np.prod([round(2 * S) + 1 for S in spins]))
    H = np.zeros((dim, dim), dtype=complex)
    bonds = [(i, i + 1, 1.0, 0.0) for i in range(L - 1)]
    if bc != 0:
        bonds.append((L - 1, 0, bc, twist))
    for i, j, f, th in bonds:
        H += f * J_z * kron_chain(spins, {i: ops[i][2], j: ops[j][2]})
        hop = kron_chain(spins, {i: ops[i][3], j: ops[j][3].T})  # S^+_i S^-_j
        H += f * J_xy / 2 * (np.exp(1j * th) * hop + np.exp(-1j * th) * hop.conj().T)
    for i in range(L):
        sx, _, sz, _ = ops[i]
        H += kron_chain(spins, {i: D * sz @ sz - h * sz - g * sx})
    for site, p in pins:
        H -= p * kron_chain(spins, {site: ops[site][2]})
    return H


CASES = [
    ([1] * 4, dict()),
    ([1] * 4, dict(bc=1, D=0.6, h=0.2)),
    ([0.5] * 6, dict(bc=1, J_z=0.4, g=0.3)),
    ([0.5, 1, 1.5, 1, 0.5], dict(bc=-0.7, J_z=1.3, J_xy=0.8, D=-0.3, h=0.15, g=0.25)),
    ([1] * 4, dict(bc=1, twist=np.pi)),
    ([1, 0.5, 1], dict(bc=0.9, twist=0.37, D=0.2)),
    ([1.5, 1.5, 1.5], dict(bc=1, pins=[(0, 0.4), (2, -0.1)])),
]


@pytest.mark.parametrize("spins,kw", CASES)
def test_matches_brute_force(spins, kw):
    H = ed.hamiltonian(ed.Basis(spins), **kw).toarray()
    assert np.allclose(H, brute_force_H(spins, **kw), atol=1e-13)


def test_sectors_rebuild_full_spectrum():
    spins = [0.5, 1, 1, 0.5]
    kw = dict(bc=1, J_z=0.7, D=0.3, h=0.1)
    full = np.linalg.eigvalsh(ed.hamiltonian(ed.Basis(spins), **kw).toarray())
    parts = []
    two_s = int(sum(round(2 * s) for s in spins))
    for two_m in range(-two_s, two_s + 1, 2):
        b = ed.Basis(spins, sz=two_m / 2)
        parts.append(np.linalg.eigvalsh(ed.hamiltonian(b, **kw).toarray()))
    assert np.allclose(np.sort(np.concatenate(parts)), full, atol=1e-12)


def test_two_spin_halves():
    E = np.linalg.eigvalsh(ed.hamiltonian(ed.Basis([0.5, 0.5])).toarray())
    assert np.allclose(E, [-0.75, 0.25, 0.25, 0.25])


@pytest.mark.parametrize("L,E0", [(4, -2.0), (6, -2.8027756377319946), (8, -3.6510934089371783)])
def test_spin_half_ring(L, E0):
    """Ground-state energies of the spin-1/2 Heisenberg ring (Bethe ansatz)."""
    E, _ = ed.lowest_states(ed.hamiltonian(ed.Basis([0.5] * L, sz=0), bc=1), k=1)
    assert abs(E[0] - E0) < 1e-10


@pytest.mark.parametrize("L", [8, 12])
def test_xx_chain_is_free_fermions(L):
    """J_z = 0: H = 1/2 sum (c+_i c_i+1 + h.c.) with modes cos(pi k / (L+1))."""
    eps = np.sort(np.cos(np.pi * np.arange(1, L + 1) / (L + 1)))
    for n_up in (L // 2 - 1, L // 2):
        b = ed.Basis([0.5] * L, sz=n_up - L / 2)
        assert b.dim == comb(L, n_up, exact=True)
        E, _ = ed.lowest_states(ed.hamiltonian(b, J_z=0), k=1)
        assert abs(E[0] - eps[:n_up].sum()) < 1e-10


@pytest.mark.parametrize("g", [0.5, 1.0, 1.7])
def test_transverse_field_ising_is_free_fermions(g):
    """J_z = -1, J_xy = 0: H = -1/4 sum s^z s^z - g/2 sum s^x, open chain, via Majorana modes."""
    L = 10
    J, G = 0.25, g / 2
    A = np.zeros((2 * L, 2 * L))
    for i in range(L):
        A[2 * i, 2 * i + 1], A[2 * i + 1, 2 * i] = 2 * G, -2 * G
    for i in range(L - 1):
        A[2 * i + 1, 2 * i + 2], A[2 * i + 2, 2 * i + 1] = 2 * J, -2 * J
    eps = np.linalg.eigvalsh(1j * A)
    E0_exact = -0.5 * eps[eps > 0].sum()
    E, _ = ed.lowest_states(ed.hamiltonian(ed.Basis([0.5] * L), J_z=-1, J_xy=0, g=g), k=1)
    assert abs(E[0] - E0_exact) < 1e-10


def test_spin_one_ground_state_from_2021_tutorial():
    """E_0 of the open spin-1 chain, L = 6, printed by the 2021 tutorial for all three bases."""
    b = ed.Basis([1] * 6, sz=0)
    E, _ = ed.lowest_states(ed.hamiltonian(b), k=1)
    assert abs(E[0] - (-7.370274969424623)) < 1e-12


def test_transverse_field_needs_full_basis():
    with pytest.raises(ValueError):
        ed.hamiltonian(ed.Basis([0.5] * 4, sz=0), g=1.0)


def test_lanczos_and_dense_agree():
    b = ed.Basis([1] * 8, sz=0)
    H = ed.hamiltonian(b, bc=1, D=0.4)
    E_lanczos, v = ed.lowest_states(H, k=4, dense_below=0)
    E_dense, _ = ed.lowest_states(H, k=4, dense_below=10**9)
    assert np.allclose(E_lanczos, E_dense, atol=1e-10)
    assert np.allclose(H @ v[:, 0], E_lanczos[0] * v[:, 0], atol=1e-9)


def test_lanczos_is_reproducible():
    H = ed.hamiltonian(ed.Basis([1] * 8, sz=0))
    _, v1 = ed.lowest_states(H, k=2, dense_below=0, seed=3)
    _, v2 = ed.lowest_states(H, k=2, dense_below=0, seed=3)
    assert np.array_equal(v1, v2)

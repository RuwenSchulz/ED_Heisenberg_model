"""Basis bookkeeping, operators and symmetries."""
import numpy as np
import pytest

import ed_1D_spinchain as ed


def test_full_basis_order_is_lexicographic():
    b = ed.Basis([1, 1])
    ms = [tuple(row) for row in b.configurations()]
    assert ms == [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]


@pytest.mark.parametrize("spins", [[1] * 6, [0.5] * 7, [0.5, 1, 1.5, 1, 0.5]])
def test_sectors_partition_the_full_basis(spins):
    full = ed.Basis(spins)
    tot = full.two_sz_total()
    seen = []
    for t in np.unique(tot):
        b = ed.Basis(spins, sz=t / 2)
        assert np.array_equal(b.states, full.states[tot == t])
        assert np.all(np.diff(b.states) > 0)
        seen.append(b.states)
    assert np.array_equal(np.sort(np.concatenate(seen)), full.states)


def test_impossible_sector_is_refused():
    with pytest.raises(ValueError):
        ed.Basis([0.5] * 4, sz=0.5)
    with pytest.raises(ValueError):
        ed.Basis([1] * 3, sz=4)
    with pytest.raises(ValueError):
        ed.Basis([1, 1 / 3])


def test_find_and_label():
    b = ed.Basis([1, 0.5, 1])
    k = b.find([1, -0.5, 0])
    assert b.label(k) == "|1,-1/2,0>"
    assert ed.product_state(b, [1, -0.5, 0])[k] == 1.0
    with pytest.raises(ValueError):
        b.find([0.5, -0.5, 0])  # m = 1/2 on a spin-1 site
    with pytest.raises(KeyError):
        ed.Basis([1, 1], sz=0).find([1, 1])  # allowed m, but not in this sector


@pytest.mark.parametrize("S", [0.5, 1, 1.5, 2])
def test_spin_algebra(S):
    b = ed.Basis([S, S])
    for i in range(2):
        x, y, z = ed.sx(b, i), ed.sy(b, i), ed.sz(b, i)
        assert np.allclose((x @ y - y @ x).toarray(), 1j * z.toarray())
        cas = (x @ x + y @ y + z @ z).toarray()
        assert np.allclose(cas, S * (S + 1) * np.eye(b.dim))
        assert np.allclose((ed.sp(b, i) - ed.sm(b, i).T).toarray(), 0)
    # S^+_0 S^-_1 built directly equals the product of the single-site operators
    assert np.allclose(ed.exchange(b, 0, 1).toarray(), (ed.sp(b, 0) @ ed.sm(b, 1)).toarray())
    assert np.allclose(ed.exchange(b, 1, 1).toarray(), (ed.sp(b, 1) @ ed.sm(b, 1)).toarray())


def test_total_spin_of_heisenberg_states():
    b = ed.Basis([1] * 6, sz=0)
    H = ed.hamiltonian(b, bc=1)
    S2 = ed.spin_squared_total(b)
    assert np.allclose((H @ S2 - S2 @ H).toarray(), 0, atol=1e-12)
    E, v = ed.lowest_states(H, k=1)
    assert abs(ed.expectation(S2, v[:, 0])) < 1e-10  # the ring ground state is a singlet


def test_correlations():
    b = ed.Basis([1] * 5)
    psi = ed.random_state(b, seed=1, kind="gaussian")
    zz = ed.correlation_zz(b, psi)
    pm = ed.correlation_pm(b, psi)
    for i in range(5):
        for j in range(5):
            assert np.isclose(zz[i, j], ed.expectation(ed.sz(b, i) @ ed.sz(b, j), psi))
            assert np.isclose(pm[i, j], ed.expectation(ed.sp(b, i) @ ed.sm(b, j), psi))


def test_embed_sector_state_in_full_basis():
    spins = [1] * 5
    sec, full = ed.Basis(spins, sz=0), ed.Basis(spins)
    kw = dict(bc=1, D=0.3)
    E, v = ed.lowest_states(ed.hamiltonian(sec, **kw), k=1)
    w = ed.embed(v[:, 0], sec, full)
    Hf = ed.hamiltonian(full, **kw)
    assert np.allclose(Hf @ w, E[0] * w, atol=1e-10)


def test_rotations():
    b = ed.Basis([1, 0.5, 1])
    psi = ed.random_state(b, seed=2, kind="gaussian")
    for axis in "xyz":
        R = ed.rotation(b, axis, 0.83)
        assert np.allclose((R @ R.conj().T).toarray(), np.eye(b.dim))
        assert np.allclose(R @ psi, ed.rotate(psi, b, axis, 0.83))
        assert np.allclose(ed.rotation(b, axis, 0.4, sites=[1]) @ psi, ed.rotate(psi, b, axis, 0.4, sites=[1]))
    # generator check against the full operators
    gen = sum(ed.sx(b, i) for i in range(3)).toarray()
    t = 1e-6
    R = ed.rotation(b, "x", t).toarray()
    assert np.allclose((np.eye(b.dim) - R) / (1j * t), gen, atol=1e-5)
    # a pi rotation of integer spins squares to one
    b1 = ed.Basis([1] * 3)
    Rx = ed.rotation(b1, "x", np.pi)
    assert np.allclose((Rx @ Rx).toarray(), np.eye(b1.dim), atol=1e-12)


def test_reflection_and_parity_sector():
    b = ed.Basis([1] * 6, sz=0)
    H = ed.hamiltonian(b)
    P = ed.reflection(b)
    assert np.allclose((P @ H - H @ P).toarray(), 0)
    U = ed.parity_basis(b, +1)
    V = ed.parity_basis(b, -1)
    assert U.shape[1] == 74  # the 2021 tutorial: 729 -> 141 (S^z = 0) -> 74 (even)
    assert U.shape[1] + V.shape[1] == b.dim
    assert np.allclose((U.T @ U).toarray(), np.eye(U.shape[1]))
    E_even = np.linalg.eigvalsh((U.T @ H @ U).toarray())
    E_odd = np.linalg.eigvalsh((V.T @ H @ V).toarray())
    E_all = np.linalg.eigvalsh(H.toarray())
    assert np.allclose(np.sort(np.concatenate([E_even, E_odd])), E_all, atol=1e-12)
    assert abs(E_even[0] - (-7.370274969424623)) < 1e-12

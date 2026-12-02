"""Schmidt decomposition and entanglement measures."""
import numpy as np
import pytest

import ed_1D_spinchain as ed


def test_product_state_has_one_schmidt_value():
    b = ed.Basis([1] * 4)
    psi = ed.product_state(b, [1, 0, -1, 0])
    s = ed.schmidt_values(psi, b, 2)
    assert np.isclose(s[0], 1) and np.allclose(s[1:], 0)
    assert abs(ed.entanglement_entropy(psi, b, 2)) < 1e-14


def test_singlet_across_the_cut():
    b = ed.Basis([0.5] * 2)
    psi = np.zeros(4)
    psi[b.find([0.5, -0.5])], psi[b.find([-0.5, 0.5])] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    assert np.allclose(ed.entanglement_spectrum(psi, b, 1), [0.5, 0.5])
    assert np.isclose(ed.entanglement_entropy(psi, b, 1), np.log(2))


@pytest.mark.parametrize("spins,sz", [([1] * 6, None), ([1] * 6, 0), ([0.5, 1, 1, 1.5], 1)])
def test_density_matrices_and_spectrum_agree(spins, sz):
    b = ed.Basis(spins, sz=sz)
    psi = ed.random_state(b, seed=4, kind="gaussian")
    for n_left in range(1, b.L):
        rl = ed.reduced_density_matrix(psi, b, n_left, "left")
        rr = ed.reduced_density_matrix(psi, b, n_left, "right")
        assert np.isclose(np.trace(rl), 1) and np.isclose(np.trace(rr), 1)
        lam = ed.entanglement_spectrum(psi, b, n_left)
        r = lam.size
        assert np.allclose(np.sort(np.linalg.eigvalsh(rl))[::-1][:r], lam, atol=1e-13)
        assert np.allclose(np.sort(np.linalg.eigvalsh(rr))[::-1][:r], lam, atol=1e-13)


def test_sz_labels_of_the_schmidt_values():
    b = ed.Basis([1] * 6, sz=0)
    psi = ed.random_state(b, seed=5, kind="gaussian")
    lam, szl = ed.entanglement_spectrum(psi, b, 3, return_sz=True)
    # weight of each S^z_left block = probability of that S^z_left in psi
    two_m_left = sum(b.two_m(i) for i in range(3))
    for t in np.unique(two_m_left):
        assert np.isclose(lam[szl == t / 2].sum(), np.sum(psi[two_m_left == t] ** 2))


@pytest.mark.parametrize("kw", [dict(bc=1, twist=np.pi), dict(bc=1, twist=np.pi, D=0.5), dict(bc=-1)])
def test_haldane_ring_with_flipped_boundary_has_paired_entanglement(kw):
    """Spin-1 ring with a twisted (or sign-flipped) boundary bond: the half-chain entanglement
    spectrum comes in exact pairs at every L (thesis Sec. 8.8.1)."""
    b = ed.Basis([1] * 8, sz=0)
    E, v = ed.lowest_states(ed.hamiltonian(b, **kw), k=1)
    lam = ed.entanglement_spectrum(v[:, 0], b, 4)
    big = lam[lam > 1e-8]
    assert big.size % 2 == 0
    assert np.allclose(big[0::2], big[1::2], atol=1e-12)


def test_bad_cut_is_refused():
    b = ed.Basis([1] * 4)
    with pytest.raises(ValueError):
        ed.entanglement_spectrum(np.ones(b.dim) / 9, b, 0)
    with pytest.raises(ValueError):
        ed.entanglement_spectrum(np.ones(5), b, 2)

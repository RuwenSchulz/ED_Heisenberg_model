"""Draw the README figures into docs/.

    python docs/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ed_1D_spinchain as ed  # noqa: E402

OUT = ROOT / "docs"
BLACK, PURPLE, GOLD, BLUE = "black", "#6a3d9a", "#d4a017", "#1f4e9e"
plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def groups(values, tol):
    """Sorted values split into runs closer than tol."""
    out, start = [], 0
    for k in range(1, len(values) + 1):
        if k == len(values) or values[k] - values[k - 1] > tol:
            out.append(values[start:k])
            start = k
    return out


def entanglement_pairs():
    """Spin-1 ring with the twisted bond: entanglement spectrum against D.

    Levels that coincide are drawn side by side; pairs in blue, unpaired levels in gold.
    """
    L, n_levels = 10, 12
    b = ed.Basis([1] * L, sz=0)
    Ds = np.arange(0, 1.81, 0.1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    dx = 0.022
    for D in Ds:
        E, v = ed.lowest_states(ed.hamiltonian(b, D=D, bc=1, twist=np.pi), k=1)
        xi = np.sort(-np.log(ed.entanglement_spectrum(v[:, 0], b, L // 2)[:n_levels]))
        for g in groups(xi, 1e-6):
            offsets = (np.arange(len(g)) - (len(g) - 1) / 2) * 2 * dx
            ax.plot(D + offsets, g, "o", ms=5, color=BLUE if len(g) % 2 == 0 else GOLD, mec="none")
    ax.set_xlabel("single-ion anisotropy D")
    ax.set_ylabel(r"entanglement energy  $-\ln\lambda_\alpha$")
    ax.set_ylim(0, 8.6)
    ax.text(0.05, 3.4, "Haldane phase:\nevery level comes in pairs", color=BLUE)
    ax.text(1.12, 1.25, "large-D phase:\nunpaired levels appear", color=GOLD)
    ax.set_title("Spin-1 ring with the twisted bond, L = 10, cut in half", loc="left", fontsize=12)
    fig.savefig(OUT / "entanglement_pairs.png")
    plt.close(fig)


def hamiltonian_blocks():
    """Three spin-1 sites: H in the product basis and sorted by S^z_tot."""
    b = ed.Basis([1] * 3)
    H = ed.hamiltonian(b).toarray()
    p = b.sz_order()
    norm = TwoSlopeNorm(vcenter=0, vmin=H.min(), vmax=H.max())
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, M, title in [(axes[0], H, "product basis"), (axes[1], H[np.ix_(p, p)], r"sorted by $S^z_{tot}$")]:
        ax.matshow(M, cmap="PuOr_r", norm=norm)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
    tot = b.two_sz_total()[p]
    for k in np.nonzero(np.diff(tot))[0]:
        axes[1].axhline(k + 0.5, color="k", lw=0.8)
        axes[1].axvline(k + 0.5, color="k", lw=0.8)
    fig.savefig(OUT / "hamiltonian_blocks.png")
    plt.close(fig)


def spin_examples():
    """Left: gap of the Heisenberg ring for spin 1/2 and spin 1. Right: <S^z_i> of an open
    spin-1 chain in its lowest S^z_tot = 1 state, with and without spin-1/2 end sites."""
    def gap(spins):
        E0, _ = ed.lowest_states(ed.hamiltonian(ed.Basis(spins, sz=0), bc=1), k=1)
        E1, _ = ed.lowest_states(ed.hamiltonian(ed.Basis(spins, sz=1), bc=1), k=1)
        return E1[0] - E0[0]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.3})
    for S, Ls, col, mk, lab in [(0.5, np.arange(6, 21, 2), GOLD, "s", "spin 1/2"),
                                (1, np.arange(4, 15, 2), BLUE, "o", "spin 1")]:
        ax.plot(1 / Ls, [gap([S] * L) for L in Ls], mk + "-", color=col, ms=6, lw=1.8, label=lab)
    ax.axhline(0.4105, color=BLACK, ls=":", lw=1.2)
    ax.text(0.185, 0.44, "Haldane gap", fontsize=11)
    ax.set_xlim(0, 0.27); ax.set_ylim(0, 1.05)
    ax.set_xlabel("1 / L"); ax.set_ylabel("energy gap")
    ax.set_title("Heisenberg ring", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower right")

    for chain, col, lab in [([1] * 12, BLUE, "spin-1 chain"),
                            ([0.5] + [1] * 10 + [0.5], GOLD, "spin 1/2 at both ends")]:
        b = ed.Basis(chain, sz=1)
        E, v = ed.lowest_states(ed.hamiltonian(b), k=1)
        mz = [ed.expectation(ed.sz(b, i), v[:, 0]) for i in range(len(chain))]
        i = np.arange(len(chain))
        bx.plot(i, mz, "-", color=col, lw=1.8, label=lab)
        half = np.array(chain) == 0.5
        bx.plot(i[~half], np.array(mz)[~half], "o", color=col, ms=6)
        bx.plot(i[half], np.array(mz)[half], "D", color=col, ms=7, mfc="white", mew=1.8)
    bx.plot([], [], "D", color=GOLD, ms=7, mfc="white", mew=1.8, label="spin-1/2 site")
    bx.axhline(0, color="0.6", lw=0.8)
    bx.set_xlabel("site i"); bx.set_ylabel(r"$\langle S^z_i \rangle$")
    bx.set_title(r"Open chain, lowest state with $S^z_{tot}=1$", loc="left", fontsize=12)
    bx.legend(frameon=False, loc="upper center", ncol=1, fontsize=11)
    fig.savefig(OUT / "spin_examples.png")
    plt.close(fig)


if __name__ == "__main__":
    entanglement_pairs()
    hamiltonian_blocks()
    spin_examples()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))

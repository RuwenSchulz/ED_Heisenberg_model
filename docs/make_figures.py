"""Draw the README figures into docs/.

    python docs/make_figures.py

The speed figure reads bench/results_2026-12-02.md, the saved output of bench/bench.py.
"""
import re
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


def speed():
    """Spin-1 chain: one ground state plus entanglement spectrum, 2021 code against now."""
    rows = []
    for line in (ROOT / "bench" / "results_2026-12-02.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 10 and re.fullmatch(r"[\d.]+", cells[0]) and cells[0] == "1":
            t = [float(c.replace(" s", "")) if c != "–" else np.nan for c in cells[3:]]
            rows.append((int(cells[1]), sum(t[:4]), sum(t[4:])))
    L, new, old = map(np.array, zip(*rows))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(L, old, "s-", color=GOLD, lw=2, ms=7, label="2021 code")
    ax.plot(L, new, "o-", color=BLUE, lw=2, ms=7, label="now")
    ax.set_yscale("log")
    ax.set_xlabel("chain length L")
    ax.set_ylabel("seconds")
    ax.set_xticks(L)
    ax.set_title("Spin-1 chain: ground state and entanglement spectrum", loc="left", fontsize=12)
    ax.annotate(f"{old[-1]:.0f} s", (L[-1], old[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=GOLD)
    ax.annotate(f"{new[-1]:.0f} s", (L[-1], new[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=BLUE)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="0.85", lw=0.8)
    fig.savefig(OUT / "speed.png")
    plt.close(fig)


if __name__ == "__main__":
    entanglement_pairs()
    hamiltonian_blocks()
    speed()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))

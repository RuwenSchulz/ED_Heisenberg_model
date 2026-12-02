"""Time basis, Hamiltonian, the 3 lowest states and the half-chain entanglement spectrum.

    python bench/bench.py                       # this code
    python bench/bench.py --old /path/to/old    # also the 2021 code (a checkout of d45a5ed)

Every case is the open Heisenberg chain (J_z = J_xy = 1) in the sector S^z_tot = 0. The 2021
code always enumerated the full basis first, so its "basis" column is that enumeration, and its
"H + eig" column includes the filter to the sector.
"""
import argparse
import json
import resource
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ed_1D_spinchain as ed  # noqa: E402

CASES = [(1, L) for L in (6, 8, 10, 12, 14, 16)] + [(0.5, L) for L in (12, 16, 20, 24)]


def timed(f, repeat):
    best, out = np.inf, None
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


def run_new(spin, L):
    repeat = 3 if (2 * spin + 1) ** L < 2e6 else 1
    tb, b = timed(lambda: ed.Basis([spin] * L, sz=0), repeat)
    th, H = timed(lambda: ed.hamiltonian(b), repeat)
    te, (E, v) = timed(lambda: ed.lowest_states(H, k=3), 1)
    ts, lam = timed(lambda: ed.entanglement_spectrum(v[:, 0], b, L // 2), repeat)
    return dict(spin=spin, L=L, dim=b.dim, nnz=int(H.nnz), basis=tb, H=th, eig=te, ES=ts, E0=float(E[0]))


OLD = textwrap.dedent("""
    import sys, time, io, contextlib, json
    sys.path.insert(0, sys.argv[1])
    import ed_1D_spinchain.variables as variables
    variables.init()
    from ed_1D_spinchain.basis import createbasis
    from ed_1D_spinchain.hamiltonian import Hamiltonian
    from ed_1D_spinchain.entanglementspectrum import entanglement_spectrum
    spin, L = float(sys.argv[2]), int(sys.argv[3])
    spin = int(spin) if spin.is_integer() else spin
    with contextlib.redirect_stdout(io.StringIO()):
        t = time.perf_counter(); createbasis([spin] * L); tb = time.perf_counter() - t
        t = time.perf_counter(); Hamiltonian(bc=0, k=3, block=0); th = time.perf_counter() - t
        dim = variables.lenbasisstates  # entanglement_spectrum overwrites it
        t = time.perf_counter(); entanglement_spectrum(L // 2 - 1, k=10); ts = time.perf_counter() - t
    print(json.dumps(dict(basis=tb, H_eig=th, ES=ts, dim=dim, E0=float(variables.spectrum[0]))))
""")


def _cap_memory():
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))  # the 2021 basis lives in dicts


def run_old(path, spin, L, timeout):
    try:
        r = subprocess.run([sys.executable, "-c", OLD, path, str(spin), str(L)],
                           capture_output=True, text=True, timeout=timeout, preexec_fn=_cap_memory,
                           cwd=path)  # its package has no __init__.py; ours would shadow it
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", help="checkout of the 2021 code (commit d45a5ed)")
    ap.add_argument("--old-timeout", type=float, default=900)
    ap.add_argument("--max-dim", type=float, default=5e6, help="skip sectors larger than this")
    ap.add_argument("--old-max-full", type=float, default=5e6,
                    help="run the 2021 code only while the full Hilbert space is at most this")
    args = ap.parse_args()
    print("| S | L | dim | basis | H | 3 lowest | ES | 2021: basis | 2021: H + eig | 2021: ES |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    old_alive = {0.5: True, 1: True}
    for spin, L in CASES:
        if ed.Basis([spin] * L, sz=0).dim > args.max_dim:
            continue
        r = run_new(spin, L)
        try_old = args.old and old_alive[spin] and (2 * spin + 1) ** L <= args.old_max_full
        o = run_old(args.old, spin, L, args.old_timeout) if try_old else None
        if try_old and o is None:
            old_alive[spin] = False
        if o is not None:
            assert o["dim"] == r["dim"] and abs(o["E0"] - r["E0"]) < 1e-8, (o, r)
        f = lambda x: f"{x:.3g} s"
        old = (f"{f(o['basis'])} | {f(o['H_eig'])} | {f(o['ES'])}" if o else "– | – | –")
        print(f"| {spin:g} | {L} | {r['dim']} | {f(r['basis'])} | {f(r['H'])} | {f(r['eig'])} | "
              f"{f(r['ES'])} | {old} |", flush=True)


if __name__ == "__main__":
    main()

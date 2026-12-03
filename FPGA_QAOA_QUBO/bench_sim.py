"""
Timing: notebook loop simulator vs. vectorized statevector, one p=1 QAOA
energy evaluation (cost layer + mixer + expectation) per qubit count.

    python bench_sim.py              # up to 24 qubits
    python bench_sim.py --max-n 27 --complex64
"""

import argparse
import time

import numpy as np

from qaoa import statevector as sv
from tests.test_sim import random_qubo, ref_energies, ref_qaoa_state


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=24)
    ap.add_argument("--ref-max-n", type=int, default=14, help="largest n to run the slow notebook code at")
    ap.add_argument("--complex64", action="store_true")
    args = ap.parse_args()

    cdtype = np.complex64 if args.complex64 else np.complex128
    fdtype = np.float32 if args.complex64 else np.float64

    print(f"{'n':>3} {'state MB':>9} {'energies s':>11} {'eval s':>9} {'notebook eval s':>16} {'speedup':>8}")
    for n in range(8, args.max_n + 1, 2 if args.max_n > 20 else 1):
        Q = random_qubo(n, seed=n)
        t_E = timeit(lambda: sv.qubo_energy_all_bitstrings(Q, 0.0, fdtype), repeat=1)
        E = sv.qubo_energy_all_bitstrings(Q, 0.0, fdtype)

        def new():
            psi = sv.qaoa_state([0.7], [0.3], E, "x", dtype=cdtype)
            return sv.expectation(psi, E)

        t_new = timeit(new, repeat=1 if n >= 22 else 3)

        if n <= args.ref_max_n:
            E_ref = ref_energies(Q)

            def old():
                psi = ref_qaoa_state([0.7], [0.3], E_ref)
                return float(np.sum(np.abs(psi) ** 2 * E_ref))

            t_old = timeit(old, repeat=1)
            assert np.isclose(old(), new(), rtol=1e-4)
            old_s, speed = f"{t_old:16.4f}", f"{t_old / t_new:7.0f}x"
        else:
            old_s, speed = f"{'-':>16}", f"{'-':>8}"

        mb = (1 << n) * np.dtype(cdtype).itemsize / 2**20
        print(f"{n:3} {mb:9.1f} {t_E:11.4f} {t_new:9.4f} {old_s} {speed}", flush=True)


if __name__ == "__main__":
    main()

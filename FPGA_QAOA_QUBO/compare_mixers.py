"""
Penalty + X mixer (notebook formulation) vs. XY mixer on cut groups.

Three formulations of the same LUT cut-selection QUBO:
  penalty-X : all cut variables as qubits, exactly-one as a penalty, X mixer
  pruned-X  : single-cut nodes removed (fixed to 1), still penalty + X mixer
  XY        : pruned, W-product start, parity ring XY mixer per node;
              simulated on the feasible subspace (exact, see qaoa/subspace.py)

Reports, per depth p: <E>, P(feasible), P(optimal), where "optimal" means
a feasible assignment with the minimum objective.

    python compare_mixers.py                         # full adder, model C
    python compare_mixers.py --circuit rca2 --p-max 4
    python compare_mixers.py --circuit rca3 --skip-x  # 45/37 qubits: XY only
"""

import argparse
import time

import numpy as np

from qaoa import lutmap, statevector as sv, subspace as ss
from qaoa.optimize import optimize_layerwise

MAX_FULL_QUBITS = 24


def build(circuit_name):
    if circuit_name == "full_adder":
        return lutmap.make_full_adder()
    if circuit_name.startswith("rca"):
        return lutmap.make_ripple_adder(int(circuit_name[3:]))
    raise ValueError(circuit_name)


def report_row(label, p, energy, p_feas, p_opt):
    print(f"  {label:10} p={p}  <E>={energy:8.4f}  P(feasible)={p_feas:6.3f}  P(optimal)={p_opt:6.3f}", flush=True)


def run_x(label, Q, const, index_to_var, E_opt, p_max, maxiter):
    n = Q.shape[0]
    if n > MAX_FULL_QUBITS:
        print(f"  {label:10} skipped: {n} qubits > {MAX_FULL_QUBITS}")
        return
    groups = lutmap.cut_groups(index_to_var)
    E_full = sv.qubo_energy_all_bitstrings(Q, const)
    feas = ss.subspace_to_full_indices(groups)
    opt = feas[np.isclose(E_full[feas], E_opt)]

    def energy(g, b):
        return sv.expectation(sv.qaoa_state(g, b, E_full, "x"), E_full)

    t0 = time.perf_counter()
    results = optimize_layerwise(energy, p_max, maxiter)
    t_opt = time.perf_counter() - t0
    for p, res in enumerate(results, start=1):
        probs = sv.probabilities(sv.qaoa_state(res.x[:p], res.x[p:], E_full, "x"))
        report_row(label, p, res.fun, probs[feas].sum(), probs[opt].sum())
    print(f"  {label:10} optimized p=1..{p_max} in {t_opt:.1f}s")

    infeasible_min = np.delete(E_full, feas).min() if feas.size < E_full.size else np.inf
    if infeasible_min < E_opt - 1e-9:
        print(f"  {label:10} WARNING: an infeasible state has E={infeasible_min:.3f} < E_opt; penalty too weak")


def run_xy(Q, const, groups, p_max, maxiter):
    E_sub = ss.subspace_energies(Q, const, groups)
    opt = np.isclose(E_sub, E_sub.min())

    def energy(g, b):
        return ss.expectation(ss.qaoa_state(g, b, E_sub), E_sub)

    t0 = time.perf_counter()
    results = optimize_layerwise(energy, p_max, maxiter)
    t_opt = time.perf_counter() - t0
    for p, res in enumerate(results, start=1):
        probs = np.abs(ss.qaoa_state(res.x[:p], res.x[p:], E_sub)) ** 2
        report_row("XY", p, res.fun, probs.sum(), probs[opt].sum())
    print(f"  {'XY':10} optimized p=1..{p_max} in {t_opt:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", default="full_adder", help="full_adder | rca<N>")
    ap.add_argument("--model", default="C", choices=["A", "B", "C"])
    ap.add_argument("--p-max", type=int, default=3)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--skip-x", action="store_true", help="only run the XY formulation")
    args = ap.parse_args()

    c = build(args.circuit)
    Q, cuts, var_index, index_to_var, const = lutmap.build_model_qubo(c, args.model)
    Q_p, const_p, kept, _ = lutmap.prune_single_cut_nodes(Q, const, index_to_var)
    groups_p = lutmap.cut_groups(kept)

    E_sub = ss.subspace_energies(Q_p, const_p, groups_p)
    E_opt = float(E_sub.min())
    n_opt = int(np.isclose(E_sub, E_opt).sum())

    s = lutmap.problem_summary(c, args.model)
    print(f"{args.circuit}, model {args.model}: {s['qubits_penalty']} qubits (penalty), "
          f"{s['qubits_pruned']} pruned, {E_sub.size} feasible states, "
          f"{n_opt} optimal (E_opt={E_opt:.3f})")
    print(f"  random guess P(optimal): {n_opt / 2 ** s['qubits_penalty']:.2e} over all bitstrings, "
          f"{n_opt / E_sub.size:.2e} over feasible")

    if not args.skip_x:
        run_x("penalty-X", Q, const, index_to_var, E_opt, args.p_max, args.maxiter)
        run_x("pruned-X", Q_p, const_p, kept, E_opt, args.p_max, args.maxiter)
    run_xy(Q_p, const_p, groups_p, args.p_max, args.maxiter)


if __name__ == "__main__":
    main()

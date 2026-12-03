"""
LUT-mapping circuits, k-feasible cuts, and QUBO models A/B/C.

Ported from 62400_final_project.ipynb (cells 0, 1, 4, 6, 8, 10, 12, 59, 65)
with plotting stripped out, plus helpers for the XY-mixer formulation:
cut groups (one group of one-hot variables per node) and pruning of
single-cut nodes.
"""

from dataclasses import dataclass
from typing import List, Dict, Set, Tuple, FrozenSet

import numpy as np
import networkx as nx


# ---------- Core logic-level circuit data structures ----------

@dataclass
class Node:
    """
    A node in a logic circuit DAG.
    name: unique string ID
    op:   "PI", "AND", "OR", "XOR", "NOT", etc.
    fanins: list of node names driving this node
    """
    name: str
    op: str
    fanins: List[str]


class Circuit:
    def __init__(self, name: str, k: int = 4):
        self.name = name
        self.k = k                 # max LUT size we're targeting
        self.nodes: Dict[str, Node] = {}
        self.inputs: Set[str] = set()
        self.outputs: Set[str] = set()

    def add_pi(self, name: str):
        """Add a primary input."""
        self.nodes[name] = Node(name=name, op="PI", fanins=[])
        self.inputs.add(name)

    def add_gate(self, name: str, op: str, fanins: List[str]):
        """Add an internal gate node."""
        self.nodes[name] = Node(name=name, op=op, fanins=list(fanins))

    def add_output(self, name: str):
        """Mark an existing node as a primary output."""
        assert name in self.nodes, f"Output {name} must be an existing node"
        self.outputs.add(name)

    def to_nx(self) -> nx.DiGraph:
        """Convert to a NetworkX DAG for topo order, etc."""
        g = nx.DiGraph()
        for node in self.nodes.values():
            g.add_node(node.name, op=node.op)
            for fi in node.fanins:
                g.add_edge(fi, node.name)
        return g

    def topo_order(self) -> List[str]:
        """Topological order of node names."""
        return list(nx.topological_sort(self.to_nx()))

    def __repr__(self):
        return f"Circuit(name={self.name!r}, k={self.k}, nodes={len(self.nodes)})"


# ---------- Benchmark circuits ----------

def make_full_adder(k: int = 4) -> Circuit:
    """
    1-bit full adder:
        s1 = a XOR b,  sum = s1 XOR cin
        c1 = a AND b,  c2 = a AND cin,  c3 = b AND cin
        t1 = c1 OR c2, cout = t1 OR c3
    """
    c = Circuit(name="full_adder", k=k)
    c.add_pi("a")
    c.add_pi("b")
    c.add_pi("cin")

    c.add_gate("s1",  "XOR", ["a", "b"])
    c.add_gate("sum", "XOR", ["s1", "cin"])

    c.add_gate("c1", "AND", ["a",   "b"])
    c.add_gate("c2", "AND", ["a",   "cin"])
    c.add_gate("c3", "AND", ["b",   "cin"])

    c.add_gate("t1",   "OR",  ["c1", "c2"])
    c.add_gate("cout", "OR",  ["t1", "c3"])

    c.add_output("sum")
    c.add_output("cout")
    return c


def make_ripple_adder(n_bits: int, k: int = 4) -> Circuit:
    """
    n-bit ripple-carry adder built from chained full adders.

    Node names match the notebook's make_2bit_ripple_adder for n_bits=2:
    stage i has s1_i, sum{i}, c1_i, c2_i, c3_i, t1_i, and carry cout{i};
    the last stage's carry is named "cout".
    """
    assert n_bits >= 1
    c = Circuit(f"adder{n_bits}bit", k=k)

    for i in range(n_bits):
        c.add_pi(f"a{i}")
        c.add_pi(f"b{i}")
    c.add_pi("cin")

    carry = "cin"
    for i in range(n_bits):
        a, b = f"a{i}", f"b{i}"
        cout = "cout" if i == n_bits - 1 else f"cout{i}"

        c.add_gate(f"s1_{i}", "XOR", [a, b])
        c.add_gate(f"sum{i}", "XOR", [f"s1_{i}", carry])

        c.add_gate(f"c1_{i}", "AND", [a, b])
        c.add_gate(f"c2_{i}", "AND", [a, carry])
        c.add_gate(f"c3_{i}", "AND", [b, carry])

        c.add_gate(f"t1_{i}", "OR", [f"c1_{i}", f"c2_{i}"])
        c.add_gate(cout,      "OR", [f"t1_{i}", f"c3_{i}"])

        c.add_output(f"sum{i}")
        carry = cout

    c.add_output("cout")
    return c


# ---------- k-feasible cut enumeration ----------

def enumerate_k_feasible_cuts(c: Circuit, k: int = None) -> Dict[str, List[Set[str]]]:
    """
    Compute k-feasible cuts for every node (same DP as the notebook):
        - primary input pi has cuts: [{pi}]
        - internal node: merge fanin cuts, keep merges with |L| <= k,
          plus the structural cut of its direct fanins.

    Cuts are returned in a deterministic (sorted) order so variable
    indices are reproducible across runs.
    """
    if k is None:
        k = c.k

    cuts: Dict[str, List[Set[str]]] = {}

    for name in c.topo_order():
        node = c.nodes[name]

        if node.op == "PI" or not node.fanins:
            cuts[name] = [{name}]
            continue

        partials: List[Set[str]] = [set()]
        for fi in node.fanins:
            new_partials: List[Set[str]] = []
            for base in partials:
                for leaf_set in cuts[fi]:
                    merged = base.union(leaf_set)
                    if len(merged) <= k:
                        new_partials.append(merged)
            partials = new_partials

        leaf_sets: Set[FrozenSet[str]] = {frozenset(p) for p in partials}
        if len(node.fanins) <= k:
            leaf_sets.add(frozenset(node.fanins))

        cuts[name] = [set(fs) for fs in sorted(leaf_sets, key=lambda s: (len(s), sorted(s)))]

    return cuts


# ---------- QUBO: cut variables + exactly-one constraints ----------

def build_cut_variable_index(c: Circuit, k: int = None):
    """
    Assign a binary variable x_{n,c} for each non-PI node n and each of its cuts.
    """
    cuts = enumerate_k_feasible_cuts(c, k)

    var_index: Dict[Tuple[str, int], int] = {}
    index_to_var: List[Tuple[str, int]] = []

    for name in c.topo_order():
        if c.nodes[name].op == "PI":
            continue
        for ci in range(len(cuts[name])):
            var_index[(name, ci)] = len(index_to_var)
            index_to_var.append((name, ci))

    return cuts, var_index, index_to_var


def build_qubo_exact_one_only(c: Circuit, k: int = None, penalty: float = 1.0):
    """
    Q and constant offset encoding penalty * (sum_c x_{n,c} - 1)^2 for
    every non-PI node, using E(x) = x^T Q x + const with Q symmetric.
    """
    cuts, var_index, index_to_var = build_cut_variable_index(c, k)
    n_vars = len(index_to_var)
    Q = np.zeros((n_vars, n_vars), dtype=float)
    const_offset = 0.0

    for name in c.topo_order():
        if c.nodes[name].op == "PI":
            continue
        idxs = [var_index[(name, ci)] for ci in range(len(cuts[name]))]
        for i in idxs:
            Q[i, i] += -penalty
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                Q[idxs[a], idxs[b]] += penalty
                Q[idxs[b], idxs[a]] += penalty
        const_offset += penalty

    return Q, cuts, var_index, index_to_var, const_offset


def _internal_leaves(c: Circuit, leaf_set: Set[str]) -> Set[str]:
    return {leaf for leaf in leaf_set if c.nodes[leaf].op != "PI"}


def add_pi_bias_cost(Q, c, cuts, var_index, alpha_pi: float = 0.1):
    """
    E_pi = alpha_pi * sum_{n,c} (# non-PI leaves of cut (n,c)) * x_{n,c}
    (diagonal additions; prefers cuts whose leaves are primary inputs).
    """
    Q_pi = Q.copy()
    for (node_name, cut_idx), var_id in var_index.items():
        Q_pi[var_id, var_id] += alpha_pi * len(_internal_leaves(c, cuts[node_name][cut_idx]))
    return Q_pi


def add_fanout_duplication_cost(Q, c, cuts, index_to_var, lam_dup: float = 0.2):
    """
    E_dup = lam_dup * sum_{(u,c),(v,d), u!=v} |internal(u,c) & internal(v,d)| * x_{u,c} x_{v,d}
    (off-diagonal additions, split half/half across Q[i,j] and Q[j,i]).
    """
    Q_dup = Q.copy()
    internal = [_internal_leaves(c, cuts[node][ci]) for node, ci in index_to_var]

    n_vars = len(index_to_var)
    for i in range(n_vars):
        if not internal[i]:
            continue
        for j in range(i + 1, n_vars):
            if index_to_var[i][0] == index_to_var[j][0]:
                continue  # same node: handled by exact-one
            shared = internal[i] & internal[j]
            if shared:
                w_ij = lam_dup * len(shared)
                Q_dup[i, j] += 0.5 * w_ij
                Q_dup[j, i] += 0.5 * w_ij
    return Q_dup


def build_model_qubo(c: Circuit, model: str = "C", k: int = None,
                     penalty_exact: float = 1.0, alpha_pi: float = 0.1,
                     lam_dup: float = 0.2):
    """
    Model A: exactly-one constraints only.
    Model B: A + PI-bias (depth/timing proxy).
    Model C: A + fanout-duplication (area proxy).

    Returns (Q, cuts, var_index, index_to_var, const_offset).
    """
    Q, cuts, var_index, index_to_var, const = build_qubo_exact_one_only(c, k, penalty_exact)
    if model == "B":
        Q = add_pi_bias_cost(Q, c, cuts, var_index, alpha_pi)
    elif model == "C":
        Q = add_fanout_duplication_cost(Q, c, cuts, index_to_var, lam_dup)
    elif model != "A":
        raise ValueError(f"Unknown model {model!r}")
    return Q, cuts, var_index, index_to_var, const


# ---------- Cut groups (for XY mixers) and pruning ----------

def cut_groups(index_to_var: List[Tuple[str, int]]) -> List[List[int]]:
    """
    Group variable indices by node: each group is a one-hot register
    (exactly one cut chosen per node). Order follows index_to_var.
    """
    groups: Dict[str, List[int]] = {}
    for var_id, (node_name, _ci) in enumerate(index_to_var):
        groups.setdefault(node_name, []).append(var_id)
    return list(groups.values())


def reduce_qubo_around_baseline(Q, const_offset, x_fix, free_indices):
    """
    Fix every variable not in free_indices to x_fix and return the reduced
    QUBO over the free ones (notebook cell 65):
        E(y) = y^T Q_eff y + const_eff
    """
    n = Q.shape[0]
    free_indices = np.array(free_indices, dtype=int)
    m = free_indices.size

    mask = np.ones(n, dtype=bool)
    mask[free_indices] = False
    fixed_indices = np.where(mask)[0]

    Qyy = Q[np.ix_(free_indices, free_indices)]
    Qyf = Q[np.ix_(free_indices, fixed_indices)]
    Qff = Q[np.ix_(fixed_indices, fixed_indices)]
    f = np.asarray(x_fix, dtype=float)[fixed_indices]

    const_eff = const_offset + float(f @ Qff @ f)
    Q_eff = Qyy.copy()
    Q_eff[np.arange(m), np.arange(m)] += 2.0 * (Qyf @ f)

    return Q_eff, const_eff, free_indices, fixed_indices


def prune_single_cut_nodes(Q, const_offset, index_to_var):
    """
    Nodes with only one cut have their variable forced to 1 by the
    exactly-one constraint, so they need no qubit. Fix them to 1 and
    return the reduced problem.

    Returns (Q_red, const_red, kept_index_to_var, kept_indices).
    """
    groups = cut_groups(index_to_var)
    n = Q.shape[0]
    x_fix = np.zeros(n)
    free = []
    for g in groups:
        if len(g) == 1:
            x_fix[g[0]] = 1.0
        else:
            free.extend(g)

    Q_red, const_red, free_arr, _ = reduce_qubo_around_baseline(Q, const_offset, x_fix, free)
    kept = [index_to_var[i] for i in free_arr]
    return Q_red, const_red, kept, free_arr


def problem_summary(c: Circuit, model: str = "C", **kw) -> Dict[str, int]:
    """Qubit counts for the penalty, pruned, and feasible-subspace formulations."""
    Q, cuts, var_index, index_to_var, const = build_model_qubo(c, model, **kw)
    sizes = [len(g) for g in cut_groups(index_to_var)]
    multi = [s for s in sizes if s > 1]
    return {
        "nodes": len(sizes),
        "qubits_penalty": len(index_to_var),
        "qubits_pruned": sum(multi),
        "qubits_domain_wall": sum(s - 1 for s in multi),
        "feasible_states": int(np.prod(multi, dtype=object)) if multi else 1,
    }

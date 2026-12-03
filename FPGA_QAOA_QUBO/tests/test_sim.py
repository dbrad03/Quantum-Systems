import numpy as np
import pytest

from qaoa import lutmap, statevector as sv, subspace as ss


# ---------- Reference implementations copied from the notebook (cells 29-31) ----------

def ref_energies(Q, const_offset=0.0):
    n = Q.shape[0]
    Qs = 0.5 * (Q + Q.T)
    out = np.zeros(1 << n)
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=float)
        out[k] = x @ Qs @ x + const_offset
    return out


def ref_mixer(psi, beta, n_qubits):
    cosb, sinb = np.cos(beta), np.sin(beta)
    state = psi.copy()
    for q in range(n_qubits):
        step = 1 << q
        new_state = state.copy()
        for base in range(0, len(state), 2 * step):
            for off in range(step):
                i0, i1 = base + off, base + off + step
                a0, a1 = state[i0], state[i1]
                new_state[i0] = cosb * a0 - 1j * sinb * a1
                new_state[i1] = -1j * sinb * a0 + cosb * a1
        state = new_state
    return state


def ref_qaoa_state(gammas, betas, E_all):
    n = int(np.log2(len(E_all)))
    psi = np.ones(1 << n, dtype=complex) / np.sqrt(1 << n)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * E_all)
        psi = ref_mixer(psi, b, n)
    return psi


def random_qubo(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return A + A.T


# ---------- Vectorized statevector vs. notebook ----------

@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_energies_match_reference(n):
    Q = random_qubo(n, seed=n)
    np.testing.assert_allclose(sv.qubo_energy_all_bitstrings(Q, 1.5), ref_energies(Q, 1.5), atol=1e-10)


def test_x_qaoa_matches_reference():
    Q = random_qubo(7, seed=3)
    E = sv.qubo_energy_all_bitstrings(Q)
    gammas, betas = [0.3, 0.7, 1.1], [0.9, 0.4, 0.2]
    np.testing.assert_allclose(sv.qaoa_state(gammas, betas, E, "x"),
                               ref_qaoa_state(gammas, betas, E), atol=1e-12)


def test_xy_gate_matches_dense():
    n, i, j, beta = 4, 1, 3, 0.37
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]])
    I = np.eye(2)

    def op(single, q):
        # qubit q is bit q (LSB = qubit 0), so it is the rightmost kron factor
        m = np.array([[1.0]])
        for k in reversed(range(n)):
            m = np.kron(m, single if k == q else I)
        return m

    H = 0.5 * (op(X, i) @ op(X, j) + op(Y, i) @ op(Y, j))
    w, V = np.linalg.eigh(H)
    U = V @ np.diag(np.exp(-1j * beta * w)) @ V.conj().T

    rng = np.random.default_rng(1)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    expected = U @ psi
    sv.apply_xy(psi, beta, i, j)
    np.testing.assert_allclose(psi, expected, atol=1e-12)


# ---------- XY mixer: feasibility and subspace equivalence ----------

def pruned_problem(circuit, model="C"):
    Q, cuts, var_index, index_to_var, const = lutmap.build_model_qubo(circuit, model)
    Q_r, const_r, kept, _ = lutmap.prune_single_cut_nodes(Q, const, index_to_var)
    return Q_r, const_r, lutmap.cut_groups(kept)


def test_full_adder_counts():
    s = lutmap.problem_summary(lutmap.make_full_adder(), "A")
    assert s["qubits_penalty"] == 11
    assert s["qubits_pruned"] == 7
    assert s["feasible_states"] == 12


@pytest.mark.parametrize("ring_size", [2, 3, 4, 5])
def test_ring_layers_cover_ring_disjointly(ring_size):
    layers = sv.ring_parity_edges(ring_size)
    edges = [e for layer in layers for e in layer]
    expected = 1 if ring_size == 2 else ring_size
    assert len(edges) == expected
    for layer in layers:
        sites = [s for e in layer for s in e]
        assert len(sites) == len(set(sites))


def test_xy_stays_feasible_and_matches_subspace():
    Q, const, groups = pruned_problem(lutmap.make_full_adder(), "C")
    n = Q.shape[0]
    E_full = sv.qubo_energy_all_bitstrings(Q, const)
    E_sub = ss.subspace_energies(Q, const, groups)
    idx = ss.subspace_to_full_indices(groups)

    np.testing.assert_allclose(E_sub.ravel(), E_full[idx], atol=1e-12)

    gammas, betas = [0.4, 1.3], [0.8, 0.25]
    psi_full = sv.qaoa_state(gammas, betas, E_full, "xy", groups)
    psi_sub = ss.qaoa_state(gammas, betas, E_sub)

    assert np.isclose(np.linalg.norm(psi_full), 1.0)
    feasible_mass = np.sum(np.abs(psi_full[idx]) ** 2)
    assert np.isclose(feasible_mass, 1.0, atol=1e-12)
    np.testing.assert_allclose(psi_sub.ravel(), psi_full[idx], atol=1e-12)
    assert np.isclose(ss.expectation(psi_sub, E_sub), sv.expectation(psi_full, E_full))
    assert n == 7


def test_subspace_energies_on_2bit_adder():
    Q, const, groups = pruned_problem(lutmap.make_ripple_adder(2), "C")
    E_sub = ss.subspace_energies(Q, const, groups).ravel()
    rng = np.random.default_rng(0)
    for flat in rng.integers(0, E_sub.size, size=50):
        x = ss.subspace_to_bits(flat, groups, Q.shape[0])
        assert np.isclose(E_sub[flat], x @ Q @ x + const)


def test_pruning_preserves_energy():
    c = lutmap.make_ripple_adder(2)
    Q, cuts, var_index, index_to_var, const = lutmap.build_model_qubo(c, "C")
    Q_r, const_r, kept, kept_idx = lutmap.prune_single_cut_nodes(Q, const, index_to_var)
    groups_full = lutmap.cut_groups(index_to_var)
    rng = np.random.default_rng(2)
    for _ in range(20):
        x = np.zeros(Q.shape[0])
        for g in groups_full:
            x[rng.choice(g)] = 1
        y = x[kept_idx]
        assert np.isclose(x @ Q @ x + const, y @ Q_r @ y + const_r)

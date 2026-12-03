"""
Vectorized full-statevector QAOA simulator (2^n amplitudes).

Replaces the notebook's per-amplitude Python loops with strided NumPy
views. Bit convention matches the notebook: qubit q is bit q (LSB = qubit 0)
of the basis index, and bit value 1 means x_q = 1 (cut selected).

Two mixers:
  - "x":  exp(-i beta sum_q X_q)          (standard QAOA, penalty formulation)
  - "xy": parity-partitioned ring XY mixer within each cut group
          (Hadfield et al., quantum alternating operator ansatz), which
          preserves the Hamming weight of every group, so a one-hot
          start state never leaves the feasible subspace.

Memory: the state is `dtype` (complex128 by default; complex64 halves it)
and energies are one float array of 2^n. All elementwise passes run in
chunks so peak overhead stays small at 25+ qubits.
"""

from typing import List, Sequence, Tuple

import numpy as np

CHUNK = 1 << 20


# ---------- Diagonal cost: energies for all bitstrings ----------

def qubo_energy_all_bitstrings(Q: np.ndarray, const_offset: float = 0.0,
                               dtype=np.float64) -> np.ndarray:
    """
    E[k] = x_k^T Q x_k + const_offset for every k in [0, 2^n).

    Built by doubling: going from q to q+1 qubits, the new upper half is
    E_low + Q_qq + 2 * sum_{i<q} Q_iq x_i, and that last sum is itself
    built by doubling. O(2^n) work total, no 2^n x n bit matrix.
    """
    n = Q.shape[0]
    Qs = 0.5 * (Q + Q.T)
    E = np.empty(1 << n, dtype=dtype)
    E[0] = const_offset
    w = np.empty(1 << max(n - 1, 0), dtype=dtype)   # scratch for coupling sums

    for q in range(n):
        size = 1 << q
        # w[k] = 2 * sum_{i<q} Qs[i,q] * bit_i(k), for k < 2^q
        w[0] = 0.0
        for i in range(q):
            s = 1 << i
            np.add(w[:s], 2.0 * Qs[i, q], out=w[s:2 * s])
        np.add(E[:size], w[:size], out=E[size:2 * size])
        E[size:2 * size] += Qs[q, q]

    return E


# ---------- State preparation ----------

def uniform_state(n_qubits: int, dtype=np.complex128) -> np.ndarray:
    """|+>^n = (1/sqrt(2^n)) sum_x |x>"""
    N = 1 << n_qubits
    return np.full(N, 1.0 / np.sqrt(N), dtype=dtype)


def w_product_state(n_qubits: int, groups: Sequence[Sequence[int]],
                    dtype=np.complex128) -> np.ndarray:
    """
    Tensor product of W states, one per group:
        |W_g> = (1/sqrt(|g|)) sum_{c in g} |one-hot c>
    i.e. the uniform superposition over all feasible cut assignments.
    Qubits not in any group stay |0>.
    """
    idx = np.zeros(1, dtype=np.int64)
    for g in groups:
        bits = np.array([1 << q for q in g], dtype=np.int64)
        idx = (idx[:, None] + bits[None, :]).ravel()
    psi = np.zeros(1 << n_qubits, dtype=dtype)
    psi[idx] = 1.0 / np.sqrt(len(idx))
    return psi


# ---------- Layers ----------

def apply_cost_layer(psi: np.ndarray, E_all: np.ndarray, gamma: float):
    """U_C(gamma): |x> -> exp(-i gamma E(x)) |x>, in place."""
    for s in range(0, psi.size, CHUNK):
        psi[s:s + CHUNK] *= np.exp(-1j * gamma * E_all[s:s + CHUNK]).astype(psi.dtype, copy=False)


def _apply_block_unitary(psi: np.ndarray, U: np.ndarray, q0: int, k: int):
    """
    Apply a 2^k x 2^k unitary to qubits q0..q0+k-1, in place.

    View psi as (H, 2^k, L) with L = 2^q0, so axis 1 indexes the block's
    bits, and process slabs of H (or of L, when L is large) so temporaries
    stay around CHUNK amplitudes.
    """
    D, L = 1 << k, 1 << q0
    v = psi.reshape(-1, D, L)
    H = v.shape[0]
    if L >= CHUNK:
        for s in range(0, L, CHUNK):
            v[:, :, s:s + CHUNK] = U @ v[:, :, s:s + CHUNK]
    else:
        step = max(1, CHUNK // (D * L))
        for s in range(0, H, step):
            v[s:s + step] = U @ v[s:s + step]


def apply_rx_all(psi: np.ndarray, beta: float, n_qubits: int, block: int = 4):
    """
    U_B(beta) = prod_q exp(-i beta X_q), in place.

    RX on different qubits commute, so qubits are handled `block` at a time
    as one dense RX^{(x)block} matmul: one memory pass per block instead of
    one per qubit. The simulator is memory-bound, so this is the win.
    """
    c, s = np.cos(beta), -1j * np.sin(beta)
    rx = np.array([[c, s], [s, c]], dtype=psi.dtype)
    for q0 in range(0, n_qubits, block):
        k = min(block, n_qubits - q0)
        U = rx
        for _ in range(k - 1):
            U = np.kron(U, rx)
        _apply_block_unitary(psi, U, q0, k)


def apply_xy(psi: np.ndarray, beta: float, i: int, j: int):
    """
    exp(-i beta (X_i X_j + Y_i Y_j) / 2), in place.

    Acts only on the |01>,|10> subspace of qubits (i, j):
        [a01', a10'] = [[cos b, -i sin b], [-i sin b, cos b]] [a01, a10]
    so it hops a 1 between the two qubits and conserves Hamming weight.
    """
    if i > j:
        i, j = j, i
    c, s = np.cos(beta), -1j * np.sin(beta)
    # axes: (high, bit j, mid, bit i, low); chunk over `high` to bound temporaries
    v = psi.reshape(-1, 2, 1 << (j - i - 1), 2, 1 << i)
    step = max(1, CHUNK // (v[0].size // 2))
    for h in range(0, v.shape[0], step):
        w = v[h:h + step]
        a01 = w[:, 0, :, 1, :].copy()   # bit j = 0, bit i = 1
        a10 = w[:, 1, :, 0, :]          # bit j = 1, bit i = 0
        w[:, 0, :, 1, :] = c * a01 + s * a10
        w[:, 1, :, 0, :] = s * a01 + c * a10


def ring_parity_edges(size: int) -> List[List[Tuple[int, int]]]:
    """
    Edges of the ring on `size` sites, split into commuting layers
    (odd edges, even edges, and the closing edge when size is odd).
    This is the "parity ring mixer": each layer is a set of disjoint
    XY gates, so it maps directly onto hardware.

    size 2 -> one edge; size 3 -> three single-edge layers.
    """
    if size < 2:
        return []
    if size == 2:
        return [[(0, 1)]]
    edges = [(a, (a + 1) % size) for a in range(size)]
    odd = [e for e in edges if e[0] % 2 == 0 and e[0] != size - 1]
    even = [e for e in edges if e[0] % 2 == 1 and e[0] != size - 1]
    closing = [edges[-1]]
    if size % 2 == 0:
        even.append(edges[-1])
        closing = []
    return [layer for layer in (odd, even, closing) if layer]


def apply_xy_ring_mixer(psi: np.ndarray, beta: float, groups: Sequence[Sequence[int]]):
    """Parity ring XY mixer applied independently inside each cut group."""
    for g in groups:
        for layer in ring_parity_edges(len(g)):
            for a, b in layer:
                apply_xy(psi, beta, g[a], g[b])


# ---------- QAOA driver ----------

def qaoa_state(gammas, betas, E_all: np.ndarray, mixer: str = "x",
               groups: Sequence[Sequence[int]] = None, dtype=np.complex128) -> np.ndarray:
    """
    |psi> = U_B(beta_p) U_C(gamma_p) ... U_B(beta_1) U_C(gamma_1) |psi_0>

    mixer="x":  |psi_0> = |+>^n,       U_B = exp(-i beta sum X)
    mixer="xy": |psi_0> = prod_g |W_g>, U_B = parity ring XY per group
    """
    n = int(np.log2(E_all.size))
    if mixer == "x":
        psi = uniform_state(n, dtype)
    elif mixer == "xy":
        psi = w_product_state(n, groups, dtype)
    else:
        raise ValueError(f"Unknown mixer {mixer!r}")

    for gamma, beta in zip(gammas, betas):
        apply_cost_layer(psi, E_all, gamma)
        if mixer == "x":
            apply_rx_all(psi, beta, n)
        else:
            apply_xy_ring_mixer(psi, beta, groups)
    return psi


def expectation(psi: np.ndarray, E_all: np.ndarray) -> float:
    """<psi| H_C |psi> for diagonal H_C, chunked."""
    total = 0.0
    for s in range(0, psi.size, CHUNK):
        p = psi[s:s + CHUNK]
        total += float(np.dot(p.real * p.real + p.imag * p.imag, E_all[s:s + CHUNK]))
    return total


def probabilities(psi: np.ndarray) -> np.ndarray:
    return psi.real ** 2 + psi.imag ** 2

"""
Feasible-subspace simulator for XY-mixer QAOA.

The XY mixer conserves Hamming weight inside every cut group, and the
W-product start state has exactly one 1 per group, so the state never
leaves the span of one-hot assignments. That span has dimension
prod_g |g| instead of 2^n, and is naturally a tensor with one axis per
group (axis g indexes which cut node g picked).

This is an exact simulation of the same circuit the full statevector
simulator runs; it just skips amplitudes that are provably zero. The
hardware would still need n qubits. tests/test_sim.py checks the two
agree amplitude-for-amplitude.
"""

from typing import List, Sequence

import numpy as np

from .statevector import ring_parity_edges


# ---------- Indexing ----------

def subspace_to_full_indices(groups: Sequence[Sequence[int]]) -> np.ndarray:
    """
    Full-statevector basis index for every subspace basis state, in the
    C order of the subspace tensor (axis 0 = group 0).
    """
    idx = np.zeros(1, dtype=np.int64)
    for g in groups:
        bits = np.array([1 << q for q in g], dtype=np.int64)
        idx = (idx[:, None] + bits[None, :]).ravel()
    return idx


def subspace_to_bits(flat_index: int, groups: Sequence[Sequence[int]], n_vars: int) -> np.ndarray:
    """Decode a flat subspace index into the 0/1 variable vector."""
    shape = [len(g) for g in groups]
    choice = np.unravel_index(flat_index, shape)
    x = np.zeros(n_vars, dtype=int)
    for g, c in zip(groups, choice):
        x[g[c]] = 1
    return x


# ---------- Energies on the feasible subspace ----------

def subspace_energies(Q: np.ndarray, const_offset: float,
                      groups: Sequence[Sequence[int]]) -> np.ndarray:
    """
    E for every feasible assignment, as a tensor of shape (|g_0|, |g_1|, ...).

    Built group by group: appending group t with choice c adds
        Qs[v_c, v_c] + 2 * sum_{h<t} Qs[v_{c_h}, v_c]
    and the coupling sum is accumulated alongside, so the total cost is
    about O(prod |g| * max |g|) rather than O(G^2 prod |g|).
    """
    Qs = 0.5 * (Q + Q.T)
    E = np.array([const_offset], dtype=float)

    for t, gt in enumerate(groups):
        gt = list(gt)
        # W[s, c] = 2 * sum_{h<t} Qs[chosen var of h in state s, gt[c]]
        W = np.zeros((1, len(gt)))
        for gh in groups[:t]:
            W = (W[:, None, :] + 2.0 * Qs[np.ix_(list(gh), gt)][None, :, :]).reshape(-1, len(gt))
        E = (E[:, None] + W + np.diag(Qs)[gt][None, :]).ravel()

    return E.reshape([len(g) for g in groups])


# ---------- Mixer ----------

def group_mixer_unitary(size: int, beta: float) -> np.ndarray:
    """
    The parity ring XY mixer restricted to one-hot states of one group.
    In that basis each XY gate on edge (a, b) is a 2x2 rotation between
    one-hot states a and b, so the whole mixer is a size x size matrix.
    Layer order matches statevector.apply_xy_ring_mixer.
    """
    c, s = np.cos(beta), -1j * np.sin(beta)
    U = np.eye(size, dtype=complex)
    for layer in ring_parity_edges(size):
        L = np.eye(size, dtype=complex)
        for a, b in layer:
            L[a, a] = L[b, b] = c
            L[a, b] = L[b, a] = s
        U = L @ U
    return U


def apply_mixer(psi: np.ndarray, beta: float) -> np.ndarray:
    """Apply each group's mixer unitary along its tensor axis."""
    for axis, size in enumerate(psi.shape):
        if size < 2:
            continue
        U = group_mixer_unitary(size, beta)
        psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [axis])), 0, axis)
    return psi


# ---------- QAOA driver ----------

def qaoa_state(gammas, betas, E_sub: np.ndarray) -> np.ndarray:
    """
    XY-mixer QAOA on the feasible subspace. E_sub is the tensor from
    subspace_energies; the start state is the W product (uniform over
    all feasible assignments).
    """
    psi = np.full(E_sub.shape, 1.0 / np.sqrt(E_sub.size), dtype=complex)
    for gamma, beta in zip(gammas, betas):
        psi = psi * np.exp(-1j * gamma * E_sub)
        psi = apply_mixer(psi, beta)
    return psi


def expectation(psi: np.ndarray, E_sub: np.ndarray) -> float:
    return float(np.sum(np.abs(psi) ** 2 * E_sub))

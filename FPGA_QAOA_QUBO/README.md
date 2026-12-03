# QAOA simulator: vectorized statevector + XY-mixer formulation

Python package alongside `62400_final_project.ipynb` (the notebook is unchanged).

| File | What it is |
|---|---|
| `qaoa/lutmap.py` | Circuits, k-feasible cuts, Models A/B/C (ported from the notebook), n-bit ripple adder, cut groups, single-cut pruning |
| `qaoa/statevector.py` | Full 2^n simulator, vectorized and chunked. X mixer (blocked 4 qubits per pass) and parity ring XY mixer |
| `qaoa/subspace.py` | Exact XY-mixer QAOA on the one-hot feasible subspace (prod of cut-group sizes instead of 2^n) |
| `qaoa/optimize.py` | Nelder-Mead, layer-by-layer warm start |
| `compare_mixers.py` | penalty-X vs pruned-X vs XY on the same problem |
| `bench_sim.py` | notebook loop simulator vs vectorized |
| `tests/` | checks against the notebook's reference code, dense-matrix XY gate, full-space vs subspace agreement |

```sh
python -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
../.venv/bin/python -m pytest -q tests
../.venv/bin/python compare_mixers.py --model B
../.venv/bin/python compare_mixers.py --circuit rca3 --skip-x
```

## Formulation sizes (model C, k=4)

| circuit | penalty qubits | pruned | domain-wall | feasible states |
|---|---|---|---|---|
| full adder | 11 | 7 | 4 | 12 |
| 2-bit RCA | 28 | 22 | 14 | 2,592 |
| 3-bit RCA | 45 | 37 | 24 | 559,872 |
| 4-bit RCA | 62 | 52 | 34 | 1.2e8 |

The XY mixer conserves Hamming weight inside each node's cut group, so
starting from a product of W states the circuit never leaves the feasible
subspace. The subspace simulator exploits that; real hardware would still
need the pruned qubit count.

Note: cut order is now sorted, so variable indices differ from the
notebook (which iterated a `set` of `frozenset`s, whose order depends on
string hash randomization).

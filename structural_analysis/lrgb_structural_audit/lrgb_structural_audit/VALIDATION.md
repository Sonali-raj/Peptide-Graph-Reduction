# Validation scope

The metric invariants and miniature saved-experiment pipeline were tested on CPU in the delivery environment:

- Python 3.12.14
- Torch 2.14.1+cpu
- NetworkX 3.6.1
- NumPy 2.3.5
- SciPy 1.17.0

The source-format adapter was inspected against the earlier delivered `lrgb_coarse_best.zip`, specifically `coarse_data.py`, `run_coarse_best.py`, `tuned_core.py` and `rwse_helpers.py`. The workstation's supplied README and grep output confirm the project/run paths and separate UGC run. Actual saved graph contents and measurements remain workstation-side.

Seven tests cover:

1. Identity coarsening gives zero paired degree, spectral, Dirichlet, RWSE, PageRank and hop-distance errors.
2. A four-node path reduced into adjacent pairs gives the expected counts, degree TVD, bond-internal fraction and pair alignment.
3. Noncontiguous path clusters are flagged as disconnected.
4. Triangle contraction and explicit saved loops produce the expected cycle loss and random-walk diagnostics; K4 has four triangles, three 4-cycles and maximum truss order four.
5. Disconnected graphs preserve isolates, efficiency and undefined assortativity; the spectral cap produces missing values.
6. Invalid memberships/masses are rejected.
7. The miniature original + five-method experiment tests the separate UGC 50% manifest override, original and coarse digest checks, full/subset completion flags, report/figure output, zero-coverage missing values, multiprocessing, resume and changed-source rejection.

All tests passed. These tests do not constitute full-LRGB validation, do not measure workstation runtime, and do not establish any structural ranking among the five coarsening methods. The preflight command should be run in `prott5-gine` before the full audit.

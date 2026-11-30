# Validation performed here

Six numerical tests passed: identity invariants; selection-lift RE/HE/epsilon
against explicit dense formulas; disconnected/edgeless selections with lost
reachability and undefined HE/correlation; exact retained atom validation;
all six graph views with actual two-worker multiprocessing; a 513-node path
with full normalized spectrum, exact RWSE and analytic top-100 eigenvalues.

File/CLI integration passed using a MOCK Torch loader (pickle), with 1600
synthetic input identities and five saved selection caches. Checks exercised:
20-row score matching, original input digest, discovery, full-cache induced
subgraph validation, a two-ID audit, the 14-row summary, resume, and rejection
of modified selected atom features. These synthetic scores are test fixtures,
not research findings. Test data remain temporary and are not delivered.

Torch is not installed in the development environment. Actual workstation
.pt loading, CAMP-scale runtime and the real dataset's numerical results have
not been measured here. Run --preflight-only and the two-graph smoke command
before the full audit. Existing source runner schemas were inspected from the
user's earlier camp_node_selection.zip package; they are not guessed.

GPU spectra/RWSE support reuses the LRGB engine. CUDA is not installed here;
its mandatory workstation preflight compares GPU/CPU results on a tiny path.
The numeric 14-row report and matched-top-100 row were checked in CLI tests.

# Validation

Six numerical tests passed:

- Actual CAMP cache schema without node_feats; correct membership extraction;
  wrong identity and unsupported coarse edges rejected.
- Identity coarse graph: REE/HE/RE/epsilon/RWSE errors zero, mapped-distance
  Spearman one, all unordered pairs included.
- Unequal cluster masses: sparse lifted reconstruction and HE agree with dense
  P.T Lc P formulas.
- Configured GB-CGNN REE exclusion: included methods keep the correct common
  count despite the excluded graph being smaller. Actual two-worker spawn
  multiprocessing returns the same all-view results as serial computation.
- Exact top-100: shared eligibility and agreement with common-count REE when
  common m=100; an explicitly excluded GB-CGNN is still handled correctly.
- 513-node path: no spectral/RWSE skip; top-100 agrees with analytic eigenvalues.

Separate file/CLI integration passed using a MOCK Torch/pickle loader, 1600
synthetic graph identities, all four coarse cache families, the combined-cache
fallback, 16 prediction-row fingerprints (including separate GINE folders),
cache discovery, two-ID metrics, the 14-property combined report, resume and
rejection of modified cache identity. Synthetic test values are not research
results and are not delivered as measured outputs.

Torch and the actual workstation CAMP .pt files are unavailable here. Real
Torch deserialization and CAMP-scale runtime/results must be checked through
the provided preflight and two-ID smoke commands. Source cache/featurizer
schemas were read from the earlier training code, not guessed.

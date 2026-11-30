# Method selection and reproducibility notes

| Method | Venue | Graph classification? | Molecular evidence in official code | Official code | Selection decision |
|---|---:|---:|---:|---|---|
| DosCond | KDD 2022 | Yes | `ogbg-molhiv` through GC-Bench | https://github.com/amazon-science/doscond | Included |
| KiDD | KDD 2023 | Yes | General graph classification | https://github.com/pricexu/KIDD | Included |
| Mirage | ICLR 2024 | Yes | `ogbg-molbace`, `ogbg-molbbbp`, `ogbg-molhiv` | https://github.com/idea-iitd/Mirage | Included |
| SGDC | KDD 2024 | Yes | `ogbg-molhiv` | https://github.com/wyx11112/SGDC | Included |
| ST-GCond | ICLR 2025 | Yes | Not verifiable from released files | https://github.com/RingBDStack/ST-GCond | Excluded: repository contained only README when checked |
| BiMSGC | AAAI 2025 | No (node classification) | None | https://github.com/RingBDStack/BiMSGC | Excluded: wrong task unit |

The NeurIPS 2024 GC-Bench repository was used to cross-check which algorithms
support graph classification: https://github.com/RingBDStack/GC-Bench.

## Implementation correspondence

- **DosCond:** differentiates a one-step BCE gradient-matching loss between
  real Fold1 batches and learnable synthetic graphs.
- **KiDD:** minimizes multi-output kernel-ridge prediction loss using a
  differentiable message-passing graph kernel and learnable synthetic graphs.
- **Mirage:** constructs a model-agnostic summary using rooted WL/computation-
  tree signatures, label-signature strata, and frequency-weighted medoids.
- **SGDC:** first learns GraphCL-style self-supervised graph targets, then
  optimizes synthetic graphs to match their target embedding distribution and
  covariance.

These are clean PyG adaptations for Peptides-func. They are not claimed to be
byte-identical copies of the official repositories.

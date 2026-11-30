# Verification and limitations

- Original experiment files are preserved byte-for-byte; SHA-256 hashes are recorded in `file_inventory.csv`.
- Python source files pass syntax parsing. This does not validate imports, dependencies, runtime behavior or numerical reproducibility.
- Structural summary outputs are included. Fresh experiments have not been run.
- Final predictive output files and the selected `winners.json` configuration are not included. Exact versions for some LRGB condensation and node-selection runs and the final reference configuration are still required.
- Confirm the exact sample cohorts, AP versus AUPRC definitions, actual node retention and differing CAMP condensation protocols. Some experiment configurations differ from the manuscript; resolve these against the actual run records before claiming reproducibility.
- Package-specific instructions may reference local paths and shared dependencies. A clean installation and execution have not been validated.
- Before release, confirm redistribution rights, dataset access, third-party licenses and author approval. Review machine-specific paths and sensitive information.

The repository is not yet a complete independently reproducible artifact.

# Validation performed

- All Python files compile successfully with Python 3.12 (`compileall`).
- All four shell launchers pass `bash -n` syntax validation.
- DosCond filters dormant `UninitializedParameter` objects before gradient
  matching, as required by PyTorch 2.6+.
- Atom/bond continuous fallbacks use fixed 9/3-input projections, avoiding
  uninitialized LazyLinear parameters when computing parameter counts.
- The package contains a CPU toy integration test covering four condensation
  methods and four downstream models (`tests/test_toy.py`).
- The delivery workspace did not contain PyTorch/PyG, so the toy integration
  test could not be executed here. Run it in the target `prott5-gine`
  environment with `pytest -q tests/test_toy.py` before a full experiment.
- Use `python check_environment.py` to report missing target dependencies.

The full LRGB experiment was not run in the delivery workspace because the
user's dataset, frozen ProtT5 cache, CUDA environment, and PyG installation are
on the target workstation.

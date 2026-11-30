# Validation

Five pure CPU numerical tests passed: raw LRGB graphs without sequence/bond
attributes align correctly; altered atom features rejected; identity metric
invariants; zero-padded lifted reconstruction/epsilon against dense formulas;
all five selected views with disconnection coverage; 513-node spectra and RWSE
computed with analytic path-eigenvalue check. (Some tests group related checks.)

CPU end-to-end file integration passed with a MOCK Torch loader: full 15,535-row
metadata schema, exact valid-sequence filtering/digest, noncontiguous retained
local IDs, all 20 table score/argument matches, all graph views, the combined
14-property CSV, resume and rejection of changed selection bytes.

Actual Torch/CUDA hardware and workstation .pt files were unavailable here.
The CUDA implementation is not claimed as hardware-tested. The preflight
command checks the actual chosen CUDA eigensolver and sparse RWSE products
against CPU before any full run; the two-ID smoke checks real source files.
No real LRGB structural scores or CUDA runtime measurements are included.

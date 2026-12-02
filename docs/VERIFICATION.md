# Verification record

Checks were run on Windows with Python 3.14.6, NumPy 2.4.6 and SciPy 1.18.0 (`provenance/test_environment.json`).

| Check | Result |
|---|---|
| File integrity | Every file listed in `provenance/checksums.json` matches its SHA256 hash |
| Recomputed measures | 69 comparisons between recomputed and stored measures pass: single-junction bicrystals, multigrain specimens 1–4 and tensile strips |
| Moment preservation | Largest affine-moment error 1.33 × 10⁻¹⁵ under a nullspace correction of the weights |
| Unit tests | Three tests pass |
| Kernel imports | All numerical modules import |
| Model export | The bicrystal ghost model with its stored initial stencil reproduces the stored model fields to 6.9 × 10⁻¹⁸. The energy-matched bicrystal and multigrain models agree with the stored models to 2.2 × 10⁻¹⁵ after canonical ordering of connections. A stencil applied to a different model is rejected. |
| Cohesive solver | Small ghost model with 4,800 particles and 64,580 half-bonds: tangent-action relative discrepancy 2.6 × 10⁻¹⁰ and gradient discrepancy 1.2 × 10⁻¹⁰ against central differences |
| Fe–Si native sources | Identical (SHA256) to the sources recorded with each specimen calculation |
| Fe–Si model scripts | All Python files compile; file locations are read from `FESI_WORK`, `FESI_RECORDS` and `FESI_SPECIMENS` |

## Not recomputed by these checks

Full fracture histories are not recomputed. For the cohesive runs, the measures are recomputed from the stored histories and separation events. For the Fe–Si specimens, the per-specimen loads and ratios are listed in `fe_si_specimen/results/`.

## Ordering of equidistant neighbors

Distance queries with ties can order connections and supports differently across library versions. Merged models are therefore compared by physical connection keys and pair groups. The bicrystal ghost configuration uses its stored initial stencil and protection flags, checked against a fingerprint of the physical model; a modified geometry refits the weights when `initial_stencil` is removed. Fracture evolution after initialization is computed by the solver.

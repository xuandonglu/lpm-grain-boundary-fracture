# Ghost coupling of rotated grain lattices in the nonlocal lattice particle method

In the nonlocal lattice particle method (LPM), each grain of a polycrystal carries its own particle lattice, aligned with the crystal orientation. Neighboring lattices do not match at a grain boundary, so the model needs a connection between them. This code connects the grains with ghost points. A bond that crosses the boundary ends at a ghost point placed where the owner's lattice puts its far end. The ghost point moves with nearby particles of the other grain through interpolation weights.

- The reactions at the ghost points follow from the lattice energy through the transpose of the interpolation.
- The weights come from a regularized residual minimization, which keeps force errors small at intact boundaries.
- When a crack opens at the boundary, a jump-enriched interpolation lets the displacement jump across it, and the supports follow the crack.

The baseline is particle merging. It replaces nearby particles by a shared point and reconnects their bonds by distance. Two variants are included: an energy-matched one, whose separation work per unit boundary area equals the bulk value, and an uncalibrated one ("direct reconnection").

[Reproduction guide](docs/REPRODUCTION.md) · [Data dictionary](docs/DATA.md) · [Native solver build](docs/BUILD.md) · [Verification record](docs/VERIFICATION.md)

## Cases

The cohesive cases use a body-centered-cubic lattice with two interaction shells, bcc Fe elastic constants and a cohesive bond law based on the universal binding energy relation. The {110}-to-{100} cleavage-energy ratio is 1.2. Crack growth in the bicrystal and multigrain cases is driven by an anisotropic crack-tip (K) field whose center follows the tip. Each grain-boundary model is compared with a single crystal of the same geometry, material, pre-crack and loading.

| Case | What it tests |
|---|---|
| Single-junction bicrystals | Two grains with the same orientation and material, so an ideal connection leaves the single-crystal response unchanged. Lattice shifts of grain B ("registrations") change the junction geometry. Three layouts: a crack crossing the junction, a junction parallel to the crack 2 h above it, and a crack growing on the junction. |
| Transparent multigrain specimens | Four Voronoi layouts (seeds 1–4) with one common orientation in all grains. A crack is loaded by a K field and grows through successive boundaries. Measures: crack path, load steps without new separation, final load. |
| Tensile strips | Grip-loaded strips with a short pre-crack. One strip has a common orientation in all grains; three strips have different grain orientations. Measure: load and location of the first separated pair. |
| Interpolation controls | Regularization level of the weights, support rules for the ghost points (owner-only force transfer, static supports, one-sided supports), and the partition threshold of the crack-aware supports. |
| Wedge-loaded Fe–Si bicrystals | Whole specimens with a steel carrier and a bicrystal insert, cleaving particle by particle on {100} and {110} planes. Only the measured tilt and twist change between bicrystals; the calculated crossing toughness ratios are compared with measurements. See [`fe_si_specimen/`](fe_si_specimen/README.md). |

Registrations of the single-junction tests, in junction coordinates (x normal to the junction, y tangential, z periodic), in lattice spacings h:

| Name | Δx, Δy, Δz | Purpose |
|---|---|---|
| zero shift | 0, 0, 0 | coincident lattices |
| s0 | 0.37, 0, 0.23 | cleavage layers aligned across a non-matching junction |
| s1 | 0.37, 0.61, 0.23 | cleavage layers offset by 0.11 h |
| s2 | 0.37, 0.25, 0.23 | cleavage layers offset by 0.25 h |

The parallel-junction and crack-on-junction layouts use the s1 shift written in their rotated junction axes (0.61, −0.37, 0.23). The periodic thickness is five lattice spacings. In run tags and `bicrystal_controls.json`, registrations are indexed 0–3 in the order above, and s2 appears as `sq`.

## Quick start

Use Python 3.10 or later, from the repository root:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
python -m lpm_fracture validate
python -m lpm_fracture reproduce --output outputs/reproduced
python -m unittest discover -s tests
```

These commands check the archive and recompute the summary measures from the stored load histories and separation events. They do not run new fracture simulations.

## Generate and solve a model

```sh
python -m lpm_fracture export --config examples/smoke_ghost.json --output outputs/smoke/model.bin
```

This writes a small check model and its sidecars. To compute a load history, build the native solver ([BUILD.md](docs/BUILD.md)) and run it explicitly:

```sh
python -m lpm_fracture solve --config examples/smoke_ghost.json --solver build/cohesive_solver --model outputs/smoke/model.bin --output outputs/smoke/check --threads 2 --check
```

On Windows the executable is normally `build/cohesive_solver.exe`. Remove `--check` to compute a load history. The `bicrystal_*` and `multigrain_*` configurations are full-size cases and need much more time and memory. Run one case at a time; `--threads` is capped at eight.

## Contents

| Directory | Contents |
|---|---|
| `src/lpm_fracture/` | Geometry, interpolation, weight fitting, energy matching, model export and analysis |
| `src/native/` | C cohesive-fracture solver and PARDISO wrapper |
| `examples/` | Model configurations and run settings |
| `data/raw/cohesive/` | Load histories, separation events and model metadata of 56 runs |
| `data/geometry/` | Compressed geometry templates for model regeneration |
| `data/stencils/` | Initial ghost supports and weights of the bicrystal ghost model |
| `data/results/` | Summary measures of the runs |
| `data/experiments/` | Measured tilt, twist and crossing toughness of Fe–3%Si bicrystals |
| `fe_si_specimen/` | GPU drivers, model builder and results of the wedge-loaded Fe–Si bicrystals |
| `provenance/` | File hashes and tested environment |

The public interface is in `models.py`, `solver.py`, `analysis.py` and `cli.py`. Numerical kernels are grouped by topic under `_core/`. Some internal names follow the run tags of the archive; [DATA.md](docs/DATA.md) explains them.

## Citation and licensing

Citation metadata is in [CITATION.cff](CITATION.cff). Experimental data sources are cited in [NOTICE.md](NOTICE.md) and in the CSV header.

**An open-source license has not yet been selected.** This package does not grant a redistribution or reuse license. Source and data attributions remain applicable.

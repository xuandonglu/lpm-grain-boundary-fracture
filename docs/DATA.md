# Data dictionary

## Organization

`data/cohesive_runs.json` lists every stored cohesive run. Each entry has a descriptive `id`, the run tag `source_tag` used inside the files, the compressed files of the run, a `scope` (`main` or `appendix`, the latter for interpolation controls) and a `context` that locates the run in the summary files. The files of a run are in `data/raw/cohesive/<id>/`:

| File | Contents |
|---|---|
| `history.txt.gz` | One row per accepted load step |
| `events.txt.gz` | One row per separated pair |
| `model.json` | Geometry, material, loading and construction settings |
| `solver_summary.txt` | Solver setup and final diagnostic lines |
| `*.kf` | K-field normalization, crack center and Stroh coefficients (K-loaded models only) |

`data/results/` holds the summary measures of the runs. `data/geometry/` holds compressed geometry templates, and `data/stencils/` holds the initial ghost supports and weights of the bicrystal ghost model. `data/experiments/` holds measured values of Fe–Si bicrystals. The whole-specimen Fe–Si model has its own folder, [`fe_si_specimen/`](../fe_si_specimen/README.md).

## History columns

Zero-based column indices of `history.txt.gz`; the header of each file is authoritative.

| Index | Field | Meaning |
|---:|---|---|
| 0 | `step` | Accepted loading step |
| 1 | `lam` | Applied load factor λ |
| 2 | `nsep` | Cumulative separated pairs |
| 3 | `new` | Newly separated pairs in this step |
| 4–5 | `its`, `err` | Solver iterations and residual |
| 6 | `energy` | Model energy at the accepted state |
| 7–8 | `backoffs`, `newton_total` | Load backoffs and iteration work |
| 9 | `t` | Elapsed wall time, seconds |
| 10–11 | `tipx`, `tipy` | Main-crack tip coordinates in lattice units |
| 12–13 | `kxc`, `kyc` | K-field center |
| 14–16 | `recentres`, `nmain`, `nclus` | K-field recentering and crack-cluster diagnostics |
| 17–19 | `Rx`, `Ry`, `Rz` | Net reaction of the prescribed particles |
| 20 | `sum\|R\|` | Sum of reaction magnitudes; half of it is the grip force of a tensile strip |

`events.txt.gz` columns are `step, lam, pair, xm, ym, zm, shell, ghost, owner`: separation step, load factor, pair identifier, midpoint coordinates, interaction shell, ghost flag and owning particle.

## Measures

- Lengths are in lattice spacings h; elastic constants are in GPa.
- **Crossing measure** of a bicrystal: the largest load factor reached up to the first arrival of the crack tip two lattice spacings beyond the junction, divided by the load factor of the first separation. A separation at a remote junction is reported as a location event, not as a crossing.
- **Multigrain main crack**: separated-pair midpoints linked within three lattice spacings, with periodicity through the thickness, and rooted at the pre-crack. `projected_reference_distance` is the mean nearest-point distance in the x–y plane from the crack path to the single-crystal path, over their common x range.
- **Load steps without new separation** are counted after more than 100 pairs have separated and while the tip is away from the specimen ends.
- **Strip initiation**: load factor and location of the first separated pair.

## Summary files

| File | Contents |
|---|---|
| `bicrystal_controls.json` | Single-junction runs: initiation, crossing load and tip data per construction and registration |
| `multigrain_controls.json` | Transparent multigrain specimens 1–4: final load, crack path, load steps without new separation |
| `tensile_initiation.json` | Tensile strips: first separation, nucleation sites and independent cracks |
| `computational_cost.json` | Solver iterations, work and wall time of the multigrain runs |
| `crossing_measures_by_registration.csv` | Crossing measure of each construction for the four registrations |
| `crack_on_junction_initiation_propagation.csv` | Initiation and propagation loads of a crack growing on the junction |
| `transparent_strip_initiation.csv` | First separation in the strip with one common orientation |
| `interpolation_weights_by_regularization.csv` | Patch residual and weight range for three regularization levels and moving least squares |
| `solver_cost.csv` | Iterations per solve, relative work and wall time per construction |
| `support_rule_comparison.csv` | Crossing measures with alternative support rules |
| `partition_threshold_sensitivity.csv` | Crossing measures for four partition thresholds of the crack-aware supports |

## Experimental values

`data/experiments/fe_si_qiao_argon_2003.csv` transcribes the tilt, twist and normalized boundary-crossing toughness of 17 Fe–Si bicrystals. `fe_si_specimen/model/specimens.csv` gives the same specimens with the printed angles in radians and the initial crack length of specimen 4. Sources are listed in [NOTICE.md](../NOTICE.md).

`fe_si_specimen/results/crossing_toughness_ratios.csv` lists, for the 13 compared bicrystals, the role of the bicrystal (calibration or validation), its tilt and twist, the initiation load P1, the breakthrough load P3, and the measured and calculated crossing toughness ratios with their difference.

## Geometry and binary model format

`data/geometry/*.json.gz` stores dimensions, seeds, rotations, shifts and material settings. The companion `*.txt.gz` templates contain particle and interaction data read by `model_export.py` through `paths.open_geometry`.

`data/stencils/bicrystal_ghost.npz` stores the initial support indices, fitted weights and support-derived protection flags of the bicrystal ghost model, together with a SHA256 fingerprint of the physical model it belongs to.

The native binary format is written by `_core/model_export.write` and read by `_core/binary_model.read`. It stores 64-bit integer headers, model dimensions and parameters, positions, prescribed degrees of freedom, bond owners, shells, pair identifiers and flags, directions, stiffnesses and sparse support weights.

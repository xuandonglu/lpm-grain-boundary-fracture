# Reproduction guide

Run commands from the repository root after `python -m pip install -e .`. With a non-editable installation, set `LPM_FRACTURE_ROOT` to the checkout that contains `data/` and `provenance/`.

## 1. Recompute the summary measures

```sh
python -m lpm_fracture validate
python -m lpm_fracture reproduce --output outputs/reproduced
```

`reproduce` recomputes the measures from the stored load histories and separation events and compares them value by value with the summary files:

- `bicrystal_measures.csv`: initiation, crossing load and crossing measure of every single-junction run;
- `multigrain_measures.csv`: main-crack size, final load, load steps without new separation and distance to the single-crystal path;
- `strip_initiation.csv`: first-separation load of every tensile strip;
- `reproduction_report.json`: every comparison and its difference.

A failed comparison returns a nonzero exit status. `validate` also checks the file hashes in `provenance/checksums.json`, imports the kernels and checks moment preservation under a nullspace correction of the weights.

## 2. Generate models

```sh
python -m lpm_fracture export --config examples/bicrystal_ghost.json --output outputs/bicrystal_ghost/model.bin
python -m lpm_fracture export --config examples/bicrystal_merging.json --output outputs/bicrystal_merging/model.bin
python -m lpm_fracture export --config examples/bicrystal_reference.json --output outputs/bicrystal_reference/model.bin
python -m lpm_fracture export --config examples/multigrain_ghost.json --output outputs/multigrain_ghost/model.bin
```

Each export runs in a fresh interpreter and never overwrites an output. Sidecars include the geometry metadata, the configuration, grain identifiers and, for K-loaded models, a K-field file.

`method` selects the construction: `ghost` (regularized ghost coupling), `merging` (energy-matched particle merging), `reference` (single crystal) or `direct_reconnection` (merging without energy matching, for the parallel-junction family). Geometry templates encode the orientations, shifts and periodic thickness of each case.

`examples/bicrystal_ghost.json` also names `initial_stencil`, the stored initial supports and weights of that model. Distance ties between equidistant neighbors can be ordered differently across SciPy versions, and the stored stencil fixes them. A fingerprint of geometry, interactions, parameters, prescribed degrees of freedom and pre-cut flags is checked before the stencil is applied, and a mismatch raises an error. Remove the option to fit fresh weights for a modified model. Crack-aware support updates during fracture are computed by the solver.

`smoke_ghost.json` is a small check model. The `solver` section of each configuration sets the load interval and a wall-time limit; a run that ends at its time limit is not a completed fracture history.

## 3. Run the cohesive solver

After [building](BUILD.md):

```sh
python -m lpm_fracture solve --config examples/bicrystal_ghost.json --solver build/cohesive_solver --model outputs/bicrystal_ghost/model.bin --output outputs/bicrystal_ghost/run --threads 2
```

Use `.exe` on Windows. The launcher passes the `.kf` sidecar of K-loaded models; tensile strips use prescribed grip displacements instead. It selects the energy gradient, the truncated Newton solver, jump enrichment and the partition threshold from the configuration, and it clears inherited `GH_*` environment settings before setting its own. `--check` compares the energy gradient and tangent with central differences instead of computing a load history. The launcher accepts one to eight threads.

The nonlinear fracture branch can depend on floating-point libraries, tolerances, load backoffs and separation ordering. Compare a new calculation through the measures above.

## 4. Whole-specimen Fe–Si model

The wedge-loaded bicrystal specimens use a GPU code with its own drivers and model builder. See [`fe_si_specimen/README.md`](../fe_si_specimen/README.md).

## 5. File hashes

After an intentional change of a file, regenerate the hash list and rerun the checks:

```sh
python tools/update_checksums.py
python -m lpm_fracture validate
```

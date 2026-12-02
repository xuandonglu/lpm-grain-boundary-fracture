# Wedge-loaded Fe–Si bicrystal specimens

This folder holds the whole-specimen model of wedge-loaded Fe–3%Si bicrystals. A cleavage crack starts at a machined notch in grain A, arrests at the grain boundary, and breaks through into grain B. Only the measured tilt and twist of the boundary change from one bicrystal to the next. The calculated crossing toughness ratios are compared with measurements on 12 bicrystals; a thirteenth bicrystal (specimen 4) sets the common model parameters.

## Model

- **Specimen.** A steel carrier, 100 mm long, 24.25 mm high and 4 mm thick, holds a Fe–Si bicrystal insert that spans 42.2–82.2 mm along the crack path and 10 mm in height. Two 60° side grooves reduce the net thickness on the crack plane to 3 mm. The initial notch reaches 55.4 mm from the loaded end, and the grain boundary crosses the crack path at 66.4 mm.
- **Lattices.** The carrier and both grains use body-centered-cubic lattices with two interaction shells. The lattice spacing is 0.25 mm in the insert and 0.5 mm in the carrier. Steel: E = 200 GPa, Poisson ratio 0.3, density 7850 kg/m³. Fe–Si: C11 = 222.3 GPa, C12 = 135.5 GPa, C44 = 123 GPa, density 7650 kg/m³.
- **Orientations.** Grain A has its cube axes along the specimen axes. Grain B is rotated by the measured tilt and twist. The remaining in-plane rotation of grain B is 0°, and the boundary plane is inclined by 25°.
- **Coupling.** Ghost coupling joins the two grains and joins the insert to the coarser carrier. Each ghost site uses 16 candidate particles and the regularization μ = 0.1.
- **Cleavage.** A particle cleaves on the {100} or {110} plane whose normal strain first reaches the threshold of its family, 0.00239 for {100} and 0.00473 for {110}. All intact interactions of the particle on one side of the plane are removed. The new crack surface is a disk of radius 0.15 mm, which also removes ghost interactions that cross it and excludes support particles behind it. Carrier particles do not cleave.
- **Loading.** The opening is prescribed as equal and opposite displacements of the particles within 0.375 mm of the loaded end. The load is the total reaction of the loaded particles in one arm.
- **Solution.** Each stage finds the opening that brings the most critical particle to its threshold (relative tolerance 10⁻⁶). The opening is then held for at most 200 μs while the particle motion is integrated with a velocity damping rate of 2000 s⁻¹, and the state is relaxed to static equilibrium. For the first cleavage, at the machined notch, the critical opening is multiplied by an initiation factor of 1.23.

## Measures

- **Initiation load P1**: load at the first cleavage at the notch.
- **Breakthrough load P3**: load at the start of the first held opening after the arrest at the boundary whose cleavage lowers the load by at least 10% and extends the crack at least 3 mm into grain B in each of six equal intervals across the thickness.
- **Crossing toughness ratio**: R = P3 · 66.4 / (P̄1 · 55.4), where P̄1 = 281.04 N is the mean initiation load of all bicrystals and 66.4 mm and 55.4 mm are the crack lengths at the boundary and at the notch.

`results/crossing_toughness_ratios.csv` lists P1, P3, the calculated and measured ratios and their difference for the 13 compared bicrystals. The differences for the 12 validation bicrystals range from −8.0% to +4.8%; ten of them lie within 5%.

## Files

| Path | Contents |
|---|---|
| `native/native_gpu.c` | Particle model, ghost coupling, crack-aware supports, particle cleavage, solvers and checkpoints |
| `native/full_driver_*.c` | Staged drivers: `ordered` (initial states), `ordered_adaptive` (staged loading), `stationary_hold` (held openings), `parallel_unpack` (staged loading with parallel host unpacking) |
| `native/force_gpu.cu`, `force_gpu.ptx`, `force_gpu_runtime_*.h` | GPU force evaluation and its host runtime |
| `native/pardiso_abi_safe.c` | PARDISO call wrapper |
| `model/prepare_placement_input.py` | Builds the specimen: carrier, insert, grains, ghost supports and loading groups |
| `model/prepare_oriented_input.py` | Applies the measured tilt and twist of one bicrystal from `model/specimens.csv` |
| `model/regularize_gb_weights.py` | Fits the boundary ghost weights by regularized residual minimization |
| `model/build_coarse_correction.py`, `gmg_coarse_nocache.py` | Rigid-aggregate coarse correction used as a solver preconditioner |
| `model/lattice/` | Lattice, cleavage, cohesive and K-field modules used by the model builder |
| `build.sh`, `compile_gpu_kernel.py` | Native and GPU kernel builds |

## Requirements

The source files are the ones used for the calculations, on Windows with a GNU-target Clang compiler (Zig 0.17 `cc`), Intel oneMKL 2025 (PARDISO, LP64), an OpenMP runtime, Python 3 with NumPy, SciPy and Numba, and an NVIDIA GPU of compute capability 12.0 with a CUDA 13 driver. The bundled `force_gpu.ptx` targets that architecture; `compile_gpu_kernel.py` regenerates it with NVRTC. Python scripts must be run with `python -I`.

The model input files of a full specimen are large, and one bicrystal takes many hours on one GPU. The model input files and calculation histories are not included.

## Running one bicrystal

Set the working locations first:

```sh
export FESI_WORK=/path/to/work          # receives inputs/, runs/, checks/
export FESI_RECORDS=$FESI_WORK/records  # JSON records written by the model scripts
```

1. Build the model input for bicrystal `N` with the common geometry, then fit its boundary weights:

   ```sh
   python -I model/prepare_oriented_input.py --case N --height-mm 24.25 --gb-mm 66.4 --left-mm 42.2 --right-mm 82.2 --length-mm 100 --notch-mm 55.4 --purpose frozen_transfer
   python -I model/regularize_gb_weights.py <input> --mu 0.1 --label reg1e1
   ```

2. Compute the initial equilibrium and the coarse correction:

   ```sh
   native/drv_parallel_unpack.exe <input>.bin runs/<tag>_zero dumpinitial 0.0005
   python -I model/build_coarse_correction.py <input> <tag>_zero_stage0000.ckpt
   ```

3. Run the stages. The first stage cleaves grain A from the notch; each later stage resumes from the previous checkpoint (`FULL_RESUME`) and stops at the end of one held opening:

   ```sh
   native/drv_parallel_unpack.exe <input>.bin runs/<tag>_initial calibrate 0.0005
   native/drv_parallel_unpack.exe <input>.bin runs/<tag>_A run 0.0005
   native/drv_parallel_unpack.exe <input>.bin runs/<tag>_s002 run 0.0005
   ```

Environment settings of the stages:

| Variable | Value | Meaning |
|---|---|---|
| `FULL_E1` | 0.0023903791693568504 | {100} cleavage strain threshold |
| `FULL_NOTCH_OVERSTRESS` | 1.23456790123457 | Initiation factor of the machined notch |
| `FULL_DT` | 0.0015 (first stage), 0.00075 (later stages) | Dimensionless time step |
| `FULL_HOLD_US`, `FULL_DAMPING` | 200, 2000 | Hold duration (μs) and damping rate (s⁻¹) |
| `FULL_DELTA_MAX` | 0.0009 | Largest opening increment |
| `FULL_ADAPTIVE_MICRO`, `FULL_ABORT_OFFPLANE` | 1, 1 | Adaptive stepping; stop if the A crack leaves its plane |
| `FULL_MAXSTAGE` | stage number | Last stage of this call |
| `FULL_THREADS` | 2 | Host threads; results depend on the thread count |
| `FULL_GPU`, `FULL_GPU_PTX` | 1, `native/force_gpu.ptx` | GPU force evaluation |
| `GH_FRAMES` | `<input>_frames.txt` | Grain frames written by the model builder |
| `FULL_COARSE_FILE` | `checks/<input>_coarse6p0.precond` | Coarse correction |
| `FULL_RESUME`, `FULL_STOP_FILE` | checkpoint, stop flag | Stage continuation |

The breakthrough stage is identified from the stage histories with the P3 rule above.

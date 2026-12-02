# Building the cohesive solver

Archive analysis requires only the Python dependencies. A new cohesive fracture calculation also requires a C11 compiler with C99 complex arithmetic, an OpenMP development runtime and Intel oneMKL with the LP64 PARDISO interface. Obtain these dependencies separately.

## CMake build

With the oneMKL environment initialized and CMake 3.21 or later:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

If oneMKL is not found, pass `-DMKL_DIR=<oneMKL CMake configuration directory>` or initialize the oneAPI environment. Intel documents the imported `MKL::MKL` target in its [oneMKL CMake guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2023-0/cmake-config-for-onemkl.html).

The configuration uses OpenMP for particle loops and sequential oneMKL calls, which avoids two OpenMP runtimes in one process. For Intel-threaded MKL, use a matching Intel OpenMP toolchain and set `-DMKL_THREADING=intel_thread`. Run times depend on this choice.

The source uses C99 complex arithmetic. Linux GCC/Clang and Windows Clang/MinGW are suitable; the MSVC C compiler does not provide the same complex-number interface. The CMake path has not been tested separately from the direct build below.

## Windows direct build

With a GNU-target Clang-compatible compiler and the MKL/OpenMP headers and import libraries:

```sh
clang -O3 -std=c11 -I "$MKL_INCLUDE" -c src/native/pardiso_wrapper.c -o build/pardiso_wrapper.o
clang -O3 -std=c11 -fopenmp -DPARDISO=pardiso_abi_safe \
  -I "$MKL_INCLUDE" -I "$OPENMP_INCLUDE" \
  src/native/cohesive_solver.c build/pardiso_wrapper.o \
  -L "$MKL_LIBRARY_DIR" -lmkl_rt -liomp5 -o build/cohesive_solver.exe
```

Add the runtime DLL directory to `PATH`. The build was tested with Zig's `cc` front end (`-target x86_64-windows-gnu`).

`pardiso_wrapper.c` preserves registers around the PARDISO call for the Windows GNU/Clang target; the assembly is guarded by platform and compiler checks, and elsewhere the wrapper calls PARDISO directly. `PARDISO=pardiso_abi_safe` redirects the call without changing the numerical algorithm.

## Check before solving

```sh
python -m lpm_fracture export --config examples/smoke_ghost.json --output outputs/smoke/model.bin
python -m lpm_fracture solve --config examples/smoke_ghost.json --solver build/cohesive_solver.exe --model outputs/smoke/model.bin --output outputs/smoke/check --threads 2 --check
```

Inspect the log for `RESULT checkE`, which compares the energy gradient and tangent action with central differences. For the small ghost model the relative discrepancies are near 10⁻¹⁰.

## Whole-specimen Fe–Si model

The GPU drivers of the wedge-loaded bicrystal model are built with `fe_si_specimen/build.sh`; see [`fe_si_specimen/README.md`](../fe_si_specimen/README.md).

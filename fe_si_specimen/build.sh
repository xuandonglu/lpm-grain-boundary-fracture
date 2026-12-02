#!/bin/bash
# Build the staged drivers of the whole-specimen model.
# Set CC, MKL_INCLUDE, OMP_INCLUDE and LIB_DIR (oneMKL and OpenMP import libraries) for your system.
set -eu
cd "$(dirname "$0")/native"
CC=${CC:-"zig cc -target x86_64-windows-gnu"}
: "${MKL_INCLUDE:?set MKL_INCLUDE to the oneMKL include directory}"
: "${OMP_INCLUDE:?set OMP_INCLUDE to the directory holding omp.h}"
: "${LIB_DIR:?set LIB_DIR to the directory with mkl_rt and iomp5 import libraries}"
FLAGS="-O3 -std=c11 -fopenmp -I$OMP_INCLUDE -I$MKL_INCLUDE -DPARDISO=pardiso_abi_safe"
$CC -O3 -std=c11 -I"$MKL_INCLUDE" -c pardiso_abi_safe.c -o pardiso_safe.o
for driver in ordered ordered_adaptive stationary_hold parallel_unpack; do
    $CC $FLAGS "full_driver_$driver.c" pardiso_safe.o -L"$LIB_DIR" -lmkl_rt -liomp5 -o "drv_$driver.exe"
done
echo "built: $(ls drv_*.exe | tr '\n' ' ')"

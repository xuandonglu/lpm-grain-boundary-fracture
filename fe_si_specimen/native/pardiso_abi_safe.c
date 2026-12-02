/* Work-around for this local build: MKL 2025.0 PARDISO (Anaconda mkl_rt) returns with callee-saved
 * xmm9..xmm15 modified (violates the Windows x64 ABI), which corrupts values the zig/clang-compiled caller
 * keeps in those registers (seen: LPM-C Newton threshold TOLITER*tol_multiplier became 0).
 * The empty asm with xmm6..15 clobbers forces this wrapper's prologue/epilogue to save/restore them.
 * Use: compile LPM-C sources with -DPARDISO=pardiso_abi_safe and link this file (compiled WITHOUT that define). */
#include <mkl.h>
void pardiso_abi_safe(_MKL_DSS_HANDLE_t pt, const MKL_INT *maxfct, const MKL_INT *mnum, const MKL_INT *mtype,
                      const MKL_INT *phase, const MKL_INT *n, const void *a, const MKL_INT *ia, const MKL_INT *ja,
                      MKL_INT *perm, const MKL_INT *nrhs, MKL_INT *iparm, const MKL_INT *msglvl, void *b, void *x,
                      MKL_INT *error)
{
    pardiso(pt, maxfct, mnum, mtype, phase, n, a, ia, ja, perm, nrhs, iparm, msglvl, b, x, error);
    __asm__ volatile("" ::: "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "memory");
}

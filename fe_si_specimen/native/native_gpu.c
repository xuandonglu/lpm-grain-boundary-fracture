static unsigned long long gpu_state_epoch=1;
static void gpu_mark_dirty(void){gpu_state_epoch++;}
/* drv_ghu22 (mk_drv22.py from drv_ghu20b.c): GH_PC7=1 -> the fork's plmode 7 particle cleavage, header of mk_drv22.py. */
/* fork/runs_gh/drv_ghu.c -- plmode 8 (bond-level UBER, finite kinematics) with GENERAL bond supports (gh_export.py pxu).
 * Directed bond b, owner i, far end = supports {(m, w)} (ordinary bond: (j, 1); ghost bond: interpolation of its site):
 *     v_b = d0_b n_b + u_i - sum_m w_m u_m,  r_b = |v_b|,  e_b = v_b / r_b,  x_b = r_b - d0_b
 *     D_{p,s} = sum_{bonds b' of p in shell s} psi(x_b'),   Dbar_b = sum_m w_m D_{m,s_b}
 *     F_b = phi'(x_b) + psi'(x_b) T (D_{i,s_b} + Dbar_b),   P_in,i = sum_{b of i} F_b e_b     (force-based)
 *     phi, psi = the fork's ubLaw (cleavage.h): phi = E[1 - (1 + x/l) e^{-x/l}], psi = x e^{-x/l} for x > 0 and UBER bonds,
 *     harmonic (phi = Kn x^2, psi = x) otherwise; E = 2 Kn l^2; separation-energy multiplier g: E -> gE, l -> sqrt(g) l.
 * For single supports this is exactly the fork's computeBondForceUberAll (plmode 8).  Equilibrium P_in = 0 on the free
 * dofs is solved by Newton with the exact (nonsymmetric) Jacobian, PARDISO mtype 11 (fork ABI-safe wrapper), line search
 * and PD-clipped tangent after failures, transcribing the fork's drv_px minimiser (see solve()).
 * Loading protocol = runs_px/drv_px.c run_uber (clamped strip): lam0 -> lam1 by dlam, 'fine' after the first separation
 * (step repeated), runaway control (more than GH_MAXNEW new separated bonds in one solve -> load x (1 - GH_BACK), resolve),
 * separated bond: x >= 3.8897 l sqrt(g) (90 % of the separation energy released), stop when damage reaches the grip
 * layers (|y - y0| > H/2 - 7) or the right edge (x >= W - 4).
 * usage: drv_ghu.exe <model.bin> <out_prefix> <lam0> <lam1> <dlam> <fine>      (run)
 *        drv_ghu.exe <model.bin> <out_prefix> check [lam]                        (Jacobian / linear-limit checks)
 * env:   GH_THREADS (2), GH_TOL (3.16e-7, max |P_in| on free dofs, as drv_px), GH_MAXIT (300), GH_MAXNEW (40), GH_BACK (0.01),
 *        GH_TMAX (s, 6 h)
 *        GH_TN=1 (drv_ghu5): truncated Newton as the fork driver drv_px minimize (Steihaug PCG with a 3x3 block-Jacobi
 *        preconditioner on the symmetric part of the Jacobian, stop at negative curvature, inexact tolerance
 *        eta = min(0.1, sqrt(err)) >= 1e-3, line search on the merit with the 0.5 cap, clip escalation after failures,
 *        at most 6 failures per solve); for models without ghost bonds this is the fork algorithm.
 *        GH_TN=2 (drv_ghu7, hybrid): every solve starts with exact Newton directions (PARDISO LU of the nonsymmetric
 *        Jacobian).  An exact step is only a TRIAL: it is kept if it is quadratic (full step, residual at least halved),
 *        no further bond passed the UBER peak and none separated; otherwise it is rolled back and the rest of the solve
 *        uses the truncated-Newton directions above from the same state.  Stable states converge fast (also for ghost
 *        models); every step that changes the softening zone follows the fork path from its onset.
 *        GH_TN=3 (drv_ghu8): as GH_TN=2, and inside the truncated-Newton part every iteration whose PCG met no negative
 *        curvature (locally convex: the basin is already chosen) tries the exact Newton step first (same trial rules,
 *        rolled back to the PCG step if not quadratic): the slow linear tail of CG-on-sym(J) for ghost models is replaced
 *        by quadratic convergence, the path choice at negative curvature stays the fork one.
 *        GH_TN=4 (drv_ghu9, flow): exact Newton steps (PARDISO, nonsymmetric) while they are quadratic (full step,
 *        residual at least halved, no further bond past the UBER peak or separated); otherwise implicit overdamped
 *        dynamics (pseudo-transient continuation): (J_clip + mu diag|J|) du = -P_in, every step accepted, the largest
 *        displacement increment capped at GH_FLOWCAP l_min (0.5), mu by switched evolution relaxation (x err_new /
 *        err_old, clamped to [0.2, 5] per step, >= 1e-6).  Exact-Newton trials resume once max |P_in| < 1e-3.  Defined for
 *        nonsymmetric (ghost) and symmetric (J04) models alike: the path through an instability is the overdamped flow.
 *        GH_PPRULE=0: an exact step that only moves further bonds past the UBER peak (stable softening) is accepted.
 *        GH_TN=5 (drv_ghu10, separation flow): Newton steps as drv_ghu (exact tangent, PD-clipped tangent after a slow
 *        step, back to exact after a full clipped step, line search on the merit) as long as NO bond separates in the
 *        step; a step that separates a bond (or a failed line search) is rolled back and the solve continues with the
 *        overdamped flow (PTC) above until max |P_in| < 1e-3.  Every separation event, i.e. the crack path, is decided by
 *        the overdamped dynamics; stable softening converges like Newton.
 *        drv_ghu11: the flow reuses one factorisation of (J_clip + mu diag|J|) for up to GH_FLOWREUSE (8) steps (refactorised
 *        when the residual ratio of a step exceeds 0.9), mu starts at GH_FLOWMU0 (1) at every switch to the flow, and the
 *        switched-evolution update may divide mu by up to 10 per refactorisation (cumulative residual ratio).
 *        GH_TN=6 (drv_ghu12, energy-guided): Newton on P_in = 0 (exact / PD-clipped tangent) while no bond separates in a
 *        step.  A step that separates a bond is rolled back and the separation event is resolved by the fork truncated
 *        Newton (drv_px minimize) on the surrogate energy Pi (the energy-coupled ghost model: symmetric, conservative;
 *        matrix-free Hessian of Pi incl. the reactions on the interpolation supports), until max |dPi/du| < tol; then
 *        Newton on P_in = 0 again (force-based ghost equilibrium).  For models without ghost bonds Pi is the plmode 8
 *        energy and its gradient is P_in: separation events follow exactly the fork algorithm.
 *        One energy phase per solve: once it has converged, the rest of the solve is Newton on P_in with separations
 *        allowed (the energy-coupled and force-coupled ghost equilibria can differ near a boundary; switching back and
 *        forth between them cycles), i.e. the energy phase selects the path of the instability, the force model sets
 *        the final equilibrium.  For models without ghost bonds the energy equilibrium is already the force one.
 *        drv_ghu13: the runaway control (GH_MAXNEW new separations) acts inside the energy phase only for models without
 *        ghost bonds (fork minimiser); for ghost models it acts in the force phase.
 *        drv_ghu14: for ghost models the runaway check is applied to the converged force equilibrium of each solve only
 *        (the force phase right after the energy phase still carries transient separations that close again).
 *        drv_ghu15: for ghost models the energy phase has its own runaway control at 4 x GH_MAXNEW new separations (stops
 *        avalanches as the fork's control does, without the false triggers of the energy-phase overshoot), and the
 *        force equilibrium after the energy phase is computed by the original drv_ghu solver (exact / PD-clipped Newton,
 *        line search on the merit, pseudo-transient steps after failures) from the energy-phase state.
 *        drv_ghu16: livelock breaker.  A ghost model can cycle: the energy phase passes 4 x GH_MAXNEW new separations at
 *        lam*, the step backs off, the force equilibrium at the lower load has no new separation, the next step returns to
 *        lam* (PXK_s3 with physical f: 6 cycles at lam = 0.958, 1.7 h).  After two consecutive load steps that backed off
 *        without any new separation, the energy-phase cap no longer declares a runaway by itself: the force equilibrium
 *        is computed from the capped energy-phase state (drv_ghu solver, no inner cap) and the step counts as a runaway
 *        only if that equilibrium has more than GH_MAXNEW new separations (the fork's criterion).  Reset by any step
 *        with new separations.  Identical to drv_ghu15 when no such cycle occurs.
 *        drv_ghu17: (a) jump acceptance.  The UBER law is reversible, so at a genuine instability the back-off returns the
 *        crack to the arrested state and the next step crosses the critical load again (Sigma13 twist, xg 17: unstable at
 *        lam = 1.3939-1.3960, stable at 1.3921, one cycle per 1.5 h).  After three load steps that backed off without any new
 *        separation (the livelock breaker of drv_ghu16 is already on), the critical load is bracketed within one back-off
 *        (1 percent) and the following load steps are solved without runaway control until one has new separations (the
 *        crack then jumps to its next arrested state at that trial load: the quasi-static response of load control at an
 *        instability; the stable steps in between, below the critical load, are unaffected).  The re-centre solves of
 *        that step keep the runaway control.  'jump accepted' / jumps_accepted count only steps that actually jumped.
 *        (b) checkpoint / restart.  The state of the reversible model is u (plus the load, the K-field centre and the
 *        step bookkeeping incl. the stop flag); after every load step it is written to <prefix>_ckpt.tmp, checked, and
 *        moved to <prefix>_ckpt.bin (the previous one kept as _ckpt.bak).  With GH_RESTART=1 a run continues from the
 *        newest readable of .bin / .tmp / .bak; hist / events are trimmed to the restored step and appended; a restart
 *        without any checkpoint refuses to overwrite an existing history.  GH_TMAX and the solver statistics count from
 *        the restart; 2-thread PARDISO runs are not bit-reproducible anyway (iparm[1] = 3), so a restarted run agrees
 *        with an uninterrupted one to round-off until the next instability, not bit for bit.
 *        (c) progress lines inside long load steps (each back-off and re-centre solve).
 *        drv_ghu18: pure energy mode (GH_EMODE=1, with GH_TN=1).  The internal force is the gradient of the surrogate energy
 *        Pi (energy-coupled ghost model: ghost-bond reactions distributed to the interpolation supports, symmetric Hessian,
 *        Newton's third law), i.e. P_in := dPi/du everywhere, and the fork's truncated Newton runs on Pi with the exact
 *        Hessian-vector product (hessvec_E).  With interpolation weights optimised for the (generalised) patch test
 *        (ai_lpm/gb3d/ghost_energy_opt.py) this is a symmetric, momentum-conserving ghost lattice; for models without ghost
 *        bonds Pi is the plmode 8 energy and the run is identical to GH_TN=1 (the fork's minimiser).
 *        drv_ghu19: crack-aware ghost supports (GH_CA=1).  The exported support list of a ghost bond is its candidate set
 *        (the nmls nearest particles of the grain that owns the site).  After every load step (and after the pre-cut) the
 *        candidates are split into components connected through intact ordinary bonds (not pre-cut, pair not separated,
 *        separation = the event threshold of count_sep); the site is interpolated only from the component of the candidate
 *        nearest to it, with linear MLS weights over that component (Gaussian h = GH_HMLS, default 0.9 = ghost3d; nearest
 *        support alone if fewer than 6 or cond > 1e8, as ghost3d._mls).  A ghost bond whose candidates all stay connected
 *        keeps its exported weights (MLS or optimised).  So no ghost site is interpolated across a crack (report 16 /
 *        ai_lpm/gb3d/ghost_crackfield.py: static supports that straddle a crack near the boundary bridge its faces).  When
 *        weights change, the step is re-solved at the same load (up to 10 times, back-off as for re-centring).  The
 *        support pattern is unchanged (excluded candidates get weight 0), so the sparse structures are reused.  GH_CA=0:
 *        identical to drv_ghu18.
 *        GH_CATHR = t (drv_ghu19b): an ordinary bond counts as broken for the support split when its opening x >= t l (default
 *        3.8897 = the separation threshold, i.e. the same as above; t = 1: as soon as the bond is past the UBER peak).
 *        usage (check):  drv_ghu12.exe model.bin prefix checkE [lam]   (Hessian of Pi vs central differences of dPi/du)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mkl.h>
#include <omp.h>
#include <complex.h>

#ifndef PARDISO
#define PARDISO pardiso
#else
void PARDISO(_MKL_DSS_HANDLE_t, const MKL_INT *, const MKL_INT *, const MKL_INT *, const MKL_INT *, const MKL_INT *,
             const void *, const MKL_INT *, const MKL_INT *, MKL_INT *, const MKL_INT *, MKL_INT *, const MKL_INT *,
             void *, void *, MKL_INT *);
#endif

static int64_t N, nb, nsup;
static int ver;
static double T, s_c, tie, kg, Lz, ul[2] = {1, 1}, y0c, Hd, Wd, a0c;
static int emode = 0;                     /* drv_ghu18: P_in := dPi/du */
static int ca_on = 0, ngb = 0, *gbl = NULL;  /* drv_ghu20 (generated by mk_drv20.py from drv_ghu19.c; adds GH_CAENR) -- drv_ghu19: crack-aware ghost supports */
static double *sw0 = NULL, ca_h = 0.9, ca_thr = 3.8897;
static long n_ca_updates = 0, n_ca_changed = 0;
static double *X, *ubc, *bn, *bd0, *bkn, *bxi, *sw, *gmul;
static unsigned char *fixd, *flag, *coh, *alive;
static int *own, *shl, *pairid, *sidx, *optr, *olist, *fmap;
static int64_t *sptr;
static int npid, nf, nthr = 2;
/* drv_ghu22: plmode 7 particle cleavage (GH_PC7=1, header of mk_drv22.py) */
static int pc7_on = 0, pc7_ngr = 0, *pc7_gid = NULL, *pc7_pb = NULL, *pc7_nm = NULL, *pc7_plane = NULL, *pc7_used = NULL;
static int *pc7_fpl = NULL, pc7_arg = -1, pc7_nmech_last = 0, pc7_maxev = 100000;
static unsigned char *pc7_prot = NULL, *cutf = NULL;
static double pc7_R[8][9], pc7_nsp[8][13][3], pc7_ncr[13][3], pc7_thr[13];
static double pc7_e1 = 0.0963985788113695, pc7_e2 = 0.14836900227211966, pc7_e3 = -1.0, pc7_w[2] = {1.0, 1.0};
/* Optional mesoscale resolved-normal-stress cleavage. Default remains strain. */
static int pc7_criterion=0;
static double pc7_sigma100=0.,pc7_sthr[13];
static const double pc7_C11=222.3,pc7_C12=135.5,pc7_C44=123.; /* GPa, same Fe-Si elasticity */
static double pc7_tie = 1e-9, pc7_rtol = 1e-6, pc7_kmech = 0.0, pc7_mechk = 1.0, pc7_rmax = 0.0;
static double *pc7_ratio = NULL, *pc7_eb = NULL, *pc7_strn = NULL, (*pc7_md)[3][3] = NULL;
static long pc7_nev = 0, pc7_ncut = 0, pc7_npart = 0;
static const char *pc7_fam[13];
static double *pc7_ts = NULL, *pc7_uref = NULL, pc7_lammax = 50.0;   /* threshold noise; spring anchors; load cap */
static int pc7_anchor0 = 0, pc7_dumpev = 0;   /* GH_PC7_DUMPEV=k: dump the state at the critical load of event k (before it is applied) */
static int *pc7_dom = NULL, *pc7_mate = NULL, *pc7_fptr = NULL, *pc7_flist = NULL;   /* ghost bonds as virtual pairs */
static int pc7_gcut = 1, *pc7_sp2 = NULL, *pc7_sl2 = NULL;   /* GH_PC7_GCUT=2: geometric cut of foreign ghost bonds, no mates */
static double pc7_rp = 0.6;                                   /* GH_PC7_RP: radius of a particle's new crack-surface patch (h) */
static long pc7_nfcut = 0;
static int pc7_siderule = 1;                                  /* GH_PC7_SIDE=2: crack-continuity side (else the fork's e c^2) */
static double pc7_sideR = 1.0;                                /* GH_PC7_SIDER: radius of the existing-surface search (h) */
static long pc7_nside_cont = 0, pc7_nside_over = 0;
static int pc7_npatch = 0, pc7_cpatch = 0;                    /* crack patches of failed particles: X(3) n(3) side Delta */
static double *pc7_patch = NULL;
static long pc7_nhidden = 0;
static int pc7_precrack_vis=0;
static long pc7_precrack_hidden=0;
static int pc7_visible(const double *st, const double *Y);
static long pc7_nallhid = 0, pc7_nfew = 0;   /* GH_CA=2: ghost bonds cut with every candidate hidden; single-particle fallbacks */
static int pc7_cut(int b);
/* state */
static double *u, *ev3, *rr, *xb, *d1p, *d2p, *pp, *d1s, *d2s, *Fb, *cb, *Dps, *fint, *gE, *gcor, *ubase;

static void *xread(FILE *f, size_t sz, size_t n)
{
    void *p = malloc(sz * (n ? n : 1));
    if (n && fread(p, sz, n, f) != n) { fprintf(stderr, "short read\n"); exit(2); }
    return p;
}

static void load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    int64_t h[8]; double d[16] = {0};
    if (fread(h, 8, 8, f) != 8) { fprintf(stderr, "bad header\n"); exit(2); }
    ver = (int)h[3];
    if (fread(d, 8, ver == 2 ? 16 : 8, f) != (size_t)(ver == 2 ? 16 : 8)) { fprintf(stderr, "bad header\n"); exit(2); }
    N = h[0], nb = h[1], nsup = h[2];
    T = d[0], s_c = d[1], tie = d[2], kg = d[3], Lz = d[4];
    if (ver == 2) ul[0] = d[5], ul[1] = d[6], y0c = d[7], Hd = d[8], Wd = d[9], a0c = d[10];
    X = xread(f, 8, 3 * N); fixd = xread(f, 1, 3 * N); ubc = xread(f, 8, 3 * N);
    own = xread(f, 4, nb); shl = xread(f, 4, nb); pairid = xread(f, 4, nb); flag = xread(f, 1, nb);
    bn = xread(f, 8, 3 * nb); bd0 = xread(f, 8, nb); bkn = xread(f, 8, nb); bxi = xread(f, 8, nb);
    sptr = xread(f, 8, nb + 1); sidx = xread(f, 4, nsup); sw = xread(f, 8, nsup);
    if (ver == 2) { coh = xread(f, 1, nb); gmul = xread(f, 8, nb); }
    else { coh = calloc(nb, 1); gmul = malloc(nb * 8); for (int64_t b = 0; b < nb; b++) gmul[b] = 1.0; }  /* v1: harmonic */
    fclose(f);
    npid = 0;
    for (int64_t b = 0; b < nb; b++) if (pairid[b] + 1 > npid) npid = pairid[b] + 1;
    unsigned char *pal = malloc(npid);
    memset(pal, 1, npid);
    for (int64_t b = 0; b < nb; b++) if (flag[b] & 4) pal[pairid[b]] = 0;
    alive = malloc(nb);
    gpu_mark_dirty();
    for (int64_t b = 0; b < nb; b++) alive[b] = pal[pairid[b]];
    free(pal);
    optr = calloc(N + 1, sizeof(int)); olist = malloc(nb * sizeof(int));
    for (int64_t b = 0; b < nb; b++) optr[own[b] + 1]++;
    for (int64_t i = 0; i < N; i++) optr[i + 1] += optr[i];
    int *fill = calloc(N, sizeof(int));
    for (int64_t b = 0; b < nb; b++) olist[optr[own[b]] + fill[own[b]]++] = (int)b;
    free(fill);
    fmap = malloc(3 * N * sizeof(int));
    nf = 0;
    for (int64_t k = 0; k < 3 * N; k++) fmap[k] = fixd[k] ? -1 : nf++;
    u = calloc(3 * N, 8); ev3 = calloc(3 * nb, 8); rr = calloc(nb, 8); xb = calloc(nb, 8);
    d1p = calloc(nb, 8); d2p = calloc(nb, 8); pp = calloc(nb, 8); d1s = calloc(nb, 8); d2s = calloc(nb, 8);
    Fb = calloc(nb, 8); cb = calloc(nb, 8); Dps = calloc(2 * N, 8); fint = calloc(3 * N, 8);
    gE = calloc(3 * N, 8); gcor = calloc(3 * N, 8); ubase = calloc(3 * N, 8);
}

/* ------------------------------------------------------------------ law and state */
static inline double lb(int64_t b) { return ul[shl[b]] * sqrt(gmul[b]); }

static inline void law(int64_t b, double x, double *phi, double *dphi, double *d2phi, double *psi, double *dpsi, double *d2psi)
{
    double kk = 2.0 * bkn[b];                       /* E / l^2 = 2 Kn (elastic consistency, independent of g) */
    if (coh[b] && x > 0.0) {
        double l = lb(b), t = x / l, e = exp(-t);
        *phi = kk * l * l * (1.0 - (1.0 + t) * e); *dphi = kk * x * e; *d2phi = kk * (1.0 - t) * e;
        *psi = x * e; *dpsi = (1.0 - t) * e; *d2psi = (t - 2.0) * e / l;
    } else {
        *phi = 0.5 * kk * x * x; *dphi = kk * x; *d2phi = kk; *psi = x; *dpsi = 1.0; *d2psi = 0.0;
    }
}

static double energy_acc;
/* bond kinematics, law, multibody sums, bond forces, internal forces; returns the stored energy expression
   sum_b phi_b / 2 + T/2 sum D^2 (the plmode 8 energy for symmetric models; only a diagnostic for ghost bonds) */
static void eval_state(void)
{
    double en = 0;
    #pragma omp parallel for num_threads(nthr) reduction(+:en)
    for (int64_t b = 0; b < nb; b++) {
        if (!alive[b]) continue;
        const double *n = bn + 3 * b; int i = own[b];
        double v[3] = {bd0[b] * n[0] + u[3 * i], bd0[b] * n[1] + u[3 * i + 1], bd0[b] * n[2] + u[3 * i + 2]};
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) {
            int m = sidx[q];
            for (int c = 0; c < 3; c++) v[c] -= sw[q] * u[3 * m + c];
        }
        double r = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        rr[b] = r; xb[b] = r - bd0[b];
        for (int c = 0; c < 3; c++) ev3[3 * b + c] = v[c] / r;
        double phi;
        law(b, xb[b], &phi, &d1p[b], &d2p[b], &pp[b], &d1s[b], &d2s[b]);
        en += 0.5 * phi;
    }
    #pragma omp parallel for num_threads(nthr) reduction(+:en)
    for (int64_t i = 0; i < N; i++) {
        double D0 = 0, D1 = 0;
        for (int k = optr[i]; k < optr[i + 1]; k++) {
            int b = olist[k];
            if (!alive[b]) continue;
            if (shl[b] == 0) D0 += pp[b]; else D1 += pp[b];
        }
        Dps[2 * i] = D0, Dps[2 * i + 1] = D1;
        en += 0.5 * T * (D0 * D0 + D1 * D1);
    }
    #pragma omp parallel for num_threads(nthr)
    for (int64_t b = 0; b < nb; b++) {
        if (!alive[b]) continue;
        int s = shl[b];
        double Db = 0;
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) Db += sw[q] * Dps[2 * sidx[q] + s];
        double M = T * (Dps[2 * own[b] + s] + Db);
        Fb[b] = d1p[b] + d1s[b] * M;
        cb[b] = d2p[b] + d2s[b] * M;
    }
    #pragma omp parallel for num_threads(nthr)
    for (int64_t i = 0; i < N; i++) {
        double f[3] = {0, 0, 0};
        for (int k = optr[i]; k < optr[i + 1]; k++) {
            int b = olist[k];
            if (!alive[b]) continue;
            for (int c = 0; c < 3; c++) f[c] += Fb[b] * ev3[3 * b + c];
        }
        for (int c = 0; c < 3; c++) fint[3 * i + c] = f[c];
    }
    energy_acc = en;
    /* gradient of the surrogate energy (= P_in for ordinary bonds; differs at ghost bonds: their reactions on the supports) */
    memset(gE, 0, 3 * N * sizeof(double));
    for (int64_t b = 0; b < nb; b++) {
        if (!alive[b]) continue;
        const double *e = ev3 + 3 * b;
        double G = 0.5 * d1p[b] + T * d1s[b] * Dps[2 * own[b] + shl[b]];
        int i = own[b];
        for (int c = 0; c < 3; c++) gE[3 * i + c] += G * e[c];
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++)
            for (int c = 0; c < 3; c++) gE[3 * sidx[q] + c] -= sw[q] * G * e[c];
    }
    if (pc7_nm) {                                    /* drv_ghu22: plmode 7 mechanism springs (fork pcMechanismForces) */
        double es = 0;
        for (int64_t i = 0; i < N; i++)
            for (int k = 0; k < pc7_nm[i]; k++) {
                const double *m = pc7_md[i][k];
                double um = m[0] * (u[3 * i] - pc7_uref[3 * i]) + m[1] * (u[3 * i + 1] - pc7_uref[3 * i + 1]) +
                            m[2] * (u[3 * i + 2] - pc7_uref[3 * i + 2]);
                es += 0.5 * pc7_kmech * um * um;
                for (int a = 0; a < 3; a++) { fint[3 * i + a] += pc7_kmech * um * m[a]; gE[3 * i + a] += pc7_kmech * um * m[a]; }
            }
        energy_acc += es;
    }
    if (emode) memcpy(fint, gE, 3 * N * sizeof(double));
}

/* line-search merit: surrogate energy with the dead-load ghost-force correction at the base point u0 of the line search,
   E*(u) = Pi(u) - (dPi/du(u0) - P_in(u0)) . (u - u0), so that grad E* at u0 equals P_in(u0) (consistent Armijo slope); for models
   without ghost bonds the correction is zero (round-off) and E* = Pi, the fork's merit */
static void merit_base(void)
{
    for (int64_t k = 0; k < 3 * N; k++) { gcor[k] = fixd[k] ? 0.0 : gE[k] - fint[k]; ubase[k] = u[k]; }
}
static double merit(void)
{
    double s = 0;
    for (int64_t k = 0; k < 3 * N; k++) s += gcor[k] * (u[k] - ubase[k]);
    return energy_acc - s;
}

static double gmax_free(void)
{
    double m = 0;
    for (int64_t k = 0; k < 3 * N; k++) if (!fixd[k] && fabs(fint[k]) > m) m = fabs(fint[k]);
    return m;
}

/* ------------------------------------------------------------------ Jacobian rows (sparse accumulator per thread) */
typedef struct { double *acc; int *mark, *list, nl, stamp; } spa_t;

static inline void spa_add(spa_t *S, int col, const double c[3], double v)
{
    if (S->mark[col] != S->stamp) { S->mark[col] = S->stamp; S->list[S->nl++] = col; S->acc[3 * col] = S->acc[3 * col + 1] = S->acc[3 * col + 2] = 0.0; }
    S->acc[3 * col] += c[0] * v, S->acc[3 * col + 1] += c[1] * v, S->acc[3 * col + 2] += c[2] * v;
}

/* rows a += coef[a] * scale * d x_b  (d x_b = e_b . (du_i - sum w du_m)) */
static inline void add_V(spa_t *S, int b, const double coef[3], double scale)
{
    const double *e = ev3 + 3 * b;
    int i = own[b];
    for (int c = 0; c < 3; c++) spa_add(S, 3 * i + c, coef, scale * e[c]);
    for (int64_t k = sptr[b]; k < sptr[b + 1]; k++) {
        int m = sidx[k]; double w = sw[k];
        for (int c = 0; c < 3; c++) spa_add(S, 3 * m + c, coef, -scale * w * e[c]);
    }
}

/* rows += coef * d D_{p,s} */
static inline void add_D(spa_t *S, int p, int s, const double coef[3])
{
    for (int k = optr[p]; k < optr[p + 1]; k++) {
        int b = olist[k];
        if (shl[b] == s && alive[b]) add_V(S, b, coef, d1s[b]);
    }
}

static int clip_on = 0;
static double clipf = 1e-3;
static void row_block(spa_t *S, int i)
{
    S->stamp++; S->nl = 0;
    double cD[2][3] = {{0}};
    for (int k = optr[i]; k < optr[i + 1]; k++) {
        int b = olist[k];
        if (!alive[b]) continue;
        const double *e = ev3 + 3 * b;
        int s = shl[b];
        double cc = cb[b];
        if (clip_on && cc < clipf * 2.0 * bkn[b]) cc = clipf * 2.0 * bkn[b];   /* PD-clipped axial curvature (fork ub_tangent 2) */
        double c1[3] = {cc * e[0], cc * e[1], cc * e[2]};
        add_V(S, b, c1, 1.0);
        double g = Fb[b] / rr[b];                         /* geometric stiffness F/r (I - e e^T) d v_b */
        for (int c = 0; c < 3; c++) {
            double gc[3] = {g * ((c == 0) - e[0] * e[c]), g * ((c == 1) - e[1] * e[c]), g * ((c == 2) - e[2] * e[c])};
            spa_add(S, 3 * i + c, gc, 1.0);
            for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) spa_add(S, 3 * sidx[q] + c, gc, -sw[q]);
        }
        for (int a = 0; a < 3; a++) cD[s][a] += T * d1s[b] * e[a];
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) {
            double w = sw[q], c2[3] = {T * d1s[b] * w * e[0], T * d1s[b] * w * e[1], T * d1s[b] * w * e[2]};
            add_D(S, sidx[q], s, c2);
        }
    }
    for (int s = 0; s < 2; s++) add_D(S, i, s, cD[s]);
    if (pc7_nm)                                      /* drv_ghu22: mechanism springs k m m^T (fork pcAddMechanismStiffness) */
        for (int k = 0; k < pc7_nm[i]; k++) {
            const double *m = pc7_md[i][k];
            for (int b2 = 0; b2 < 3; b2++) {
                double c3[3] = {pc7_kmech * m[0] * m[b2], pc7_kmech * m[1] * m[b2], pc7_kmech * m[2] * m[b2]};
                spa_add(S, 3 * i + b2, c3, 1.0);
            }
        }
    double I3[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; a++) spa_add(S, 3 * i + a, I3[a], kg);   /* tangent regularisation only (not in P_in) */
}

/* ------------------------------------------------------------------ CSR (free x free) on the intact pattern */
static MKL_INT *ia, *ja;
static double *va, *rhs, *dabs_;
static int *pcp, *pcol, *dpos;
static int64_t nnz;
static spa_t *spas;

static int cmpint(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

static void build_pattern(void)
{
    spa_t *S = &spas[0];
    pcp = malloc((N + 1) * sizeof(int));
    int64_t cap = 64 * N, tot = 0;
    pcol = malloc(cap * sizeof(int));
    pcp[0] = 0;
    for (int64_t i = 0; i < N; i++) {
        row_block(S, (int)i);
        qsort(S->list, S->nl, sizeof(int), cmpint);
        for (int k = 0; k < S->nl; k++) {
            int col = S->list[k];
            if (fmap[col] < 0) continue;
            if (tot >= cap) { cap *= 2; pcol = realloc(pcol, cap * sizeof(int)); }
            pcol[tot++] = col;
        }
        pcp[i + 1] = (int)tot;
    }
    ia = malloc((nf + 1) * sizeof(MKL_INT));
    nnz = 0;
    int r = 0;
    ia[0] = 0;
    for (int64_t i = 0; i < N; i++)
        for (int a = 0; a < 3; a++) {
            if (fmap[3 * i + a] < 0) continue;
            nnz += pcp[i + 1] - pcp[i];
            ia[++r] = (MKL_INT)nnz;
        }
    ja = malloc(nnz * sizeof(MKL_INT)); va = malloc(nnz * sizeof(double));
    rhs = malloc(nf * sizeof(double)); dabs_ = malloc(nf * sizeof(double)); dpos = malloc(nf * sizeof(int));
    r = 0;
    for (int64_t i = 0; i < N; i++)
        for (int a = 0; a < 3; a++) {
            if (fmap[3 * i + a] < 0) continue;
            MKL_INT o = ia[r];
            dpos[r] = -1;
            for (int k = pcp[i]; k < pcp[i + 1]; k++, o++) {
                ja[o] = fmap[pcol[k]];
                if (pcol[k] == 3 * i + a) dpos[r] = (int)o;
            }
            r++;
        }
}

static long assemble(void)
{
    long dropped = 0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthr) reduction(+:dropped)
    for (int64_t i = 0; i < N; i++) {
        spa_t *S = &spas[omp_get_thread_num()];
        if (fmap[3 * i] < 0 && fmap[3 * i + 1] < 0 && fmap[3 * i + 2] < 0) continue;
        row_block(S, (int)i);
        int inpat = 0;
        for (int k = 0; k < S->nl; k++) inpat += fmap[S->list[k]] >= 0;
        if (inpat > pcp[i + 1] - pcp[i]) dropped += inpat - (pcp[i + 1] - pcp[i]);
        for (int a = 0; a < 3; a++) {
            int fr = fmap[3 * i + a];
            if (fr < 0) continue;
            MKL_INT o = ia[fr];
            for (int k = pcp[i]; k < pcp[i + 1]; k++, o++) {
                int col = pcol[k];
                va[o] = (S->mark[col] == S->stamp) ? S->acc[3 * col + a] : 0.0;
            }
        }
    }
    for (int r = 0; r < nf; r++) dabs_[r] = fabs(va[dpos[r]]);
    return dropped;
}

/* ------------------------------------------------------------------ PARDISO */
static void *pt[64];
static MKL_INT iparm[64], mtype = 11, maxfct = 1, mnum = 1, msglvl = 0, nrhs = 1, perm_dummy;
static int analysed = 0, have_factor = 0, cgsL = 0;
static long n_cgs_ok = 0;
static long n_fact = 0, n_newton = 0, n_reject = 0, n_backoff = 0;
static double t_fact = 0, t_asm = 0;

static int psolve(double *x)
{
    MKL_INT err = 0, n = nf, phase;
    double t0 = omp_get_wtime();
    if (!analysed) {
        memset(pt, 0, sizeof pt); memset(iparm, 0, sizeof iparm);
        iparm[0] = 1; iparm[1] = 3; iparm[7] = 2; iparm[9] = 13; iparm[10] = 1; iparm[12] = 1; iparm[34] = 1;
        phase = 11;
        PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &n, va, ia, ja, &perm_dummy, &nrhs, iparm, &msglvl, rhs, x, &err);
        if (err) return (int)err;
        analysed = 1;
    }
    /* GH_CGS = L > 0: CGS preconditioned with the previous LU factor (PARDISO iparm[3] = 10 L + 1, tolerance 10^-L);
       PARDISO refactorises only when CGS fails (iparm[19] < 0).  Inexact Newton directions; convergence is still
       measured on max |P_in|. */
    iparm[3] = (cgsL > 0 && have_factor) ? 10 * cgsL + 1 : 0;
    phase = 23;
    PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &n, va, ia, ja, &perm_dummy, &nrhs, iparm, &msglvl, rhs, x, &err);
    if (iparm[3] > 0) { if (iparm[19] > 0) n_cgs_ok++; else n_fact++; } else n_fact++;
    have_factor = 1;
    t_fact += omp_get_wtime() - t0;
    return (int)err;
}

static int psolve_reuse(double *x)                /* back substitution with the current factor (phase 33) */
{
    MKL_INT err = 0, n = nf, phase = 33;
    double t0 = omp_get_wtime();
    iparm[3] = 0;
    PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &n, va, ia, ja, &perm_dummy, &nrhs, iparm, &msglvl, rhs, x, &err);
    t_fact += omp_get_wtime() - t0;
    return (int)err;
}

/* ------------------------------------------------------------------ matrix-free Hessian of the surrogate energy Pi
   Pi = sum_b phi(x_b)/2 + T/2 sum_(p,s) D_ps^2,  x_b = |d0 n + u_i - sum_m w_m u_m| - d0,  g_b = dx_b/du (e_b at i,
   -w_m e_b at the supports).  H v = sum_b [c_b (g_b.v) + T psi'_b S_(i,s)] g_b + G_b/r_b L_b^T (I - e e^T) L_b v with
   c_b = phi''/2 + T psi'' D_(i,s), G_b = phi'/2 + T psi' D_(i,s), S_(p,s) = sum_(b in p,s) psi'_b (g_b.v).  PD clip of c_b
   (>= clip Kn_b) as the fork's prepare_hess. */
static double *hv_full, *hv_lv, *hv_sv, *hv_S, *hv_tb;
static int hclip_on = 0;
static double hclipf = 1e-3;

static void hv_alloc(void)
{
    hv_full = malloc(3 * N * sizeof(double)); hv_lv = malloc(3 * nb * sizeof(double)); hv_sv = malloc(nb * sizeof(double));
    hv_S = malloc(2 * N * sizeof(double)); hv_tb = malloc((size_t)nthr * 3 * N * sizeof(double));
}

static void hessvec_E(const double *vf, double *outf)
{
    for (int64_t k = 0; k < 3 * N; k++) hv_full[k] = fmap[k] >= 0 ? vf[fmap[k]] : 0.0;
    #pragma omp parallel for num_threads(nthr)
    for (int64_t b = 0; b < nb; b++) {
        if (!alive[b]) { hv_sv[b] = 0; continue; }
        int i = own[b];
        double L[3] = {hv_full[3 * i], hv_full[3 * i + 1], hv_full[3 * i + 2]};
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) {
            int m = sidx[q];
            for (int c = 0; c < 3; c++) L[c] -= sw[q] * hv_full[3 * m + c];
        }
        const double *e = ev3 + 3 * b;
        for (int c = 0; c < 3; c++) hv_lv[3 * b + c] = L[c];
        hv_sv[b] = e[0] * L[0] + e[1] * L[1] + e[2] * L[2];
    }
    #pragma omp parallel for num_threads(nthr)
    for (int64_t p = 0; p < N; p++) {
        double S0 = 0, S1 = 0;
        for (int k = optr[p]; k < optr[p + 1]; k++) {
            int b = olist[k];
            if (!alive[b]) continue;
            if (shl[b] == 0) S0 += d1s[b] * hv_sv[b]; else S1 += d1s[b] * hv_sv[b];
        }
        hv_S[2 * p] = S0, hv_S[2 * p + 1] = S1;
    }
    #pragma omp parallel num_threads(nthr)
    {
        int t = omp_get_thread_num();
        double *tb = hv_tb + (size_t)t * 3 * N;
        memset(tb, 0, 3 * N * sizeof(double));
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < nb; b++) {
            if (!alive[b]) continue;
            int i = own[b], sh = shl[b];
            const double *e = ev3 + 3 * b, *L = hv_lv + 3 * b;
            double Dq = Dps[2 * i + sh];
            double c = 0.5 * d2p[b] + T * d2s[b] * Dq;
            if (hclip_on && c < hclipf * bkn[b]) c = hclipf * bkn[b];
            double G = 0.5 * d1p[b] + T * d1s[b] * Dq, gr = G / rr[b];
            double ax = c * hv_sv[b] + T * d1s[b] * hv_S[2 * i + sh];
            double qv[3];
            for (int k = 0; k < 3; k++) qv[k] = ax * e[k] + gr * (L[k] - e[k] * hv_sv[b]);
            for (int k = 0; k < 3; k++) tb[3 * i + k] += qv[k];
            for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) {
                int m = sidx[q];
                for (int k = 0; k < 3; k++) tb[3 * m + k] -= sw[q] * qv[k];
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t k = 0; k < 3 * N; k++) {
            double sacc = 0;
            for (int tt = 0; tt < nthr; tt++) sacc += hv_tb[(size_t)tt * 3 * N + k];
            hv_full[k] = sacc;
        }
    }
    if (pc7_nm)                                      /* drv_ghu22: mechanism springs */
        for (int64_t i = 0; i < N; i++)
            for (int k = 0; k < pc7_nm[i]; k++) {
                const double *m = pc7_md[i][k];
                double vm = 0;
                for (int a = 0; a < 3; a++) { int r = fmap[3 * i + a]; if (r >= 0) vm += m[a] * vf[r]; }
                for (int a = 0; a < 3; a++) hv_full[3 * i + a] += pc7_kmech * vm * m[a];
            }
    for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) outf[fmap[k]] = hv_full[k] + kg * vf[fmap[k]];
}

/* ------------------------------------------------------------------ truncated Newton (GH_TN, fork drv_px minimize) */
static int tn_mode = 0;
static double *bjinv, *tn_tbuf;              /* 3x3 block-Jacobi inverses per particle; per-thread transpose buffers */
static long n_cg = 0, n_switch = 0, n_exact_in_tn = 0, n_flow = 0, n_etn = 0, n_force_finish = 0;
static double flowcap = 0.5, flowmu0 = 1.0;
static int flowreuse = 8;
static int pprule = 1;

/* out = 0.5 (J + J^T) v on the free dofs (J = va/ia/ja of the last assemble) */
static void symv(const double *v, double *out)
{
    #pragma omp parallel num_threads(nthr)
    {
        int t = omp_get_thread_num();
        double *tb = tn_tbuf + (size_t)t * nf;
        memset(tb, 0, nf * sizeof(double));
        #pragma omp for schedule(static)
        for (int r = 0; r < nf; r++) {
            double s = 0, vr = v[r];
            for (MKL_INT q = ia[r]; q < ia[r + 1]; q++) { s += va[q] * v[ja[q]]; tb[ja[q]] += va[q] * vr; }
            out[r] = 0.5 * s;
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int r = 0; r < nf; r++) {
            double s = 0;
            for (int k = 0; k < nthr; k++) s += tn_tbuf[(size_t)k * nf + r];
            out[r] += 0.5 * s;
        }
    }
}

static double jentry(int r, int c)
{
    MKL_INT lo = ia[r], hi = ia[r + 1] - 1;
    while (lo <= hi) { MKL_INT m = (lo + hi) / 2; if (ja[m] == c) return va[m]; if (ja[m] < c) lo = m + 1; else hi = m - 1; }
    return 0.0;
}

/* 3x3 block-Jacobi of the symmetric part, fixed dofs -> identity rows, shifted until positive definite (drv_px prepare_hess) */
static void bj_setup(void)
{
    #pragma omp parallel for num_threads(nthr)
    for (int64_t i = 0; i < N; i++) {
        double B[3][3];
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) {
            int rp = fmap[3 * i + p], rq = fmap[3 * i + q];
            B[p][q] = (rp < 0 || rq < 0) ? (p == q ? 1.0 : 0.0) : 0.5 * (jentry(rp, rq) + jentry(rq, rp));
        }
        double tr = B[0][0] + B[1][1] + B[2][2], sh = 0;
        double Bi[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (!(tr > 0)) tr = 1.0;
        for (int tries = 0; tries < 30; tries++) {
            double A[3][3];
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) A[p][q] = B[p][q] + (p == q ? sh : 0);
            int ok = A[0][0] > 0;
            if (ok) {
                double L00 = sqrt(A[0][0]), L10 = A[1][0] / L00, L20 = A[2][0] / L00, l11 = A[1][1] - L10 * L10;
                ok = l11 > 0;
                if (ok) { double L11 = sqrt(l11), L21 = (A[2][1] - L20 * L10) / L11; ok = A[2][2] - L20 * L20 - L21 * L21 > 1e-14 * fabs(tr); }
            }
            if (ok) {
                double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                             A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
                Bi[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det; Bi[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det;
                Bi[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det; Bi[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det;
                Bi[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det; Bi[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
                Bi[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det; Bi[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det;
                Bi[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
                break;
            }
            sh = (sh == 0) ? 1e-3 * fabs(tr) + 1e-8 : 4 * sh;
        }
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) bjinv[9 * i + 3 * p + q] = Bi[p][q];
    }
}

static void bj_apply(const double *r, double *z)        /* free-dof vectors */
{
    #pragma omp parallel for num_threads(nthr)
    for (int64_t i = 0; i < N; i++)
        for (int p = 0; p < 3; p++) {
            int rp = fmap[3 * i + p];
            if (rp < 0) continue;
            double s = 0;
            for (int q = 0; q < 3; q++) { int rq = fmap[3 * i + q]; if (rq >= 0) s += bjinv[9 * i + 3 * p + q] * r[rq]; }
            z[rp] = s;
        }
}

static double fdot(const double *a, const double *b)
{
    double s = 0;
    #pragma omp parallel for num_threads(nthr) reduction(+:s)
    for (int r = 0; r < nf; r++) s += a[r] * b[r];
    return s;
}

/* Steihaug PCG: H d = -g (H = sym(J)), stop at negative curvature (drv_px pcg) */
static int pcg_energy = 0;               /* 1: the operator is the Hessian of Pi (hessvec_E) */
static int tn_pcg(const double *g, double *d, double eta, int itmax, int *negc)
{
    double *r = malloc(nf * 8), *z = malloc(nf * 8), *p = malloc(nf * 8), *Hp = malloc(nf * 8);
    for (int k = 0; k < nf; k++) { d[k] = 0; r[k] = -g[k]; }
    double rn0 = sqrt(fdot(r, r));
    bj_apply(r, z);
    memcpy(p, z, nf * 8);
    double rz = fdot(r, z);
    int it;
    *negc = 0;
    for (it = 0; it < itmax; it++) {
        if (pcg_energy) hessvec_E(p, Hp); else symv(p, Hp);
        double pHp = fdot(p, Hp);
        if (pHp <= 1e-30 * fdot(p, p)) { *negc = 1; if (it == 0) memcpy(d, z, nf * 8); break; }
        double al = rz / pHp;
        for (int k = 0; k < nf; k++) { d[k] += al * p[k]; r[k] -= al * Hp[k]; }
        if (sqrt(fdot(r, r)) <= eta * rn0) { it++; break; }
        bj_apply(r, z);
        double rz2 = fdot(r, z), be = rz2 / rz;
        rz = rz2;
        for (int k = 0; k < nf; k++) p[k] = z[k] + be * p[k];
    }
    free(r); free(z); free(p); free(Hp);
    n_cg += it;
    return it;
}

/* ------------------------------------------------------------------ separation bookkeeping */
static unsigned char *sepf;            /* per pair id: currently separated */
static int count_pp(void)
{
    int n = 0;
    for (int64_t b = 0; b < nb; b++) n += alive[b] && coh[b] && xb[b] > lb(b);
    return n;
}
static int ca_find(int *p, int a) { while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; } return a; }

/* drv_ghu20: jump-enriched MLS over all candidates (header of mk_drv20.py).  Returns 1 and fills wn on success. */
static int ca_enr = 0;
static long n_enr = 0, n_enr_fb = 0;
static long n_enr_cap = 0, n_enr_cond = 0;
static int ca_enrich(int nc, int *par, int r0, double (*Y)[3], const double *d, double *wn)
{
    /* drv_ghu20b: singleton components (one candidate, not the site's) are dropped and up to 12 further components are
       enriched (basis <= 16). */
    int root[64], cnt[64], nr = 0, ci[64], m = 0, map_[64];
    for (int k = 0; k < nc; k++) {
        int r = ca_find(par, k), e = -1;
        for (int q = 0; q < nr; q++) if (root[q] == r) { e = q; break; }
        if (e < 0) { root[nr] = r; cnt[nr] = 0; e = nr++; }
        cnt[e]++; ci[k] = e;
    }
    for (int q = 0; q < nr; q++) map_[q] = -2;                 /* -2: dropped singleton, -1: the site's component */
    for (int q = 0; q < nr; q++) {
        if (root[q] == r0) map_[q] = -1;
        else if (cnt[q] > 1) { if (m == 12) { n_enr_cap++; return 0; } map_[q] = m++; }
    }
    int nbas = 4 + m;
    double A[256], ev[16], phi[64];
    for (int x = 0; x < nbas * nbas; x++) A[x] = 0.0;
    for (int k = 0; k < nc; k++) {
        int e = map_[ci[k]];
        phi[k] = 0.0;
        if (e == -2) continue;
        double P[16];
        P[0] = 1.0; P[1] = Y[k][0]; P[2] = Y[k][1]; P[3] = Y[k][2];
        for (int x = 4; x < 16; x++) P[x] = 0.0;
        if (e >= 0) P[4 + e] = 1.0;
        phi[k] = exp(-(d[k] / ca_h) * (d[k] / ca_h));
        for (int x = 0; x < nbas; x++) for (int c = 0; c < nbas; c++) A[nbas * x + c] += phi[k] * P[x] * P[c];
    }
    if (LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', nbas, A, nbas, ev) != 0 || !(ev[0] > 0) || ev[nbas - 1] / ev[0] > 1e10) {
        n_enr_cond++;
        return 0;
    }
    double z[16] = {0};
    for (int e_ = 0; e_ < nbas; e_++) for (int x = 0; x < nbas; x++) z[x] += A[nbas * x + e_] * A[e_] / ev[e_];
    for (int k = 0; k < nc; k++) {
        int e = map_[ci[k]];
        if (e == -2) { wn[k] = 0.0; continue; }
        double v = z[0] + Y[k][0] * z[1] + Y[k][1] * z[2] + Y[k][2] * z[3];
        if (e >= 0) v += z[4 + e];
        wn[k] = phi[k] * v;
    }
    return 1;
}

static void ca_init(void)
{
    ngb = 0;
    for (int64_t b = 0; b < nb; b++) ngb += (flag[b] & 1) && sptr[b + 1] - sptr[b] > 1;
    gbl = malloc((ngb ? ngb : 1) * sizeof(int));
    ngb = 0;
    for (int64_t b = 0; b < nb; b++) if ((flag[b] & 1) && sptr[b + 1] - sptr[b] > 1) gbl[ngb++] = (int)b;
    sw0 = malloc(nsup * sizeof(double));
    memcpy(sw0, sw, nsup * sizeof(double));
}

/* crack-aware supports (header drv_ghu19); sepf must be current (count_sep).  Returns the number of ghost bonds whose
   weights changed. */
static int localca_lastpatch=-1;
static double *localca_box=NULL;
static long long localca_skipped=0,localca_checked=0;
static int ca_update(void)
{
    gpu_mark_dirty();
    int localized=ca_on==2 && pc7_precrack_vis && a0c>0. && Lz>1.e4;
    if(localized && !localca_box){
        localca_box=malloc((int64_t)ngb*6*8);if(!localca_box)exit(99);
        for(int g=0;g<ngb;g++){
            int b=gbl[g],i=own[b];double *box=localca_box+6*g;
            for(int c=0;c<3;c++)box[c]=box[3+c]=X[3*i+c]-bd0[b]*bn[3*b+c];
            for(int64_t k=sptr[b];k<sptr[b+1];k++)for(int c=0;c<3;c++){
                double x=X[3*sidx[k]+c];box[c]=fmin(box[c],x);box[3+c]=fmax(box[3+c],x);
            }
        }
    }
    int changed = 0;
    for (int g = 0; g < ngb; g++) {
        int b = gbl[g];
        if (!alive[b]) continue;
        if(localized && localca_lastpatch>=0 && localca_lastpatch<=pc7_npatch){
            int possible=0;const double *box=localca_box+6*g;
            for(int q=localca_lastpatch;q<pc7_npatch&&!possible;q++){
                const double *p=pc7_patch+8*q;double distance2=0.;
                for(int c=0;c<3;c++){
                    double centre=p[c]+p[6]*p[7]*p[3+c];
                    double d=fmax(fmax(box[c]-centre,centre-box[3+c]),0.);distance2+=d*d;
                }
                possible=distance2<=(pc7_rp+1.e-8)*(pc7_rp+1.e-8);
            }
            if(!possible){localca_skipped++;continue;}
        }
        localca_checked++;
        int64_t q0 = sptr[b];
        int nc = (int)(sptr[b + 1] - q0);
        double local_h = ca_h * (pc7_gid[sidx[q0]] == 0 ? 1.0 : 0.5);
        if (nc > 64) continue;
        int par[64], kn = 0;
        double Y[64][3], d[64], wn[64];
        const double *n = bn + 3 * b; int i = own[b];
        double st[3] = {X[3 * i] - bd0[b] * n[0], X[3 * i + 1] - bd0[b] * n[1], X[3 * i + 2] - bd0[b] * n[2]};
        for (int k = 0; k < nc; k++) {
            int p = sidx[q0 + k];
            par[k] = k;
            for (int c = 0; c < 3; c++) Y[k][c] = X[3 * p + c] - st[c];
            Y[k][2] -= Lz * round(Y[k][2] / Lz);
            d[k] = sqrt(Y[k][0] * Y[k][0] + Y[k][1] * Y[k][1] + Y[k][2] * Y[k][2]);
            if (d[k] < d[kn]) kn = k;
        }
        int vis_mode = (ca_on == 2 && (pc7_npatch > 0 || (pc7_precrack_vis && a0c > 0.)));
        if (vis_mode) {                                   /* drv_ghu22 GH_CA=2: visibility against plmode 7 crack patches */
            int kv = -1, nh = 0;
            for (int k = 0; k < nc; k++) {
                int v = pc7_visible(st, Y[k]);
                par[k] = v ? -1 : k;
                nh += !v;
                if (v && (kv < 0 || d[k] < d[kv])) kv = k;
            }
            if (kv < 0) {                             /* every candidate behind a crack patch: the bond spans the crack */
                if (alive[b]) { pc7_cut(b); pc7_nallhid++; changed++; }
                continue;
            }
            for (int k = 0; k < nc; k++) if (par[k] < 0 || k == kv) par[k] = kv;
            kn = kv;
            pc7_nhidden += nh > 0;
        }
        for (int k = 0; k < nc && !vis_mode; k++) {
            int p = sidx[q0 + k];
            for (int o = optr[p]; o < optr[p + 1]; o++) {
                int bb = olist[o];
                if ((flag[bb] & 1) || !alive[bb] || sptr[bb + 1] - sptr[bb] != 1) continue;
                if (ca_thr >= 3.8897 ? sepf[pairid[bb]] : (coh[bb] && xb[bb] >= ca_thr * lb(bb))) continue;
                int j = sidx[sptr[bb]];
                for (int k2 = 0; k2 < nc; k2++)
                    if (sidx[q0 + k2] == j) { int ra_ = ca_find(par, k), rb_ = ca_find(par, k2); if (ra_ != rb_) par[ra_] = rb_; break; }
            }
        }
        int r0 = ca_find(par, kn), ncomp = 0;
        for (int k = 0; k < nc; k++) ncomp += ca_find(par, k) == r0;
        if (ncomp == nc) {
            for (int k = 0; k < nc; k++) wn[k] = sw0[q0 + k];
        } else if (ca_enr && !vis_mode && ca_enrich(nc, par, r0, Y, d, wn)) {
            n_enr++;
        } else {
            if (ca_enr) n_enr_fb++;
            for (int k = 0; k < nc; k++) wn[k] = 0.0;
            int fb = ncomp < 6;
            if (!fb) {
                double A[16] = {0}, ev[4], phi[64];
                for (int k = 0; k < nc; k++) {
                    if (ca_find(par, k) != r0) continue;
                    double P[4] = {1.0, Y[k][0], Y[k][1], Y[k][2]};
                    phi[k] = exp(-(d[k] / local_h) * (d[k] / local_h));
                    for (int a = 0; a < 4; a++) for (int c = 0; c < 4; c++) A[4 * a + c] += phi[k] * P[a] * P[c];
                }
                if (LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', 4, A, 4, ev) != 0 || !(ev[0] > 0) || ev[3] / ev[0] > 1e8) fb = 1;
                else {
                    double z[4] = {0, 0, 0, 0};           /* z = V diag(1/ev) V^T e1, columns of A = eigenvectors */
                    for (int e_ = 0; e_ < 4; e_++) for (int a = 0; a < 4; a++) z[a] += A[4 * a + e_] * A[e_] / ev[e_];
                    for (int k = 0; k < nc; k++)
                        if (ca_find(par, k) == r0) wn[k] = phi[k] * (z[0] + Y[k][0] * z[1] + Y[k][1] * z[2] + Y[k][2] * z[3]);
                }
            }
            if (fb) { wn[kn] = 1.0; if (vis_mode) pc7_nfew++; }
        }
        int ch = 0;
        for (int k = 0; k < nc; k++) { if (fabs(wn[k] - sw[q0 + k]) > 1e-14) ch = 1; sw[q0 + k] = wn[k]; }
        changed += ch;
    }
    localca_lastpatch=localized?pc7_npatch:-1;
    return changed;
}

static int count_sep(void)
{
    memset(sepf, 0, npid);
    for (int64_t b = 0; b < nb; b++)
        if (alive[b] && coh[b] && xb[b] >= 3.8897 * lb(b)) sepf[pairid[b]] = 1;
    if (cutf) for (int p = 0; p < npid; p++) if (cutf[p]) sepf[p] = 1;   /* drv_ghu22: pairs cut by plmode 7 */
    int n = 0;
    for (int p = 0; p < npid; p++) n += sepf[p];
    return n;
}

/* ------------------------------------------------------------------ Newton with line search (as drv_px minimize) */
static double tol = 3.16e-7, lmin = 1.0;
static int maxit = 3000, maxnew = 40;
static long n_relax = 0;
static int verbose = 0;
/* drv_px 'minimize' transcribed to the force-based setting.  Direction d = -J^-1 P_in with the exact tangent first; after
   a failed line search the PD-clipped tangent (axial bond curvature >= clip k0; clip 1e-3, x10 per further failure, max 1;
   back to the exact tangent after a full step).  Line search (cap: max |a d| <= 0.5) on the surrogate energy
   Pi = sum_b phi_b / 2 + T/2 sum D^2 with Armijo slope P_in . d: Pi is the plmode 8 energy for ordinary bonds (exactly
   the fork's minimiser for J04/PX models); for ghost bonds P_in is not its gradient, so a step that halves max |P_in| is
   accepted as well (residual acceptance: local convergence to P_in = 0).  Not a descent direction: Jacobi-scaled -P_in.
   The line-search merit is E* = Pi with the dead-load ghost-force correction at the base point (merit()), so that the
   Armijo slope P_in . d is consistent also for ghost models (for ordinary bonds E* = Pi: the fork's merit).
   When the line search fails or stalls (accepted a < 1e-3; for ghost models the surrogate energy is not the potential of
   P_in, so its line search can stall): 5 pseudo-transient steps (J_clip + mu diag|J|) d = -P_in, capped at l_min / 2,
   always accepted, mu adapted to the residual ratio (implicit overdamped dynamics: consistent with P_in, no energy). */
static int force_finish = 0, cap_relax = 0;
static long n_cap_relaxed = 0, n_jump = 0;
static int solve(double lam, int runaway_ctl, double *err_out, int *runaway);
static int solve_tn(double lam, int runaway_ctl, double *err_out, int *runaway)
{
    for (int64_t k = 0; k < 3 * N; k++) if (fixd[k]) u[k] = lam * ubc[k];
    eval_state();
    double err = gmax_free(), Pi = energy_acc, clp = -1.0;
    int nsep0 = runaway_ctl ? count_sep() : 0, it, nfail = 0, direct = (tn_mode >= 2), nsep_start = count_sep();
    double mu_f = flowmu0, clp_d = -1.0, err_fact = 1.0;
    int reuse_left = 0, reuse_used = 0, etn_its = 0, n_sw_solve = 0, nsep_base_force = 0, force_free = 0;
    (void)nsep_base_force;
    *runaway = 0;
    double *g = malloc(nf * 8), *du = malloc(nf * 8), *u0 = malloc(3 * N * sizeof(double));
    for (it = 0; it < maxit && err > tol; it++) {
        double ta = omp_get_wtime();
        int negc = 0, was_direct = direct, npp_base = direct ? count_pp() : 0, nsep_base = direct ? count_sep() : 0;
        if (direct) {                                    /* hybrid: exact Newton direction (PARDISO, nonsymmetric) */
            clip_on = ((tn_mode == 5 || tn_mode == 6) && clp_d > 0); clipf = clp_d;
            long drop = assemble();
            if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) { g[fmap[k]] = fint[k]; rhs[fmap[k]] = -fint[k]; }
            t_asm += omp_get_wtime() - ta;
            int perr = psolve(du);
            n_newton++;
            if (perr || (!(fdot(g, du) < 0) && !force_free)) { direct = 0; n_switch++; it--; continue; }
        } else if (tn_mode == 4 || tn_mode == 5) {        /* overdamped flow (PTC) step, always accepted */
            int perr;
            if (reuse_left <= 0) {                        /* new factorisation of J_clip + mu diag|J| */
                if (reuse_used > 0) {                     /* SER on the cumulative residual ratio since the last one */
                    double qc = err / err_fact;
                    mu_f *= (qc < 0.1 ? 0.1 : (qc > 5 ? 5 : qc));
                    if (mu_f < 1e-6) mu_f = 1e-6;
                }
                clip_on = 1; clipf = 1e-3;
                long drop = assemble();
                if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
                for (int r = 0; r < nf; r++) va[dpos[r]] += mu_f * (dabs_[r] > 0 ? dabs_[r] : 1.0);
                for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) rhs[fmap[k]] = -fint[k];
                t_asm += omp_get_wtime() - ta;
                perr = psolve(du);
                reuse_left = flowreuse; reuse_used = 0; err_fact = err;
            } else {
                for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) rhs[fmap[k]] = -fint[k];
                perr = psolve_reuse(du);
            }
            reuse_left--; reuse_used++;
            n_newton++; n_flow++;
            if (perr) { mu_f *= 10; reuse_left = 0; continue; }
            double dmf = 0;
            for (int r = 0; r < nf; r++) if (fabs(du[r]) > dmf) dmf = fabs(du[r]);
            double af = (dmf > flowcap * lmin) ? flowcap * lmin / dmf : 1.0;
            memcpy(u0, u, 3 * N * sizeof(double));
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + af * du[fmap[k]];
            eval_state();
            double enf = gmax_free();
            if (!isfinite(enf)) { memcpy(u, u0, 3 * N * sizeof(double)); eval_state(); mu_f *= 10; reuse_left = 0; reuse_used = 0; n_reject++; continue; }
            double q = enf / err;
            if (q > 0.9) reuse_left = 0;                  /* stalled with the stale factor: refactorise */
            err = enf; Pi = energy_acc;
            if (verbose) printf("  flow %d err %.3e a %.3g dm %.3g mu %.2e nsep %d npp %d\n", it, err, af, dmf, mu_f, count_sep(), count_pp());
            if (runaway_ctl && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
            if (err < 1e-3) { direct = 1; clp_d = -1.0; reuse_left = 0; reuse_used = 0; }  /* near equilibrium again: Newton */
            continue;
        } else if (tn_mode == 6) {                        /* separation event: fork truncated Newton on Pi */
            clip_on = clp > 0; clipf = clp; hclip_on = clp > 0; hclipf = clp;
            long drop = assemble();
            if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
            bj_setup();
            double errE = 0;
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) { g[fmap[k]] = gE[k]; if (fabs(gE[k]) > errE) errE = fabs(gE[k]); }
            t_asm += omp_get_wtime() - ta;
            double eta = fmin(0.1, sqrt(errE)); if (eta < 1e-3) eta = 1e-3;
            double tc = omp_get_wtime();
            pcg_energy = 1;
            tn_pcg(g, du, eta, 2000, &negc);
            pcg_energy = 0;
            t_fact += omp_get_wtime() - tc;
            n_newton++; n_etn++;
            double slopeE = fdot(g, du);
            if (!(slopeE < 0)) { bj_apply(g, du); for (int r = 0; r < nf; r++) du[r] = -du[r]; slopeE = fdot(g, du); }
            double dmE = 0;
            for (int r = 0; r < nf; r++) if (fabs(du[r]) > dmE) dmE = fabs(du[r]);
            double PiE = energy_acc, aE = (dmE > 0.5) ? 0.5 / dmE : 1.0, PnE = PiE;
            memcpy(u0, u, 3 * N * sizeof(double));
            int okE = 0;
            for (int ls = 0; ls < 40; ls++) {
                for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + aE * du[fmap[k]];
                eval_state();
                PnE = energy_acc;
                double eE = 0;
                for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0 && fabs(gE[k]) > eE) eE = fabs(gE[k]);
                if (isfinite(PnE) && PnE <= PiE + 1e-4 * aE * slopeE) { okE = 1; break; }
                if (isfinite(PnE) && fabs(PnE - PiE) <= 1e-12 * fabs(PiE) && eE < errE) { okE = 1; break; }
                aE *= 0.5;
            }
            if (!okE) {
                memcpy(u, u0, 3 * N * sizeof(double));
                eval_state();
                n_reject++;
                clp = (clp < 0) ? 1e-3 : fmin(1.0, clp * 10);
                if (++nfail > 6) {                         /* hand over to the force solver */
                    if (nsup > nb) {
                        int r2 = 0;
                        force_finish = 1;
                        it += solve(lam, runaway_ctl, &err, &r2);
                        force_finish = 0;
                        if (r2) *runaway = 1;
                        n_force_finish++;
                        break;
                    }
                    direct = 1; clp_d = -1.0; nfail = 0; force_free = 1;
                }
                continue;
            }
            if (aE == 1.0) clp = -1.0;
            err = gmax_free(); Pi = energy_acc;
            double eEn = 0;
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0 && fabs(gE[k]) > eEn) eEn = fabs(gE[k]);
            if (verbose) printf("  etn %d |dPi| %.3e |P_in| %.3e a %.3g dm %.3g clip %.0e negc %d nsep %d\n", it, eEn, err, aE, dmE, clp, negc, count_sep());
            if (runaway_ctl && count_sep() - nsep0 > (nsup == nb ? maxnew : 4 * maxnew)) {
                if (cap_relax && nsup > nb) {             /* drv_ghu16: decide on the force equilibrium (see header) */
                    int r2 = 0;
                    force_finish = 1;
                    it += solve(lam, 0, &err, &r2);
                    force_finish = 0;
                    n_force_finish++; n_cap_relaxed++;
                    if (count_sep() - nsep0 > maxnew) *runaway = 1;
                    break;
                }
                *runaway = 1; it++; break;
            }
            if (eEn < tol || (++etn_its > 400 && eEn < 1e-4)) {
                if (nsup > nb) {                          /* ghost model: force equilibrium by the drv_ghu solver from here */
                    int r2 = 0;
                    force_finish = 1;
                    it += solve(lam, runaway_ctl, &err, &r2);
                    force_finish = 0;
                    if (r2) *runaway = 1;
                    n_force_finish++;
                    break;
                }
                direct = 1; clp_d = -1.0; etn_its = 0; nsep_base_force = count_sep(); force_free = 1;
            }
            continue;
        } else {
        clip_on = clp > 0; clipf = clp;
        long drop = assemble();
        if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
        bj_setup();
        for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) g[fmap[k]] = fint[k];
        t_asm += omp_get_wtime() - ta;
        double eta = fmin(0.1, sqrt(err)); if (eta < 1e-3) eta = 1e-3;
        double tc = omp_get_wtime();
        tn_pcg(g, du, eta, 2000, &negc);
        t_fact += omp_get_wtime() - tc;
        n_newton++;
        if (clip_on) n_relax++;
        if (tn_mode == 3 && !negc && !clip_on) {          /* convex here: exact Newton trial, PCG step kept as fallback */
            double *dn = malloc(nf * 8);
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) rhs[fmap[k]] = -fint[k];
            int perr = psolve(dn);
            if (!perr && fdot(g, dn) < 0) {
                double dmn = 0;
                for (int r = 0; r < nf; r++) if (fabs(dn[r]) > dmn) dmn = fabs(dn[r]);
                if (dmn <= 0.5) {
                    int nppb = count_pp(), nsb = count_sep();
                    memcpy(u0, u, 3 * N * sizeof(double));
                    for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + dn[fmap[k]];
                    eval_state();
                    double ent = gmax_free();
                    if (isfinite(ent) && ent <= 0.5 * err && count_pp() <= nppb && count_sep() <= nsb) {
                        n_exact_in_tn++;
                        err = ent; Pi = energy_acc; clp = -1.0;
                        free(dn);
                        if (verbose) printf("  tn-exact %d err %.3e\n", it, err);
                        if (runaway_ctl && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
                        continue;
                    }
                    memcpy(u, u0, 3 * N * sizeof(double));
                    eval_state();
                }
            }
            free(dn);
        }
        }
        double slope = fdot(g, du);
        if (!(slope < 0) && was_direct && force_free) slope = -1e-300;   /* force phase: keep the Newton direction, accept on the residual */
        else if (!(slope < 0)) { bj_apply(g, du); for (int r = 0; r < nf; r++) du[r] = -du[r]; slope = fdot(g, du); }
        double dm = 0;
        for (int r = 0; r < nf; r++) if (fabs(du[r]) > dm) dm = fabs(du[r]);
        merit_base();
        Pi = energy_acc;
        double a = (dm > 0.5) ? 0.5 / dm : 1.0, en = err, Pn = Pi;
        memcpy(u0, u, 3 * N * sizeof(double));
        int ok = 0;
        for (int ls = 0; ls < 40; ls++) {
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + a * du[fmap[k]];
            eval_state();
            Pn = merit(); en = gmax_free();
            if (isfinite(en) && Pn <= Pi + 1e-4 * a * slope) { ok = 1; break; }
            if (isfinite(en) && fabs(Pn - Pi) <= 1e-12 * fabs(Pi) && en < err) { ok = 1; break; }
            if (isfinite(en) && nsup > nb && en < 0.5 * err) { ok = 1; break; }      /* ghost models: residual acceptance */
            a *= 0.5;
        }
        if (was_direct && (tn_mode == 5 || tn_mode == 6)) {
            if ((!ok || count_sep() > nsep_base) && (tn_mode == 5 || (n_sw_solve < 30 && !force_free))) {
                memcpy(u, u0, 3 * N * sizeof(double));
                eval_state();
                direct = 0; n_switch++; n_sw_solve++; mu_f = flowmu0; reuse_left = 0; reuse_used = 0; clp = -1.0; nfail = 0;
                continue;
            }
            if (!ok) {                                    /* ping-pong guard reached: plain failure handling */
                memcpy(u, u0, 3 * N * sizeof(double));
                eval_state();
                n_reject++;
                clp_d = (clp_d < 0) ? 1e-3 : fmin(1.0, clp_d * 10);
                if (++nfail > 6) break;
                continue;
            }
            if (clp_d < 0 && en > 0.5 * err) clp_d = 1e-3;        /* slow exact step: PD-clipped tangent next */
            else if (clp_d > 0 && a >= 1.0) clp_d = -1.0;        /* full clipped step: exact again */
            Pi = Pn; err = en;
            if (verbose) printf("  nt %d err %.3e a %.3g dm %.3g clip %.0e npp %d\n", it, err, a, dm, clp_d, count_pp());
            if (runaway_ctl && (tn_mode != 6 || nsup == nb) && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
            continue;
        }
        if (was_direct && (!ok || a < 1.0 || en > 0.5 * err || count_sep() > (tn_mode == 4 ? nsep_base : nsep_start) || (pprule && count_pp() > npp_base))) {
            memcpy(u, u0, 3 * N * sizeof(double));                   /* hybrid: the exact step was only a trial */
            eval_state();
            direct = 0; n_switch++;
            continue;
        }
        if (!ok) {
            memcpy(u, u0, 3 * N * sizeof(double));
            eval_state();
            n_reject++;
            clp = (clp < 0) ? 1e-3 : fmin(1.0, clp * 10);
            if (++nfail > 6) break;
            continue;
        }
        if (a == 1.0) clp = -1.0;
        Pi = Pn; err = en;
        if (verbose) printf("  tn %d err %.3e Pi %.10e a %.3g dm %.3g clip %.0e negc %d nsep %d\n", it, err, Pi, a, dm, clp, negc, count_sep());
        if (runaway_ctl && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
    }
    clip_on = 0;
    /* ghost models (energy-guided mode): the runaway check on the converged force equilibrium only */
    if (tn_mode == 6 && nsup > nb && runaway_ctl && count_sep() - nsep0 > maxnew) *runaway = 1;
    free(g); free(du); free(u0);
    *err_out = err;
    return it;
}

static int solve(double lam, int runaway_ctl, double *err_out, int *runaway)
{
    if (tn_mode && !force_finish) return solve_tn(lam, runaway_ctl, err_out, runaway);
    for (int64_t k = 0; k < 3 * N; k++) if (fixd[k]) u[k] = lam * ubc[k];
    eval_state();
    double err = gmax_free(), Pi = energy_acc, clp = -1.0, mu = 1.0;   /* clp < 0: exact tangent */
    int nsep0 = runaway_ctl ? count_sep() : 0, it, pt_left = 0;
    *runaway = 0;
    double *du = malloc(nf * sizeof(double)), *u0 = malloc(3 * N * sizeof(double));
    for (it = 0; it < maxit && err > tol; it++) {
        double ta = omp_get_wtime();
        if (pt_left > 0) {                               /* pseudo-transient step */
            clip_on = 1; clipf = 1e-3;
            long drop = assemble();
            if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
            for (int r = 0; r < nf; r++) va[dpos[r]] += mu * (dabs_[r] > 0 ? dabs_[r] : 1.0);
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) rhs[fmap[k]] = -fint[k];
            t_asm += omp_get_wtime() - ta;
            int perr = psolve(du);
            n_newton++; n_relax++; pt_left--;
            if (perr) { mu *= 10; continue; }
            double dm = 0;
            for (int r = 0; r < nf; r++) if (fabs(du[r]) > dm) dm = fabs(du[r]);
            double a = (dm > 0.5 * lmin) ? 0.5 * lmin / dm : 1.0;
            memcpy(u0, u, 3 * N * sizeof(double));
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + a * du[fmap[k]];
            eval_state();
            double en = gmax_free();
            if (!isfinite(en)) { memcpy(u, u0, 3 * N * sizeof(double)); eval_state(); mu *= 10; n_reject++; continue; }
            double q = en / err;
            mu *= (q < 0.2 ? 0.2 : (q > 5 ? 5 : q));
            if (mu < 1e-4) mu = 1e-4;
            err = en; Pi = energy_acc;
            if (verbose) {
                int64_t km = 0; double fm = 0;
                for (int64_t k = 0; k < 3 * N; k++) if (!fixd[k] && fabs(fint[k]) > fm) fm = fabs(fint[k]), km = k;
                int ip = (int)(km / 3), nal = 0, ngh = 0, nsepb = 0, nsupof = 0;
                for (int k = optr[ip]; k < optr[ip + 1]; k++) {
                    int b = olist[k];
                    if (!alive[b]) continue;
                    nal++; ngh += flag[b] & 1; nsepb += coh[b] && xb[b] >= 3.8897 * lb(b);
                }
                if (verbose > 1) for (int64_t q = 0; q < nsup; q++) nsupof += sidx[q] == ip;
                printf("  pt %d err %.3e Pi %.10e a %.3g dm %.3g mu %.2e nsep %d t_fact %.0f | max at particle %d (%.2f, %.2f) dof %d: "
                       "bonds %d (ghost %d, separated %d), support of %d\n", it, err, Pi, a, dm, mu, count_sep(), t_fact, ip, X[3 * ip],
                       X[3 * ip + 1], (int)(km % 3), nal, ngh, nsepb, nsupof);
            }
            if (runaway_ctl && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
            continue;
        }
        clip_on = clp > 0;
        clipf = clp;
        long drop = assemble();
        if (drop) { printf("ERROR off-pattern entries %ld\n", drop); exit(5); }
        for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) rhs[fmap[k]] = -fint[k];
        t_asm += omp_get_wtime() - ta;
        int perr = psolve(du);
        n_newton++;
        if (clip_on) n_relax++;
        double slope = 0;
        for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) slope += fint[k] * du[fmap[k]];
        if (perr || !(slope < 0)) {                      /* not a descent direction: Jacobi-scaled force */
            slope = 0;
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) {
                int r = fmap[k];
                du[r] = -fint[k] / (dabs_[r] > 0 ? dabs_[r] : 1.0);
                slope += fint[k] * du[r];
            }
        }
        double dm = 0;
        for (int r = 0; r < nf; r++) if (fabs(du[r]) > dm) dm = fabs(du[r]);
        merit_base();                                    /* E* at u0 = Pi(u0) */
        Pi = energy_acc;
        double a = (dm > 0.5) ? 0.5 / dm : 1.0, en = err, Pn = Pi;
        memcpy(u0, u, 3 * N * sizeof(double));
        int ok = 0;
        for (int ls = 0; ls < 40; ls++) {
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + a * du[fmap[k]];
            eval_state();
            Pn = merit(); en = gmax_free();
            if (isfinite(en) && Pn <= Pi + 1e-4 * a * slope) { ok = 1; break; }
            if (isfinite(en) && en < 0.5 * err) { ok = 1; break; }
            a *= 0.5;
            if (a < 1e-3) break;
        }
        if (ok && a == 1.0 && en > 0.5 * err && dm < 0.5) {
            /* expanding line search along a slowly converging direction (negative-curvature region, e.g. a running crack;
               drv_px's Steihaug-CG moves along such a direction up to the 0.5 cap): double the step while the energy keeps
               decreasing (Armijo), up to max |a d| = 0.5 */
            double abest = 1.0, Pbest = Pn;
            for (double at = 2.0; at * dm <= 0.5 + 1e-12; at *= 2.0) {
                for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + at * du[fmap[k]];
                eval_state();
                double Pt = merit();
                if (!isfinite(gmax_free()) || !(Pt < Pbest) || Pt > Pi + 1e-4 * at * slope) break;
                abest = at; Pbest = Pt;
            }
            for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) u[k] = u0[k] + abest * du[fmap[k]];
            eval_state();
            Pn = merit(); en = gmax_free(); a = abest;
        }
        if (!ok) {                                       /* line search failed or stalled: pseudo-transient steps */
            memcpy(u, u0, 3 * N * sizeof(double));
            eval_state();
            n_reject++;
            clp = (clp < 0) ? 1e-3 : fmin(1.0, clp * 10);
            pt_left = 5;
            continue;
        }
        /* exact tangent only while it converges (residual at least halved); a slow exact step means negative curvature
           (the direct solve heads for the saddle, where Steihaug-CG in drv_px would follow the negative curvature):
           switch to the PD-clipped tangent; back to exact after a full clipped step (as drv_px) */
        if (clp < 0 && en > 0.5 * err) clp = 1e-3;
        else if (clp > 0 && a >= 1.0) clp = -1.0;
        Pi = Pn; err = en;
        if (verbose) printf("  it %d err %.3e Pi %.10e a %.3g dm %.3g clip %.0e slope %.3e nsep %d t_fact %.0f\n", it, err, Pi, a, dm, clp,
                            slope, count_sep(), t_fact);
        if (runaway_ctl && count_sep() - nsep0 > maxnew) { *runaway = 1; it++; break; }
    }
    clip_on = 0;
    free(du); free(u0);
    *err_out = err;
    return it;
}

/* ------------------------------------------------------------------ main */
/* ------------------------------------------------------------------ K field (runs_px/drv_px.c kmode, transcribed) */
static int kmode = 0;
static double KIG = 0, kxc = 0, kyc = 0;
static double complex kp[3], kA[9], kq[3];
static double *pxm_, *pym_, *pzm_;                 /* per pair id: reference midpoint */
static int *slist_, *par_k;

static void load_kf(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    double a0f, y0f, v[30];
    if (fscanf(f, "%lf %lf %lf", &KIG, &a0f, &y0f) != 3) { fprintf(stderr, "bad kf\n"); exit(2); }
    for (int k = 0; k < 30; k++) if (fscanf(f, "%lf", &v[k]) != 1) { fprintf(stderr, "bad kf\n"); exit(2); }
    fclose(f);
    for (int k = 0; k < 15; k++) {
        double complex z = v[2 * k] + v[2 * k + 1] * I;
        if (k < 3) kp[k] = z; else if (k < 12) kA[k - 3] = z; else kq[k - 12] = z;
    }
    kmode = 1; kxc = a0c; kyc = y0c;
}

/* unit-K (1 GPa sqrt h) anisotropic near-tip displacement at (dx, dy) from the tip, crack along -x (drv_px kdisp) */
static void kdisp(double dx, double dy, double out[3])
{
    double r = hypot(dx, dy), th = atan2(dy, dx), c = cos(th), s = sin(th), f = sqrt(2 * r / 3.14159265358979323846);
    double complex w[3];
    for (int a = 0; a < 3; a++) w[a] = csqrt(c + kp[a] * s) * kq[a];
    for (int i = 0; i < 3; i++) out[i] = f * creal(kA[3 * i] * w[0] + kA[3 * i + 1] * w[1] + kA[3 * i + 2] * w[2]);
}

static void set_kbc(void)
{
    for (int64_t i = 0; i < N; i++) {
        if (!fixd[3 * i] && !fixd[3 * i + 1] && !fixd[3 * i + 2]) continue;
        double w[3];
        kdisp(X[3 * i] - kxc, X[3 * i + 1] - kyc, w);
        for (int a = 0; a < 3; a++) ubc[3 * i + a] = KIG * w[a];
    }
}

static int ufind(int a) { while (par_k[a] != a) { par_k[a] = par_k[par_k[a]]; a = par_k[a]; } return a; }
/* clusters of separated pairs (single linkage 3 h, z periodic); cluster 0 = the one containing a pair with x < a0 + 1
   and |y - y0| < 1 (connected to the pre-crack); main tip = max x of cluster 0 (drv_px clusters, LINK 3.0) */
static int clusters(double *tx, double *ty, int *nmain)
{
    const double LINK = 3.0;
    int ns = 0;
    for (int p = 0; p < npid; p++) if (sepf[p]) slist_[ns++] = p;
    for (int a = 0; a < ns; a++) par_k[a] = a;
    for (int a = 0; a < ns; a++) {
        int qa = slist_[a];
        for (int b = a + 1; b < ns; b++) {
            int qb = slist_[b];
            double dx = pxm_[qa] - pxm_[qb];
            if (fabs(dx) > LINK) continue;
            double dy = pym_[qa] - pym_[qb];
            if (fabs(dy) > LINK) continue;
            double dz = pzm_[qa] - pzm_[qb]; dz -= Lz * nearbyint(dz / Lz);
            if (dx * dx + dy * dy + dz * dz < LINK * LINK) { int ra = ufind(a), rb = ufind(b); if (ra != rb) par_k[ra] = rb; }
        }
    }
    int root = -1;
    for (int a = 0; a < ns; a++) if (pxm_[slist_[a]] < a0c + 1.0 && fabs(pym_[slist_[a]] - y0c) < 1.0) { root = ufind(a); break; }
    *tx = a0c, *ty = y0c, *nmain = 0;
    int nroots = 0;
    for (int a = 0; a < ns; a++) {
        int r = ufind(a);
        if (r == a) nroots++;
        if (r == root) { (*nmain)++; if (pxm_[slist_[a]] > *tx) *tx = pxm_[slist_[a]], *ty = pym_[slist_[a]]; }
    }
    return nroots;
}


/* Private study diagnostic/stopping only. All equilibrium and cleavage code unchanged.
   Count physical h-wide z bins containing a pre-crack-connected separated-pair
   midpoint at signed distance >=2h inside grain B. This is a discrete front-coverage
   measure, not an experimental complete breakthrough criterion. */
static double mixed_front_coverage(void)
{
    const char *env = getenv("GH_MIXED_T");
    if (!env) return -1;
    double thick = atof(env), normal[3] = {1,0,0};
    const char *ne = getenv("GH_MIXED_NORMAL");
    if (ne) sscanf(ne,"%lf,%lf,%lf",normal,normal+1,normal+2);
    int bins = (int)ceil(thick), ns = 0, root = -1;
    double tx,ty; int nm; clusters(&tx,&ty,&nm);
    for (int p=0;p<npid;p++) if(sepf[p]) ns++;
    for(int a=0;a<ns;a++) if(pxm_[slist_[a]]<a0c+1 && fabs(pym_[slist_[a]]-y0c)<1) {root=ufind(a);break;}
    double *advance=malloc(bins*sizeof(double));for(int a=0;a<bins;a++)advance[a]=-1e30;
    for(int a=0;a<ns;a++) if(ufind(a)==root) {
        int p=slist_[a],k=(int)floor(pzm_[p]);if(k<0||k>=bins)continue;
        double d=normal[0]*(pxm_[p]-16.0)+normal[1]*(pym_[p]-y0c)+normal[2]*(pzm_[p]-.5*thick);
        if(d>advance[k])advance[k]=d;
    }
    int reached=0;double low=1e30,high=-1e30;
    for(int k=0;k<bins;k++){if(advance[k]>=(getenv("GH_FRONT_ADVANCE")?atof(getenv("GH_FRONT_ADVANCE")):2.0))reached++;if(advance[k]<low)low=advance[k];if(advance[k]>high)high=advance[k];}
    free(advance);double fraction=(double)reached/bins;
    printf("MIXED_FRONT event=%ld fraction=%.8f bins=%d/%d minimum=%.8g maximum=%.8g\n",pc7_nev,fraction,reached,bins,low,high);
    return fraction;
}

static void affine_guess(double lam)
{
    if (kmode) {                                      /* K mode: the K field everywhere (drv_px) */
        for (int64_t i = 0; i < N; i++) {
            double w[3];
            kdisp(X[3 * i] - kxc, X[3 * i + 1] - kyc, w);
            for (int a = 0; a < 3; a++) u[3 * i + a] = lam * KIG * w[a];
        }
        return;
    }
    for (int64_t i = 0; i < N; i++) {
        double uy = lam * (X[3 * i + 1] - y0c) / (Hd - 2.4);
        uy = fmax(-0.5 * lam, fmin(0.5 * lam, uy));
        for (int a = 0; a < 3; a++) u[3 * i + a] = fixd[3 * i + a] ? lam * ubc[3 * i + a] : (a == 1 ? uy : 0.0);
    }
}

static unsigned long long rs = 88172645463325252ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0 * 2 - 1; }

static int check(const char *prefix, double lam)
{
    /* (1) linear limit: P_in(eps v) / eps at u = 0 for a deterministic v (Python compares with ghost3d's linear K v);
       (2) Jacobian vs central differences of P_in at a deformed state */
    char fn[1024];
    double *v = malloc(3 * N * 8), *f1 = malloc(3 * N * 8), *f2 = malloc(3 * N * 8), *Jv = NULL;
    for (int64_t i = 0; i < N; i++)
        for (int a = 0; a < 3; a++) v[3 * i + a] = sin(0.37 * X[3 * i] + 0.53 * X[3 * i + 1] + 1.1 * a) * cos(0.29 * X[3 * i + 1] - 0.7 * a);
    double eps = 1e-7;
    for (int64_t k = 0; k < 3 * N; k++) u[k] = eps * v[k];
    eval_state(); memcpy(f1, fint, 3 * N * 8);
    for (int64_t k = 0; k < 3 * N; k++) u[k] = -eps * v[k];
    eval_state();
    snprintf(fn, sizeof fn, "%s_lin.bin", prefix);
    FILE *fo = fopen(fn, "wb");
    for (int64_t k = 0; k < 3 * N; k++) { double d = (f1[k] - fint[k]) / (2 * eps); fwrite(&d, 8, 1, fo); }
    fwrite(v, 8, 3 * N, fo);
    fclose(fo);
    /* deformed state */
    affine_guess(lam);
    for (int64_t k = 0; k < 3 * N; k++) if (!fixd[k]) u[k] += 0.02 * urand();
    eval_state();
    double *ub = malloc(3 * N * 8); memcpy(ub, u, 3 * N * 8);
    assemble();
    for (int64_t k = 0; k < 3 * N; k++) v[k] = fixd[k] ? 0.0 : urand();
    double *vf = malloc(nf * 8), *Jvf = calloc(nf, 8);
    for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) vf[fmap[k]] = v[k];
    for (int r = 0; r < nf; r++) { double s = 0; for (MKL_INT q = ia[r]; q < ia[r + 1]; q++) s += va[q] * vf[ja[q]]; Jvf[r] = s; }
    /* subtract the kg regularisation (not part of P_in) */
    for (int r = 0; r < nf; r++) Jvf[r] -= kg * vf[r];
    double h = getenv("GH_FDH") ? atof(getenv("GH_FDH")) : 1e-6;
    for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] + h * v[k];
    eval_state(); memcpy(f1, fint, 3 * N * 8);
    for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] - h * v[k];
    eval_state(); memcpy(f2, fint, 3 * N * 8);
    double nfd = 0, ndiff = 0;
    for (int64_t k = 0; k < 3 * N; k++) {
        if (fmap[k] < 0) continue;
        double fd = (f1[k] - f2[k]) / (2 * h);
        nfd += fd * fd; ndiff += (fd - Jvf[fmap[k]]) * (fd - Jvf[fmap[k]]);
    }
    int nsepar = 0, npos = 0;
    for (int64_t b = 0; b < nb; b++) { npos += alive[b] && xb[b] > 0; nsepar += alive[b] && coh[b] && xb[b] > lb(b); }
    printf("RESULT check: Jacobian vs central difference at lam %.3f + 0.02 random: |J v - FD| / |FD| = %.3e "
           "(bonds in tension %d, beyond the UBER peak %d)\n", lam, sqrt(ndiff / nfd), npos, nsepar);
    (void)Jv;
    return 0;
}

/* drv_ghu17 checkpoint: magic, sizes, load state, step bookkeeping, u, evstep, stop (trailer) */
static void ckpt_write(const char *prefix, double lam, double step, int stepc, int first_sep, int refined, int nlive_, int stop_,
                       const int *evstep)
{
    char fn[1024], ft[1024], fb[1024];
    snprintf(fn, sizeof fn, "%s_ckpt.bin", prefix);
    snprintf(ft, sizeof ft, "%s_ckpt.tmp", prefix);
    snprintf(fb, sizeof fb, "%s_ckpt.bak", prefix);
    FILE *f = fopen(ft, "wb");
    if (!f) { printf("WARNING cannot write %s\n", ft); return; }
    const char magic[8] = "GHCK17\0";
    int64_t n64 = N; int np = npid;
    int iv[5] = {stepc, first_sep, refined, nlive_, cap_relax};
    double dv[4] = {lam, step, kxc, kyc};
    int ok = fwrite(magic, 1, 8, f) == 8 && fwrite(&n64, 8, 1, f) == 1 && fwrite(&np, 4, 1, f) == 1 &&
             fwrite(iv, 4, 5, f) == 5 && fwrite(dv, 8, 4, f) == 4 &&
             fwrite(u, 8, 3 * N, f) == (size_t)(3 * N) && fwrite(evstep, 4, npid, f) == (size_t)npid &&
             fwrite(&stop_, 4, 1, f) == 1;
    ok = (fflush(f) == 0) && ok;
    ok = (fclose(f) == 0) && ok;
    if (!ok) { printf("WARNING checkpoint write failed, keeping the previous one\n"); remove(ft); return; }
    remove(fb); rename(fn, fb);                       /* Windows rename needs an absent target; the old one survives as .bak */
    if (rename(ft, fn) != 0) printf("WARNING cannot rename %s (the checkpoint is in %s)\n", ft, ft);
}

/* returns 1 and the state from the newest readable of .bin / .tmp / .bak; 0 if none exists */
static int ckpt_read(const char *prefix, double *lam, double *step, int *stepc, int *first_sep, int *refined, int *nlive_, int *stop_,
                     int *evstep)
{
    const char *ext[3] = {"bin", "tmp", "bak"};
    for (int k = 0; k < 3; k++) {
        char fn[1024];
        snprintf(fn, sizeof fn, "%s_ckpt.%s", prefix, ext[k]);
        FILE *f = fopen(fn, "rb");
        if (!f) continue;
        char magic[8]; int64_t n64; int np, iv[5]; double dv[4];
        int ok = fread(magic, 1, 8, f) == 8 && strncmp(magic, "GHCK17", 6) == 0 && fread(&n64, 8, 1, f) == 1 &&
                 fread(&np, 4, 1, f) == 1 && n64 == N && np == npid && fread(iv, 4, 5, f) == 5 && fread(dv, 8, 4, f) == 4 &&
                 fread(u, 8, 3 * N, f) == (size_t)(3 * N) && fread(evstep, 4, npid, f) == (size_t)npid;
        if (ok && fread(stop_, 4, 1, f) != 1) *stop_ = 0;     /* first v17 checkpoints had no stop trailer */
        fclose(f);
        if (!ok) { fprintf(stderr, "unreadable checkpoint %s, trying the next\n", fn); continue; }
        *stepc = iv[0]; *first_sep = iv[1]; *refined = iv[2]; *nlive_ = iv[3]; cap_relax = iv[4];
        *lam = dv[0]; *step = dv[1]; kxc = dv[2]; kyc = dv[3];
        printf("checkpoint %s\n", fn);
        return 1;
    }
    return 0;
}

/* restart: drop rows of a hist / events file written after the checkpointed step, and a partial last line */
static void trim_log(const char *path, int stepc)
{
    char tmp[1100], line[8192];
    snprintf(tmp, sizeof tmp, "%s.trim", path);
    FILE *f = fopen(path, "r"), *g;
    if (!f) return;
    if (!(g = fopen(tmp, "w"))) { fclose(f); return; }
    while (fgets(line, sizeof line, f)) {
        size_t L = strlen(line);
        if (!L || line[L - 1] != '\n') break;
        if (line[0] != '#' && atoi(line) > stepc) continue;
        fputs(line, g);
    }
    fclose(f); fclose(g);
    remove(path); rename(tmp, path);
}

/* ================================================================== drv_ghu22: plmode 7 (fork cleavage.c, transcribed) */
static const double PC7_N0[13][3] = {
    {1, 0, 0}, {0, 0, 1}, {0, 1, 0},                                     /* {100} */
    {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1},                      /* {111} */
    {1, 0, 1}, {1, 0, -1}, {1, 1, 0}, {1, -1, 0}, {0, 1, 1}, {0, 1, -1}}; /* {110} */


/* Reduced global DCB closure. Delta is TOTAL opening of both arms, not the
   source plot's single-arm deflection. These beam dimensions are a declared
   common template, not recovered specimen14 dimensions. Local fields remain
   a LEFM submodel: this is not a monolithic full-carrier energy coupling. */
static int dcb_on=0, dcb_bins=0;
static double dcb_h=25e-6,dcb_a_start=0.0554,dcb_E=200e9,dcb_nu=.3;
static double dcb_b=.004,dcb_bn=.003,dcb_arm=.011089102375013404;
static double dcb_t=6.,dcb_delta=0.,dcb_a=0.,dcb_gamma=0.,dcb_Kunit=0.;
static double *dcb_front=NULL;
static double dcb_arrest_delta=0.;
static int dcb_arrest_done=0;
/* Optional staged surrogate: all defaults leave the existing solver unchanged. */
static int dcb_stage_on=0,dcb_stage_unloaded=0;
/* Private continuous-approach audit; feature-off path is unchanged. */
static int dcb_approach_on=0;
static double dcb_stage_a2=0.,dcb_stage_boundary=16.,dcb_stage_arrival=15.5,dcb_stage_postq=1.;
static double dcb_C(void) { return 8.*dcb_a*dcb_a*dcb_a/(dcb_E*dcb_b*dcb_arm*dcb_arm*dcb_arm); }
static double dcb_delta_at(double lam) { return dcb_C()*lam*dcb_Kunit/(dcb_gamma*dcb_a); }
static double dcb_lambda(void) { return dcb_gamma*dcb_a*dcb_delta/(dcb_C()*dcb_Kunit); }
static void dcb_init(void) {
    char *e;
    dcb_on=(e=getenv("GH_DCB")) && atoi(e);
    if(!dcb_on)return;
    if((e=getenv("GH_DCB_H")))dcb_h=atof(e);
    if((e=getenv("GH_DCB_A")))dcb_a_start=atof(e);
    if((e=getenv("GH_DCB_ARM")))dcb_arm=atof(e);
    if((e=getenv("GH_DCB_T")))dcb_t=atof(e);
    if((e=getenv("GH_DCB_APPROACH")))dcb_approach_on=atoi(e);
    if(dcb_approach_on && getenv("GH_DCB_STAGE_A2")) {fprintf(stderr,"Cannot combine continuous approach and staged jump\n");exit(17);}
    if((e=getenv("GH_DCB_STAGE_A2"))) {
        dcb_stage_on=1;dcb_stage_a2=atof(e);
        if((e=getenv("GH_DCB_STAGE_POSTQ")))dcb_stage_postq=atof(e);
        if(!(dcb_stage_a2>dcb_a_start+dcb_h*(dcb_stage_boundary-a0c)) || !(dcb_stage_postq>0.)) {
            fprintf(stderr,"Invalid staged compliance/threshold inputs\n");exit(16);
        }
    }
    if((e=getenv("GH_DCB_ARREST_DELTA"))) {
        dcb_arrest_delta=atof(e);
        if(!(dcb_arrest_delta>0.)) {fprintf(stderr,"Invalid common arrest opening\n");exit(13);}
    }
    if(!kmode || dcb_h<=0 || dcb_a_start<=0 || dcb_t<=0 || !getenv("GH_K_FIXED_Y")) {
        fprintf(stderr,"DCB pilot requires positive dimensions, K submodel and fixed mouth height\n");exit(12);
    }
    dcb_bins=(int)ceil(dcb_t);dcb_front=malloc(dcb_bins*sizeof(double));
    for(int k=0;k<dcb_bins;k++)dcb_front[k]=a0c;
    dcb_a=dcb_a_start;dcb_Kunit=1e9*sqrt(dcb_h);
    dcb_gamma=sqrt(12./((1.-dcb_nu*dcb_nu)*dcb_b*dcb_bn*pow(dcb_arm,3)));
    printf("DCB TOTAL-opening closure: a_start %.12g m h %.12g m arm %.12g m Kunit %.12g Pa.sqrt(m)\n",dcb_a_start,dcb_h,dcb_arm,dcb_Kunit);
}
static void dcb_update_front(void) {
    if(!dcb_on)return;
    double tx,ty;int nm;clusters(&tx,&ty,&nm);
    int ns=0,root=-1;
    for(int p=0;p<npid;p++)if(sepf[p])ns++;
    for(int j=0;j<ns;j++)if(pxm_[slist_[j]]<a0c+1. && fabs(pym_[slist_[j]]-y0c)<1.) {root=ufind(j);break;}
    if(root>=0)for(int j=0;j<ns;j++)if(ufind(j)==root) {
        int p=slist_[j];double z=pzm_[p];int k=(int)floor(z/dcb_t*dcb_bins);
        if(k<0 || k>=dcb_bins)continue;
        if(pxm_[p]>dcb_front[k])dcb_front[k]=pxm_[p];
    }
    double mean=0.;for(int k=0;k<dcb_bins;k++)mean+=dcb_front[k]/dcb_bins;
    dcb_a=dcb_a_start+dcb_h*(mean-a0c);
    if(dcb_stage_on && !dcb_stage_unloaded) {
        int near=0;for(int k=0;k<dcb_bins;k++)near+=dcb_front[k]>=dcb_stage_arrival;
        if(near>=0.8*dcb_bins) {
            double before=dcb_a,offset=dcb_stage_a2-dcb_a_start-dcb_h*(dcb_stage_boundary-a0c);
            dcb_a_start+=offset;dcb_a+=offset;dcb_stage_unloaded=1;
            printf("STAGED_UNLOAD event=%ld a_before=%.17g a_after=%.17g offset=%.17g Delta=%.17g near=%d/%d\n",pc7_nev,before,dcb_a,offset,dcb_delta,near,dcb_bins);fflush(stdout);
        }
    }
}

static void dcb_record_arrest(FILE *f,double r,double residual) {
    if(!f || dcb_arrest_done || !(r<1.))return;
    dcb_arrest_done=1;
    double P=dcb_delta/dcb_C(),K=dcb_gamma*dcb_a*P;
    fprintf(f,"%ld %.17g %.17g %.17g %.17g %.17g %.17g",pc7_nev,dcb_delta,P,K,dcb_a,r,residual);
    for(int k=0;k<dcb_bins;k++)fprintf(f," %.17g",dcb_front[k]);
    fprintf(f,"\n");fflush(f);
    printf("ARREST_STATE event=%ld Delta=%.12g P2=%.12g K2=%.12g a2=%.12g rmax=%.9g\n",pc7_nev,dcb_delta,P,K,dcb_a,r);fflush(stdout);
}

static void pc7_jacobi6(double A[6][6], double w[6], double V[6][6])
{
    for (int p = 0; p < 6; p++) for (int q = 0; q < 6; q++) V[p][q] = (p == q);
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0, dia = 0.0;
        for (int p = 0; p < 6; p++) { dia += A[p][p] * A[p][p]; for (int q = p + 1; q < 6; q++) off += A[p][q] * A[p][q]; }
        if (off <= 1e-32 * dia || off == 0.0) break;
        for (int p = 0; p < 5; p++)
            for (int q = p + 1; q < 6; q++) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-300) continue;
                double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < 6; k++) { double akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
                for (int k = 0; k < 6; k++) { double apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
                for (int k = 0; k < 6; k++) { double vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
            }
    }
    for (int p = 0; p < 6; p++) w[p] = A[p][p];
}

static void pc7_jacobi3(double A[3][3], double w[3], double V[3][3])
{
    for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) V[p][q] = (p == q);
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
        if (off < 1e-30) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-300) continue;
                double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
                for (int k = 0; k < 3; k++) { double akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - sn * akq, A[k][q] = sn * akp + c * akq; }
                for (int k = 0; k < 3; k++) { double apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - sn * aqk, A[q][k] = sn * apk + c * aqk; }
                for (int k = 0; k < 3; k++) { double vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - sn * vkq, V[k][q] = sn * vkp + c * vkq; }
            }
    }
    for (int p = 0; p < 3; p++) w[p] = A[p][p];
}

static void pc7_init(const char *frames)
{
    FILE *f = frames ? fopen(frames, "r") : NULL;
    if (!f) { fprintf(stderr, "GH_PC7: cannot open frames file %s\n", frames ? frames : "(GH_FRAMES unset)"); exit(2); }
    long nn = 0;
    int ncol = 0;
    if (fscanf(f, "%d %ld %d", &pc7_ngr, &nn, &ncol) != 3 || nn != N || pc7_ngr < 1 || pc7_ngr > 8 || ncol < 2 || ncol > 3) {
        fprintf(stderr, "GH_PC7: bad frames header (expected 'ngr N 2|3' from the current gh_frames.py)\n"); exit(2); }
    for (int g = 0; g < pc7_ngr; g++)
        for (int a = 0; a < 9; a++)
            if (fscanf(f, "%lf", &pc7_R[g][a]) != 1) { fprintf(stderr, "GH_PC7: bad frame %d\n", g); exit(2); }
    pc7_gid = malloc(N * sizeof(int)); pc7_ts = malloc(N * sizeof(double));
    int *prot_in = (ncol == 3) ? malloc(N * sizeof(int)) : NULL;   /* optional third column: protect flag (fork regression) */
    for (int64_t i = 0; i < N; i++) {
        if (fscanf(f, "%d %lf", &pc7_gid[i], &pc7_ts[i]) != 2 || pc7_gid[i] < 0 || pc7_gid[i] >= pc7_ngr || !(pc7_ts[i] > 0.5) ||
            (prot_in && fscanf(f, "%d", &prot_in[i]) != 1)) {
            fprintf(stderr, "GH_PC7: bad grain id / threshold scale %lld\n", (long long)i); exit(2); }
    }
    fclose(f);
    pc7_uref = calloc(3 * N, sizeof(double));
    /* ghost bonds as virtual pairs (owner, dominant exported support): foreign lists and reciprocal mates */
    pc7_dom = malloc(nb * sizeof(int)); pc7_mate = malloc(nb * sizeof(int)); pc7_fptr = calloc(N + 1, sizeof(int));
    int nghb = 0, nmate = 0;
    for (int64_t b = 0; b < nb; b++) {
        pc7_dom[b] = pc7_mate[b] = -1;
        if (!(flag[b] & 1)) continue;
        int64_t qb = sptr[b];
        for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) if (sw[q] > sw[qb]) qb = q;
        pc7_dom[b] = sidx[qb]; pc7_fptr[pc7_dom[b] + 1]++; nghb++;
    }
    for (int64_t i = 0; i < N; i++) pc7_fptr[i + 1] += pc7_fptr[i];
    pc7_flist = malloc((nghb ? nghb : 1) * sizeof(int));
    {
        int *fill = calloc(N, sizeof(int));
        for (int64_t b = 0; b < nb; b++) if (pc7_dom[b] >= 0) pc7_flist[pc7_fptr[pc7_dom[b]] + fill[pc7_dom[b]]++] = (int)b;
        free(fill);
    }
    for (int64_t b = 0; b < nb; b++) {
        if (pc7_dom[b] < 0) continue;
        int j = pc7_dom[b];                       /* mate: a ghost bond owned by j, dominated by own[b], pointing back */
        for (int o = optr[j]; o < optr[j + 1]; o++) {
            int b2 = olist[o];
            if (pc7_dom[b2] != own[b]) continue;
            if (bn[3 * b] * bn[3 * b2] + bn[3 * b + 1] * bn[3 * b2 + 1] + bn[3 * b + 2] * bn[3 * b2 + 2] < -0.99) { pc7_mate[b] = b2; nmate++; break; }
        }
    }
    printf("plmode 7: %d ghost bonds as virtual pairs (owner, dominant support), %d with a reciprocal mate\n", nghb, nmate);
    if (pc7_gcut == 2) {                          /* reverse candidate-support index: particle -> ghost bonds it supports */
        pc7_sp2 = calloc(N + 1, sizeof(int));
        for (int64_t b = 0; b < nb; b++) if (flag[b] & 1) for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) pc7_sp2[sidx[q] + 1]++;
        for (int64_t i = 0; i < N; i++) pc7_sp2[i + 1] += pc7_sp2[i];
        pc7_sl2 = malloc((pc7_sp2[N] ? pc7_sp2[N] : 1) * sizeof(int));
        int *fill2 = calloc(N, sizeof(int));
        for (int64_t b = 0; b < nb; b++)
            if (flag[b] & 1) for (int64_t q = sptr[b]; q < sptr[b + 1]; q++) { int j = sidx[q]; pc7_sl2[pc7_sp2[j] + fill2[j]++] = (int)b; }
        free(fill2);
        printf("plmode 7 GH_PC7_GCUT=2: half-space from own bonds only; a foreign ghost bond is cut when its owner-to-site segment "
               "crosses the failing particle's new crack surface (plane on the cut side at half the interplanar spacing, within %.3g h of "
               "the centre) and the particle is one of its candidate supports; no reciprocal mates (%d support links)\n", pc7_rp, pc7_sp2[N]);
    }
    double s3 = sqrt(3.0), s2 = sqrt(2.0);
    for (int k = 0; k < 13; k++) {
        double nn_ = (k < 3) ? 1.0 : (k < 7 ? s3 : s2);
        for (int a = 0; a < 3; a++) pc7_ncr[k][a] = PC7_N0[k][a] / nn_;
        pc7_thr[k] = (k < 3) ? pc7_e1 : (k < 7 ? (pc7_e3 > 0 ? pc7_e3 : pc7_e1) : pc7_e2);
        pc7_fam[k] = (k < 3) ? "100" : (k < 7 ? "111" : "110");
        double den=(pc7_C11-pc7_C12)*(pc7_C11+2.*pc7_C12);
        double s11=(pc7_C11+pc7_C12)/den,s12=-pc7_C12/den;
        const double *nn=pc7_ncr[k];
        double products=nn[0]*nn[0]*nn[1]*nn[1]+nn[0]*nn[0]*nn[2]*nn[2]+nn[1]*nn[1]*nn[2]*nn[2];
        double young=1./(s11-2.*(s11-s12-.5/pc7_C44)*products);
        pc7_sthr[k]=pc7_sigma100*young*s11*(pc7_thr[k]/pc7_e1);
        for (int g = 0; g < pc7_ngr; g++)       /* specimen frame: n_sp = R n_cr (fork pcInit) */
            for (int a = 0; a < 3; a++)
                pc7_nsp[g][k][a] = pc7_R[g][3 * a] * pc7_ncr[k][0] + pc7_R[g][3 * a + 1] * pc7_ncr[k][1] + pc7_R[g][3 * a + 2] * pc7_ncr[k][2];
    }
    pc7_prot = calloc(N, 1);
    int npr = 0;
    for (int64_t i = 0; i < N; i++) {           /* the export's protection band: distance < 5.5 h to any specimen edge */
        double x = X[3 * i], y = X[3 * i + 1];
        double dmin = fmin(fmin(x, Wd - x), fmin(y - (y0c - 0.5 * Hd), (y0c + 0.5 * Hd) - y));
        pc7_prot[i] = prot_in ? (prot_in[i] != 0) : (dmin < 5.5);
        npr += pc7_prot[i];
    }
    free(prot_in);
    pc7_pb = malloc(2 * (size_t)npid * sizeof(int));
    for (int p = 0; p < 2 * npid; p++) pc7_pb[p] = -1;
    for (int64_t b = 0; b < nb; b++) {
        int p = pairid[b];
        if (pc7_pb[2 * p] < 0) pc7_pb[2 * p] = (int)b;
        else if (pc7_pb[2 * p + 1] < 0) pc7_pb[2 * p + 1] = (int)b;
        else { fprintf(stderr, "GH_PC7: pair %d has more than two directed bonds\n", p); exit(2); }
    }
    printf("CLEAVAGE_CRITERION mode=%d sigma100_GPa=%.17g sigma110_GPa=%.17g C_GPa=%.9g,%.9g,%.9g\n",pc7_criterion,pc7_sthr[0],pc7_sthr[7],pc7_C11,pc7_C12,pc7_C44);
    cutf = calloc(npid, 1);
    pc7_ratio = calloc(N, sizeof(double)); pc7_plane = malloc(N * sizeof(int)); pc7_used = calloc(N, sizeof(int));
    pc7_fpl = malloc(N * sizeof(int));
    for (int64_t i = 0; i < N; i++) pc7_plane[i] = pc7_fpl[i] = -1;
    pc7_eb = calloc(nb, sizeof(double)); pc7_strn = calloc(6 * N, sizeof(double));
    pc7_nm = calloc(N, sizeof(int)); pc7_md = malloc(sizeof(double[3][3]) * N);
    for (int64_t b = 0; b < nb; b++) if (shl[b] == 0) { pc7_kmech = pc7_mechk * bkn[b]; break; }
    int nc = 0;
    for (int64_t b = 0; b < nb; b++) { nc += coh[b]; coh[b] = 0; }   /* plmode 7: elastic bonds, failure only by particle events */
    printf("plmode 7 (GH_PC7): %d grains, thresholds {100} %.10g {111} %.10g {110} %.10g, tie %.1e, rtol %.1e, protected "
           "particles %d, mechanism spring k %.6g, %d UBER bonds switched to the elastic law\n", pc7_ngr, pc7_thr[0], pc7_thr[3],
           pc7_thr[7], pc7_tie, pc7_rtol, npr, pc7_kmech, nc);
}

/* particle strain (pcParticleStrain) and ratio (pcRatio); also stores e_b of every owned bond */
static double pc7_particle(int64_t i, int *kk)
{
    double A[6][6] = {{0.0}}, rh[6] = {0.0};
    int nint = 0;
    for (int o = optr[i]; o < optr[i + 1]; o++) {
        int b = olist[o];
        double e = xb[b] / bd0[b];
        pc7_eb[b] = e;
        if (!alive[b]) continue;
        nint++;
        const double *n = bn + 3 * b;
        double P[6] = {n[0] * n[0], n[1] * n[1], n[2] * n[2], 2 * n[1] * n[2], 2 * n[0] * n[2], 2 * n[0] * n[1]};
        double w = pc7_w[shl[b]];
        for (int p = 0; p < 6; p++) { rh[p] += w * P[p] * e; for (int q = 0; q < 6; q++) A[p][q] += w * P[p] * P[q]; }
    }
    double ev[6], V[6][6], x[6] = {0.0}, emax = 0.0;
    pc7_jacobi6(A, ev, V);
    for (int k = 0; k < 6; k++) emax = fmax(emax, fabs(ev[k]));
    for (int k = 0; k < 6; k++) {
        if (ev[k] <= 1e-8 * emax || emax == 0.0) continue;
        double c = 0.0;
        for (int p = 0; p < 6; p++) c += V[p][k] * rh[p];
        c /= ev[k];
        for (int p = 0; p < 6; p++) x[p] += c * V[p][k];
    }
    for (int p = 0; p < 6; p++) pc7_strn[6 * i + p] = x[p];        /* e11 e22 e33 e23 e13 e12, specimen frame */
    *kk = -1;
    if (pc7_prot[i] || nint < 1) return 0.0;
    const double *R = pc7_R[pc7_gid[i]];
    double E[3][3] = {{x[0], x[5], x[4]}, {x[5], x[1], x[3]}, {x[4], x[3], x[2]}}, C[3][3];
    for (int a = 0; a < 3; a++)
        for (int c2 = 0; c2 < 3; c2++) {
            C[a][c2] = 0.0;
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) C[a][c2] += R[3 * p + a] * E[p][q] * R[3 * q + c2];
        }
    double ec[6] = {C[0][0], C[1][1], C[2][2], C[1][2], C[0][2], C[0][1]}, best = -1e300;
    if(pc7_criterion==1) {
        double trace=ec[0]+ec[1]+ec[2];
        for(int a=0;a<3;a++)ec[a]=(pc7_C11-pc7_C12)*ec[a]+pc7_C12*trace;
        for(int a=3;a<6;a++)ec[a]*=2.*pc7_C44;
    }
    for (int k = 0; k < 13; k++) {
        if (pc7_used[i] & (1 << k)) continue;
        const double *n = pc7_ncr[k];
        double t = n[0] * n[0] * ec[0] + n[1] * n[1] * ec[1] + n[2] * n[2] * ec[2] +
                   2.0 * (n[1] * n[2] * ec[3] + n[0] * n[2] * ec[4] + n[0] * n[1] * ec[5]);
        double r = t / (pc7_criterion==1 ? pc7_sthr[k] : pc7_thr[k]);
        if (r > best) best = r, *kk = k;
    }
    if (*kk < 0 || best <= 0.0) return 0.0;
    return best / pc7_ts[i];                      /* fork pcRatio: divided by the particle's threshold scale */
}

static void pc7_eval(void)                        /* pcEvaluate (brittle: particles only) */
{
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int64_t i = 0; i < N; i++) { int k; pc7_ratio[i] = pc7_particle(i, &k); pc7_plane[i] = k; }
    pc7_rmax = 0.0, pc7_arg = -1;
    for (int64_t i = 0; i < N; i++) if (pc7_ratio[i] > pc7_rmax) pc7_rmax = pc7_ratio[i], pc7_arg = (int)i;
}

/* GH_PC7_SIDE=2: side of the existing crack surface near particle i, seen along the plane normal n: +1 / -1, or 0 when there is
   no dead bond within pc7_sideR or the evidence is split (|sum w d| <= 0.2 sum w |d|).  Dead bond = alive 0 (pre-cut or cut);
   its midpoint X_j - d0 n_b / 2 (z minimum image); owners searched: i, its ordinary neighbours, its ghost bonds' supports. */
static int pc7_side_cont(int64_t i, const double *n)
{
    int cand[512], nc = 0;
    cand[nc++] = (int)i;
    for (int o = optr[i]; o < optr[i + 1]; o++) {
        int b = olist[o];
        if (flag[b] & 1) {
            for (int64_t q = sptr[b]; q < sptr[b + 1] && nc < 512; q++) cand[nc++] = sidx[q];
        } else {
            int p = pairid[b];
            for (int t = 0; t < 2; t++) { int bb = pc7_pb[2 * p + t]; if (bb >= 0 && bb != b && nc < 512) cand[nc++] = own[bb]; }
        }
    }
    double sw_ = 0.0, sa = 0.0;
    for (int c = 0; c < nc; c++) {
        int j = cand[c], dup = 0;
        for (int c2 = 0; c2 < c; c2++) if (cand[c2] == j) { dup = 1; break; }
        if (dup) continue;
        for (int o = optr[j]; o < optr[j + 1]; o++) {
            int b = olist[o];
            if (alive[b]) continue;
            double m[3];
            for (int a = 0; a < 3; a++) m[a] = X[3 * j + a] - 0.5 * bd0[b] * bn[3 * b + a] - X[3 * i + a];
            m[2] -= Lz * round(m[2] / Lz);
            double dist = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            if (dist > pc7_sideR) continue;
            double d = m[0] * n[0] + m[1] * n[1] + m[2] * n[2], w = 1.0 - dist / pc7_sideR;
            sw_ += w * d; sa += w * fabs(d);
        }
    }
    if (sa > 0.0 && fabs(sw_) > 0.2 * sa) return sw_ > 0.0 ? 1 : -1;
    return 0;
}

/* pcHalfSpace (side 0): alive owned bonds of i not in a protected pair, c = -(n_b . n_plane); returns the count, *side +1/-1 */
static int pc7_halfspace(int64_t i, int k, int *list, int *side)
{
    int jp[64], jm[64], np_ = 0, nm_ = 0;
    double sp = 0.0, sm = 0.0;
    const double *n = pc7_nsp[pc7_gid[i]][k];
    for (int o = optr[i]; o < optr[i + 1]; o++) {
        int b = olist[o];
        if (!alive[b] || (flag[b] & 2) || pc7_prot[i]) continue;
        const double *nb_ = bn + 3 * b;
        double c = -(nb_[0] * n[0] + nb_[1] * n[1] + nb_[2] * n[2]);
        if (c > 1e-6) { if (np_ < 64) jp[np_++] = b; sp += pc7_eb[b] * c * c; }
        else if (c < -1e-6) { if (nm_ < 64) jm[nm_++] = b; sm += pc7_eb[b] * c * c; }
    }
    int plus = sp >= sm;                          /* the side is chosen from i's own bonds, as in the fork */
    if (pc7_siderule == 2) {                      /* GH_PC7_SIDE=2: continue the existing crack surface when it is clear */
        int sd = pc7_side_cont(i, n);
        if (sd) { pc7_nside_cont++; if ((sd > 0) != plus) pc7_nside_over++; plus = sd > 0; }
    }
    /* the other half of i's boundary links: foreign ghost bonds whose dominant support is i (seen from i the bond points along
       -n_b, so c = +(n_b . n_plane)); those on the chosen side are cut too, like the fork's second copy of a pair */
    for (int o = pc7_fptr[i]; o < pc7_fptr[i + 1] && pc7_gcut != 2; o++) {
        int b = pc7_flist[o];
        if (!alive[b] || (flag[b] & 2) || pc7_prot[i]) continue;
        if (pc7_mate[b] >= 0 && own[pc7_mate[b]] == i) continue;     /* its mate is i's own bond: cut together with it */
        const double *nb_ = bn + 3 * b;
        double c = nb_[0] * n[0] + nb_[1] * n[1] + nb_[2] * n[2];
        if (plus && c > 1e-6 && np_ < 64) jp[np_++] = b;
        else if (!plus && c < -1e-6 && nm_ < 64) jm[nm_++] = b;
    }
    int cnt = plus ? np_ : nm_;
    for (int q = 0; q < cnt; q++) list[q] = plus ? jp[q] : jm[q];
    *side = plus ? 1 : -1;
    return cnt;
}

/* GH_PC7_GCUT=2: foreign ghost bonds crossing the new crack surface of particle i (plane k, cut side 'side').  The surface is the
   plane s n.(x - X_i) = Delta, Delta = half the smallest positive projection of i's own (reference) bond vectors on s n, i.e. half
   the interplanar spacing of i's lattice planes parallel to the cleavage plane -- where i's own cut bonds cross it.  A foreign
   ghost bond b (owner k != i, i among b's candidate supports, alive, not in a protected pair) is cut when its owner-to-site
   segment (site = X_k - d0 n_b, z minimum image) crosses that plane within pc7_rp of the centre (in-plane distance). */
static int pc7_foreign_geo(int64_t i, int k, int side, int *list, int maxn)
{
    if (!pc7_sp2) return 0;
    const double *ns = pc7_nsp[pc7_gid[i]][k];
    double pmin = 1e300;
    for (int o = optr[i]; o < optr[i + 1]; o++) {
        int b = olist[o];
        const double *nb_ = bn + 3 * b;
        double pr = -side * (nb_[0] * ns[0] + nb_[1] * ns[1] + nb_[2] * ns[2]) * bd0[b];
        if (pr > 1e-6 && pr < pmin) pmin = pr;
    }
    if (!(pmin < 1e299)) return 0;
    double del = 0.5 * pmin;
    int cnt = 0;
    for (int o = pc7_sp2[i]; o < pc7_sp2[i + 1]; o++) {
        int b = pc7_sl2[o], kk = own[b];
        if (kk == i || !alive[b] || (flag[b] & 2)) continue;
        double a[3], st[3];
        for (int c = 0; c < 3; c++) a[c] = X[3 * kk + c] - X[3 * i + c];
        a[2] -= Lz * round(a[2] / Lz);
        const double *nb_ = bn + 3 * b;
        for (int c = 0; c < 3; c++) st[c] = a[c] - bd0[b] * nb_[c];
        double hk = side * (a[0] * ns[0] + a[1] * ns[1] + a[2] * ns[2]) - del;
        double hs = side * (st[0] * ns[0] + st[1] * ns[1] + st[2] * ns[2]) - del;
        if (!(hk * hs < 0.0)) continue;
        double t = hk / (hk - hs), xc[3], pn = 0.0, d2 = 0.0;
        for (int c = 0; c < 3; c++) { xc[c] = a[c] + t * (st[c] - a[c]); pn += xc[c] * ns[c]; }
        for (int c = 0; c < 3; c++) { double v = xc[c] - pn * ns[c]; d2 += v * v; }
        if (d2 > pc7_rp * pc7_rp) continue;
        int dup = 0;
        for (int q = 0; q < cnt; q++) if (list[q] == b) dup = 1;
        if (!dup && cnt < maxn) list[cnt++] = b;
    }
    return cnt;
}

/* bridging diagnostics: alive unprotected ghost bonds stretched beyond 3 e1 (an open crack bridged by a ghost bond) */
static void pc7_bridges(int *nbr, double *mxe)
{
    int n = 0; double m = 0.0;
    for (int64_t b = 0; b < nb; b++) {
        if (!(flag[b] & 1) || !alive[b] || (flag[b] & 2)) continue;
        double e = xb[b] / bd0[b];
        if (e > m) m = e;
        if (e > 3.0 * pc7_e1) n++;
    }
    *nbr = n; *mxe = m;
}
static int pc7_bridge_at(int i)     /* such bonds owned by i or listing i as a candidate support (GCUT=2 index) */
{
    if (i < 0) return 0;
    int n = 0;
    for (int o = optr[i]; o < optr[i + 1]; o++) { int b = olist[o]; if ((flag[b] & 1) && alive[b] && !(flag[b] & 2) && xb[b] / bd0[b] > 3.0 * pc7_e1) n++; }
    if (pc7_sp2) for (int o = pc7_sp2[i]; o < pc7_sp2[i + 1]; o++) { int b = pc7_sl2[o]; if (alive[b] && !(flag[b] & 2) && xb[b] / bd0[b] > 3.0 * pc7_e1) n++; }
    return n;
}

/* GH_CA=2 support: crack patches.  Delta = half the smallest positive projection of i's own bond vectors on side*n (as
   pc7_foreign_geo).  pc7_visible: 1 if the segment st -> st + Y crosses no patch within pc7_rp of the patch centre. */

/* Exact broad-phase index for finite-specimen crack visibility. The final
 * intersection test is the original one. Periodic/very long queries fall back
 * to that implementation. Radius is rp+max half-interplanar offset: every disk
 * is contained by this bound about the stored particle centre. */
static int ixhead[65536],*ixnext=NULL,*ixxyz=NULL,ixcap=0,ixcount=0;
static double ixlo[3],ixhi[3],ixdelta=0.;
static unsigned int ixhash(int x,int y,int z){return ((unsigned)x*73856093u^(unsigned)y*19349663u^(unsigned)z*83492791u)&65535u;}
static void ixadd(int q){
    if(!ixcount)for(int k=0;k<65536;k++)ixhead[k]=-1;
    if(q>=ixcap){ixcap=ixcap?2*ixcap:1024;ixnext=realloc(ixnext,ixcap*sizeof(int));ixxyz=realloc(ixxyz,3*ixcap*sizeof(int));if(!ixnext||!ixxyz)exit(86);}
    double *p=pc7_patch+8*q;
    for(int a=0;a<3;a++){ixxyz[3*q+a]=(int)floor(p[a]/2.);if(!ixcount)ixlo[a]=ixhi[a]=p[a];else{ixlo[a]=fmin(ixlo[a],p[a]);ixhi[a]=fmax(ixhi[a],p[a]);}}
    ixdelta=fmax(ixdelta,p[7]);unsigned int h=ixhash(ixxyz[3*q],ixxyz[3*q+1],ixxyz[3*q+2]);ixnext[q]=ixhead[h];ixhead[h]=q;ixcount++;
}

static void pc7_add_patch(int64_t i, int k, int side)
{
    const double *ns = pc7_nsp[pc7_gid[i]][k];
    double pmin = 1e300;
    for (int o = optr[i]; o < optr[i + 1]; o++) {
        int b = olist[o];
        const double *nb_ = bn + 3 * b;
        double pr = -side * (nb_[0] * ns[0] + nb_[1] * ns[1] + nb_[2] * ns[2]) * bd0[b];
        if (pr > 1e-6 && pr < pmin) pmin = pr;
    }
    if (!(pmin < 1e299)) return;
    if (pc7_npatch >= pc7_cpatch) { pc7_cpatch = pc7_cpatch ? 2 * pc7_cpatch : 1024; pc7_patch = realloc(pc7_patch, 8 * sizeof(double) * pc7_cpatch); }
    double *P = pc7_patch + 8 * pc7_npatch++;
    for (int a = 0; a < 3; a++) { P[a] = X[3 * i + a]; P[3 + a] = ns[a]; }
    P[6] = side; P[7] = 0.5 * pmin;
    ixadd(pc7_npatch-1);
}

/* Optional observed A-arrest geometry, used ONLY to identify compliance. */
static int full_A_arrest_profile=0;
static double full_prefront_slope=0.,full_prefront_mid=0.;
static double full_prefront(double z){return a0c-(full_A_arrest_profile?full_prefront_slope*(z-full_prefront_mid):0.);}
static int pc7_visible_bruteforce(const double *st, const double *Y)
{
    /* Exact prescribed initial surface. It coexists with every later particle
       patch and never disappears when the first new cleavage disk is added.
       The finite specimen is convex in z, so intersections of two in-domain
       endpoints stay within the physical precrack extrusion. */
    if(pc7_precrack_vis && a0c>0.) {
        double h0=st[1]-y0c,h1=h0+Y[1];
        if(h0*h1<0.) {
            double t=h0/(h0-h1),xc=st[0]+t*Y[0];
            if(xc>=0. && xc<full_prefront(st[2]+t*Y[2])-1e-12) {pc7_precrack_hidden++;return 0;}
        }
    }
    double ly = sqrt(Y[0] * Y[0] + Y[1] * Y[1] + Y[2] * Y[2]);
    for (int q = 0; q < pc7_npatch; q++) {
        const double *P = pc7_patch + 8 * q;
        double a0[3];
        for (int c = 0; c < 3; c++) a0[c] = st[c] - P[c];
        a0[2] -= Lz * round(a0[2] / Lz);
        for (int m = -1; m <= 1; m++) {                       /* all three z images of the patch */
            double a[3] = {a0[0], a0[1], a0[2] + m * Lz}, bq[3];
            if (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] > (ly + pc7_rp + 1.0) * (ly + pc7_rp + 1.0)) continue;
            for (int c = 0; c < 3; c++) bq[c] = a[c] + Y[c];
            double hk = P[6] * (a[0] * P[3] + a[1] * P[4] + a[2] * P[5]) - P[7];
            double hs = P[6] * (bq[0] * P[3] + bq[1] * P[4] + bq[2] * P[5]) - P[7];
            if (!(hk * hs < 0.0)) continue;
            double t = hk / (hk - hs), xc[3], pn = 0.0, d2 = 0.0;
            for (int c = 0; c < 3; c++) { xc[c] = a[c] + t * Y[c]; pn += xc[c] * P[3 + c]; }
            for (int c = 0; c < 3; c++) { double v = xc[c] - pn * P[3 + c]; d2 += v * v; }
            if (d2 <= pc7_rp * pc7_rp) return 0;
        }
    }
    return 1;
}


static int pc7_visible(const double *st,const double *Y){
    if(pc7_precrack_vis&&a0c>0.){
        double h0=st[1]-y0c,h1=h0+Y[1];
        if(h0*h1<0.){double t=h0/(h0-h1),xc=st[0]+t*Y[0];if(xc>=0.&&xc<full_prefront(st[2]+t*Y[2])-1e-12){pc7_precrack_hidden++;return 0;}}
    }
    if(!pc7_npatch)return 1;
    if(ixcount!=pc7_npatch){fprintf(stderr,"patch index inconsistent\n");exit(87);}
    double ly=sqrt(Y[0]*Y[0]+Y[1]*Y[1]+Y[2]*Y[2]),R=pc7_rp+ixdelta+1e-9;
    if(Lz<2.*(ixhi[2]-ixlo[2]+ly+R+fabs(st[2]-ixlo[2])+1.))return pc7_visible_bruteforce(st,Y);
    int lo[3],hi[3];long nc=1;
    for(int a=0;a<3;a++){
        double l=fmin(st[a],st[a]+Y[a])-R,h=fmax(st[a],st[a]+Y[a])+R;
        if(h<ixlo[a]||l>ixhi[a])return 1;
        lo[a]=(int)floor(l/2.);hi[a]=(int)floor(h/2.);nc*=hi[a]-lo[a]+1;
    }
    if(nc>4096)return pc7_visible_bruteforce(st,Y);
    for(int x=lo[0];x<=hi[0];x++)for(int y=lo[1];y<=hi[1];y++)for(int z=lo[2];z<=hi[2];z++)
    for(int q=ixhead[ixhash(x,y,z)];q>=0;q=ixnext[q]){
        if(ixxyz[3*q]!=x||ixxyz[3*q+1]!=y||ixxyz[3*q+2]!=z)continue;
        const double *P=pc7_patch+8*q;double a0[3];
        for(int c=0;c<3;c++)a0[c]=st[c]-P[c];a0[2]-=Lz*round(a0[2]/Lz);
        for(int m=-1;m<=1;m++){
            double a[3]={a0[0],a0[1],a0[2]+m*Lz},bq[3];
            if(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]>(ly+pc7_rp+1.)*(ly+pc7_rp+1.))continue;
            for(int c=0;c<3;c++)bq[c]=a[c]+Y[c];
            double hk=P[6]*(a[0]*P[3]+a[1]*P[4]+a[2]*P[5])-P[7];
            double hs=P[6]*(bq[0]*P[3]+bq[1]*P[4]+bq[2]*P[5])-P[7];
            if(!(hk*hs<0.))continue;
            double t=hk/(hk-hs),xc[3],pn=0.,d2=0.;
            for(int c=0;c<3;c++){xc[c]=a[c]+t*Y[c];pn+=xc[c]*P[3+c];}
            for(int c=0;c<3;c++){double v=xc[c]-pn*P[3+c];d2+=v*v;}
            if(d2<=pc7_rp*pc7_rp)return 0;
        }
    }
    return 1;
}

static int pc7_cut(int b)       /* both directed copies of an ordinary pair; a ghost bond together with its reciprocal mate */
{
    gpu_mark_dirty();
    int p = pairid[b], n = 0;
    for (int s = 0; s < 2; s++) { int bb = pc7_pb[2 * p + s]; if (bb >= 0 && alive[bb]) { alive[bb] = 0; n++; } }
    cutf[p] = 1;
    int mt = pc7_mate[b];
    if (pc7_gcut != 2 && mt >= 0 && alive[mt]) { alive[mt] = 0; cutf[pairid[mt]] = 1; n++; }
    return n;
}

/* updateCleavageDamage(nfail <= 0): the particle(s) at the maximum ratio fail; half-spaces before any cut */
static int pc7_event(double r, double lam, FILE *fpc)
{
    static int *grp = NULL, *gk = NULL, *gc = NULL, *gs = NULL, (*gl)[64] = NULL, *gfc = NULL, (*gfl)[64] = NULL;
    if (!grp) { grp = malloc(N * sizeof(int)); gk = malloc(N * sizeof(int)); gc = malloc(N * sizeof(int)); gs = malloc(N * sizeof(int)); gl = malloc(sizeof(int[64]) * N);
                gfc = malloc(N * sizeof(int)); gfl = malloc(sizeof(int[64]) * N); }
    int ng = 0, ncut = 0;
    for (int64_t i = 0; i < N; i++) if (pc7_ratio[i] > 0.0 && pc7_ratio[i] >= r / (1.0 + pc7_tie)) grp[ng++] = (int)i;
    for (int q = 0; q < ng; q++) {
        gk[q] = pc7_plane[grp[q]]; gc[q] = pc7_halfspace(grp[q], gk[q], gl[q], &gs[q]);
        gfc[q] = (pc7_gcut == 2) ? pc7_foreign_geo(grp[q], gk[q], gs[q], gfl[q], 64) : 0;
    }
    for (int q = 0; q < ng; q++) {
        int i = grp[q], k = gk[q], nc = 0;
        pc7_used[i] |= 1 << k; pc7_fpl[i] = k;
        pc7_add_patch(i, k, gs[q]);
        for (int c = 0; c < gc[q]; c++) nc += pc7_cut(gl[q][c]) > 0;
        int nfc = 0;
        for (int c = 0; c < gfc[q]; c++) nfc += pc7_cut(gfl[q][c]) > 0;
        nc += nfc; pc7_nfcut += nfc;
        ncut += nc; pc7_npart++;
        if (fpc) fprintf(fpc, "%ld %.9f %d %d %d %s %d %.12e %.4f %.4f %.4f %d %d\n", pc7_nev + 1, lam, i, pc7_gid[i], k, pc7_fam[k], nc,
                         pc7_ratio[i], X[3 * i], X[3 * i + 1], X[3 * i + 2], gs[q], nfc);
    }
    pc7_ncut += ncut;
    return ncut;
}

/* pcUpdateMechanisms.  drv_ghu22: a spring is anchored at the displacement the particle had when its mechanism set last
   changed (u_ref), not at the reference position -- in K-field states particles near the crack have moved 0.2-0.4 h, and a
   spring to X would pull them back with more than a bond's failure force; in the small-strain limit both give the fork's
   events (the mechanism component enters no stretch at first order). */
static void pc7_mech_one(int64_t i);
static void pc7_mech_update(void)
{
    int cnt = 0;
    for (int64_t i = 0; i < N; i++) {
        int nold = pc7_nm[i];
        double old[3][3];
        memcpy(old, pc7_md[i], sizeof old);
        pc7_mech_one(i);
        int ch = (pc7_nm[i] != nold);
        for (int k = 0; k < pc7_nm[i] && !ch; k++) {
            int found = 0;
            for (int k2 = 0; k2 < nold; k2++)
                if (fabs(pc7_md[i][k][0] * old[k2][0] + pc7_md[i][k][1] * old[k2][1] + pc7_md[i][k][2] * old[k2][2]) > 1 - 1e-9) found = 1;
            if (!found) ch = 1;
        }
        if (ch && !pc7_anchor0) for (int a = 0; a < 3; a++) pc7_uref[3 * i + a] = u[3 * i + a];   /* GH_PC7_ANCHOR0: fork (X) */
        cnt += pc7_nm[i] > 0;
    }
    pc7_nmech_last = cnt;
}

static double pc7_maxspring(void)
{
    double mx = 0;
    for (int64_t i = 0; i < N; i++)
        for (int k = 0; k < pc7_nm[i]; k++) {
            const double *m = pc7_md[i][k];
            double um = m[0] * (u[3 * i] - pc7_uref[3 * i]) + m[1] * (u[3 * i + 1] - pc7_uref[3 * i + 1]) + m[2] * (u[3 * i + 2] - pc7_uref[3 * i + 2]);
            if (fabs(pc7_kmech * um) > mx) mx = fabs(pc7_kmech * um);
        }
    return mx;
}

static void pc7_mech_one(int64_t i)
{
    {
        pc7_nm[i] = 0;
        if (pc7_kmech <= 0.0) return;
        double A[3][3] = {{0.0}};
        int nint = 0;
        for (int o = optr[i]; o < optr[i + 1]; o++) {
            int b = olist[o];
            if (!alive[b]) continue;
            const double *n = bn + 3 * b;
            for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) A[a][c] += n[a] * n[c];
            nint++;
        }
        if (nint == 0) {         /* isolated particle: springs in all three directions, anchored where it is (the fork fixes it) */
            for (int k = 0; k < 3; k++) for (int a = 0; a < 3; a++) pc7_md[i][k][a] = (a == k);
            pc7_nm[i] = 3;
            return;
        }
        double w[3], V[3][3];
        pc7_jacobi3(A, w, V);
        for (int k = 0; k < 3; k++)
            if (w[k] < 1e-8) { for (int a = 0; a < 3; a++) pc7_md[i][pc7_nm[i]][a] = V[a][k]; pc7_nm[i]++; }
    }
}

/* solve at a fixed load; one retry if the truncated Newton ends above 10 tol; pc7_unconv flags a solve that still failed */
static int pc7_unconv = 0;
static int pc7_solve(double lam, double *err)
{
    int ra_ = 0, it = solve(lam, 0, err, &ra_);
    if (*err > 10.0 * tol) {
        it += solve(lam, 0, err, &ra_);
        if (*err > 10.0 * tol) { pc7_unconv = 1; printf("  ERROR unconverged solve: err %.2e at lam %.6f\n", *err, lam); }
    }
    return it;
}

static void pc7_dump(const char *prefix, double lam)
{
    char fn[1024];
    snprintf(fn, sizeof fn, "%s_pc7dump.bin", prefix);
    FILE *f = fopen(fn, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", fn); exit(2); }
    int64_t hd[4] = {N, nb, nsup, 13};
    int side = 0, list[64], cnt = (pc7_arg >= 0) ? pc7_halfspace(pc7_arg, pc7_plane[pc7_arg], list, &side) : 0;
    fwrite(hd, 8, 4, f); fwrite(&lam, 8, 1, f);
    fwrite(u, 8, 3 * N, f); fwrite(sw, 8, nsup, f); fwrite(alive, 1, nb, f);
    fwrite(pc7_ratio, 8, N, f); fwrite(pc7_plane, 4, N, f); fwrite(pc7_strn, 8, 6 * N, f); fwrite(pc7_eb, 8, nb, f);
    fwrite(&pc7_arg, 4, 1, f); fwrite(&side, 4, 1, f); fwrite(&cnt, 4, 1, f); fwrite(list, 4, cnt, f);
    fclose(f);
    printf("RESULT pc7 dump %s: lam %.6f rmax %.12e at particle %d (grain %d, plane %d, %s), half-space side %d with %d bonds\n", fn, lam,
           pc7_rmax, pc7_arg, pc7_arg >= 0 ? pc7_gid[pc7_arg] : -1, pc7_arg >= 0 ? pc7_plane[pc7_arg] : -1,
           pc7_arg >= 0 ? pc7_fam[pc7_plane[pc7_arg]] : "-", side, cnt);
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: drv_ghu <model.bin> <out_prefix> <lam0> <lam1> <dlam> <fine> | check [lam]\n"); return 1; }
    const char *e;
    if ((e = getenv("GH_THREADS"))) nthr = atoi(e);
    if ((e = getenv("GH_TOL"))) tol = atof(e);
    if ((e = getenv("GH_MAXIT"))) maxit = atoi(e);
    if ((e = getenv("GH_MAXNEW"))) maxnew = atoi(e);
    if ((e = getenv("GH_VERBOSE"))) verbose = atoi(e);
    if ((e = getenv("GH_EMODE"))) emode = atoi(e);
    if ((e = getenv("GH_CA"))) ca_on = atoi(e);
    if ((e = getenv("GH_HMLS"))) ca_h = atof(e);
    if ((e = getenv("GH_CATHR"))) ca_thr = atof(e);
    if ((e = getenv("GH_CAENR"))) ca_enr = atoi(e);
    if ((e = getenv("GH_PC7"))) pc7_on = atoi(e);
    if (ca_on == 2 && !pc7_on) { fprintf(stderr, "GH_CA=2 needs GH_PC7=1 (the crack patches come from plmode 7)\n"); return 2; }
    if ((e = getenv("GH_PC7_PRECRACK_VIS"))) pc7_precrack_vis = atoi(e);
    if ((e = getenv("GH_PC7_CRITERION"))) pc7_criterion=atoi(e);
    if ((e = getenv("GH_PC7_SIGMA100"))) pc7_sigma100=atof(e);
    if(pc7_criterion<0 || pc7_criterion>1 || (pc7_criterion==1 && !(pc7_sigma100>0.))) {
        fprintf(stderr,"Invalid cleavage criterion/normal strength\n");return 18;
    }
    if ((e = getenv("GH_PC7_E1"))) pc7_e1 = atof(e);
    if ((e = getenv("GH_PC7_E2"))) pc7_e2 = atof(e);
    if ((e = getenv("GH_PC7_E3"))) pc7_e3 = atof(e);
    if ((e = getenv("GH_PC7_MECH"))) pc7_mechk = atof(e);
    if ((e = getenv("GH_PC7_RTOL"))) pc7_rtol = atof(e);
    if ((e = getenv("GH_PC7_MAXEV"))) pc7_maxev = atoi(e);
    if ((e = getenv("GH_PC7_LAMMAX"))) pc7_lammax = atof(e);
    if ((e = getenv("GH_PC7_ANCHOR0"))) pc7_anchor0 = atoi(e);
    if ((e = getenv("GH_PC7_DUMPEV"))) pc7_dumpev = atoi(e);
    if ((e = getenv("GH_PC7_GCUT"))) pc7_gcut = atoi(e);
    if ((e = getenv("GH_PC7_RP"))) pc7_rp = atof(e);
    if ((e = getenv("GH_PC7_SIDE"))) pc7_siderule = atoi(e);
    if ((e = getenv("GH_PC7_SIDER"))) pc7_sideR = atof(e);


    double back = (e = getenv("GH_BACK")) ? atof(e) : 0.01, tmax = (e = getenv("GH_TMAX")) ? atof(e) : 6 * 3600.0;
    mkl_set_num_threads(nthr);
    double T0 = omp_get_wtime();
    load(argv[1]);
    if (pc7_on) {
        pc7_init(getenv("GH_FRAMES"));
        if ((e = getenv("GH_PC7_CHECKMECH")) && atoi(e)) {      /* checkE test of the spring terms */
            for (int64_t i = 0; i < N; i++) {
                double m[3] = {urand(), urand(), urand()}, s = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
                for (int a = 0; a < 3; a++) pc7_md[i][0][a] = m[a] / s;
                pc7_nm[i] = 1;
            }
            printf("GH_PC7_CHECKMECH: one random mechanism spring per particle\n");
        }
    }
    spas = calloc(nthr, sizeof(spa_t));
    for (int t = 0; t < nthr; t++) {
        spas[t].acc = malloc(9 * N * sizeof(double)); spas[t].mark = calloc(3 * N, sizeof(int));
        spas[t].list = malloc(3 * N * sizeof(int));
    }
    memset(u, 0, 3 * N * 8);
    lmin = fmin(ul[0], ul[1]);
    eval_state();
    build_pattern();
    if ((e = getenv("GH_FLOWCAP"))) flowcap = atof(e);
    if ((e = getenv("GH_FLOWMU0"))) flowmu0 = atof(e);
    if ((e = getenv("GH_FLOWREUSE"))) flowreuse = atoi(e);
    if ((e = getenv("GH_PPRULE"))) pprule = atoi(e);
    if ((e = getenv("GH_TN")) && atoi(e)) {
        tn_mode = atoi(e) >= 2 ? atoi(e) : 1;
        bjinv = malloc(9 * N * sizeof(double)); tn_tbuf = malloc((size_t)nthr * nf * sizeof(double));
        hv_alloc();
        printf("solver: %s\n", tn_mode >= 2 ? (tn_mode == 6 ? "energy-guided: Newton on P_in without separations, fork truncated Newton on the surrogate energy for every separation" : tn_mode == 5 ? "separation flow: Newton (exact/clipped) without separations, overdamped flow (PTC) for every separation" : tn_mode == 4 ? "flow: exact Newton while quadratic, else implicit overdamped dynamics (PTC)" : tn_mode == 3 ? "hybrid 3: exact Newton trials, truncated Newton at negative curvature" : "hybrid: exact Newton while quadratic, else truncated Newton (fork drv_px minimize)") : "truncated Newton (PCG, block-Jacobi, fork drv_px minimize)");
    }
    if (emode) {
        if (tn_mode != 1) { fprintf(stderr, "GH_EMODE=1 needs GH_TN=1\n"); return 1; }
        pcg_energy = 1;
        eval_state();
        printf("solver: energy mode (P_in = dPi/du, fork truncated Newton with the exact Hessian of Pi)\n");
    }
    sepf = calloc(npid, 1);
    if (ca_on) {
        ca_init();
        count_sep();
        int ch = ca_update();
        eval_state();
        printf("crack-aware ghost supports on (h %.3g, split at x >= %.4g l, jump enrichment %d): %d ghost bonds with candidate sets, %d changed by the pre-cut\n", ca_h, ca_thr, ca_enr, ngb, ch);
    }
    int ncoh = 0, nghost = 0;
    for (int64_t b = 0; b < nb; b++) { ncoh += alive[b] && coh[b]; nghost += flag[b] & 1; }
    printf("RESULT setup ver=%d N=%lld bonds=%lld (ghost %d, UBER %d) supports=%lld free=%d nnz=%lld T=%.6g l=%.6g %.6g kg=%.3g "
           "W=%g H=%g y0=%g threads=%d tol=%.3g setup=%.2fs\n", ver, (long long)N, (long long)nb, nghost, ncoh, (long long)nsup, nf,
           (long long)nnz, T, ul[0], ul[1], kg, Wd, Hd, y0c, nthr, tol, omp_get_wtime() - T0);
    fflush(stdout);
    if (strcmp(argv[3], "check") == 0) return check(argv[2], argc > 4 ? atof(argv[4]) : 0.95);
    if (strcmp(argv[3], "checkE") == 0) {
        double lamc = argc > 4 ? atof(argv[4]) : 0.95;
        if (!bjinv) { bjinv = malloc(9 * N * sizeof(double)); tn_tbuf = malloc((size_t)nthr * nf * sizeof(double)); hv_alloc(); }
        affine_guess(lamc);
        for (int64_t k = 0; k < 3 * N; k++) if (!fixd[k]) u[k] += 0.02 * urand();
        eval_state();
        double *ub = malloc(3 * N * 8), *v = malloc(nf * 8), *Hv = malloc(nf * 8), *g1 = malloc(3 * N * 8);
        memcpy(ub, u, 3 * N * 8);
        for (int r = 0; r < nf; r++) v[r] = urand();
        hessvec_E(v, Hv);
        double h = getenv("GH_FDH") ? atof(getenv("GH_FDH")) : 1e-6, nfd = 0, ndf = 0, nE = 0;
        for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] + (fmap[k] >= 0 ? h * v[fmap[k]] : 0.0);
        eval_state(); memcpy(g1, gE, 3 * N * 8);
        for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] - (fmap[k] >= 0 ? h * v[fmap[k]] : 0.0);
        eval_state();
        for (int64_t k = 0; k < 3 * N; k++) {
            if (fmap[k] < 0) continue;
            double fd = (g1[k] - gE[k]) / (2 * h), hv = Hv[fmap[k]] - kg * v[fmap[k]];
            nfd += fd * fd; ndf += (fd - hv) * (fd - hv);
        }
        /* energy consistency: dPi/du . v vs (Pi(u + h v) - Pi(u - h v)) / 2h */
        for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] + (fmap[k] >= 0 ? h * v[fmap[k]] : 0.0);
        eval_state(); double Pp = energy_acc;
        for (int64_t k = 0; k < 3 * N; k++) u[k] = ub[k] - (fmap[k] >= 0 ? h * v[fmap[k]] : 0.0);
        eval_state(); double Pm = energy_acc;
        memcpy(u, ub, 3 * N * 8); eval_state();
        for (int64_t k = 0; k < 3 * N; k++) if (fmap[k] >= 0) nE += gE[k] * v[fmap[k]];
        printf("RESULT checkE: |H v - FD(dPi/du)| / |FD| = %.3e;  dPi/du.v %.10e vs FD of Pi %.10e (rel %.2e)\n", sqrt(ndf / nfd),
               nE, (Pp - Pm) / (2 * h), fabs(nE - (Pp - Pm) / (2 * h)) / fabs(nE));
        return 0;
    }
    if (argc < 7) { fprintf(stderr, "run needs lam0 lam1 dlam fine [kfile]\n"); return 1; }
    double lam0 = atof(argv[3]), lam1 = atof(argv[4]), dlam = atof(argv[5]), fine = atof(argv[6]);
    pxm_ = malloc(npid * 8); pym_ = malloc(npid * 8); pzm_ = malloc(npid * 8);
    slist_ = malloc(npid * sizeof(int)); par_k = malloc(npid * sizeof(int));
    {
        unsigned char *set = calloc(npid, 1);
        for (int64_t b = 0; b < nb; b++) {
            int p = pairid[b];
            if (set[p]) continue;
            set[p] = 1;
            const double *n = bn + 3 * b; int i = own[b];
            pxm_[p] = X[3 * i] - 0.5 * n[0] * bd0[b]; pym_[p] = X[3 * i + 1] - 0.5 * n[1] * bd0[b];
            double zm = fmod(X[3 * i + 2] - 0.5 * n[2] * bd0[b], Lz); pzm_[p] = zm < 0 ? zm + Lz : zm;
        }
        free(set);
    }
    if (argc > 7) {
        load_kf(argv[7]);
        set_kbc();
        printf("K mode: KIG %.6g, centre (%.2f, %.2f)\n", KIG, kxc, kyc);
    }
    dcb_init();
    if ((e = getenv("GH_CGS"))) cgsL = atoi(e);
    char fn[1024];
    int *evstep = malloc(npid * sizeof(int));
    for (int p = 0; p < npid; p++) evstep[p] = -1;
    double lam = lam0, err, step = dlam;
    int ra, its = 0, nsep;
    int refined = 0, first_sep = 0, stepc = 0, stop = 0, nlive = 0;
    int want_restart = (e = getenv("GH_RESTART")) && atoi(e);
    int restart = want_restart && ckpt_read(argv[2], &lam, &step, &stepc, &first_sep, &refined, &nlive, &stop, evstep);
    if (want_restart && !restart) {
        snprintf(fn, sizeof fn, "%s_hist.txt", argv[2]);
        FILE *h = fopen(fn, "r");
        if (h) { fclose(h); fprintf(stderr, "GH_RESTART=1 but no readable checkpoint for %s and %s exists: refusing to overwrite\n", argv[2], fn); return 7; }
        printf("GH_RESTART=1 but no checkpoint and no history: fresh start\n");
    }
    if (restart) {
        snprintf(fn, sizeof fn, "%s_hist.txt", argv[2]); trim_log(fn, stepc);
        snprintf(fn, sizeof fn, "%s_events.txt", argv[2]); trim_log(fn, stepc);
    }
    snprintf(fn, sizeof fn, "%s_hist.txt", argv[2]); FILE *fh = fopen(fn, restart ? "a" : "w");
    if (!restart) fprintf(fh, "# step lam nsep new its err energy backoffs newton_total t tipx tipy kxc kyc recentres nmain nclus Rx Ry Rz sum|R|\n");
    snprintf(fn, sizeof fn, "%s_events.txt", argv[2]); FILE *fev = fopen(fn, restart ? "a" : "w");
    if (!restart) fprintf(fev, "# step lam pair xm ym zm shell ghost owner\n");
    if (restart) {
        if (kmode) set_kbc();
        eval_state();
        nsep = count_sep();
        if (ca_on) { int ch = ca_update(); eval_state(); nsep = count_sep(); printf("restart: crack-aware supports %d changed\n", ch); }
        printf("restart: step %d lam %.5f step size %.4g nsep %d centre (%.2f,%.2f) breaker %d nlive %d stop %d energy %.10e\n",
               stepc, lam, step, nsep, kxc, kyc, cap_relax, nlive, stop, energy_acc);
        if (stop) printf("the checkpointed run had already stopped (reason %d): nothing to continue\n", stop);
    } else {
        affine_guess(lam);
        its = solve(lam, 0, &err, &ra);
        nsep = count_sep();
        printf("start lam %.4f its %d err %.2e nsep %d energy %.10e t %.1f\n", lam, its, err, nsep, energy_acc, omp_get_wtime() - T0);
    }
    fflush(stdout);
    double *uprev = malloc(3 * N * 8);
    if (pc7_on) {                                    /* drv_ghu22: sequentially linear plmode 7 event loop */
        snprintf(fn, sizeof fn, "%s_pc7.txt", argv[2]);
        FILE *fpc = fopen(fn, restart ? "a" : "w");
        fprintf(fpc, "# event lam particle grain plane family bonds_cut ratio x y z side foreign_cut\n");
        if ((e = getenv("GH_PC7_HOMOG"))) {           /* strain-fit check: u = E X, no solve */
            double E6[6] = {0};
            sscanf(e, "%lf %lf %lf %lf %lf %lf", &E6[0], &E6[1], &E6[2], &E6[3], &E6[4], &E6[5]);
            double Em[3][3] = {{E6[0], E6[5], E6[4]}, {E6[5], E6[1], E6[3]}, {E6[4], E6[3], E6[2]}};
            for (int64_t i = 0; i < N; i++)
                for (int a = 0; a < 3; a++) u[3 * i + a] = Em[a][0] * X[3 * i] + Em[a][1] * X[3 * i + 1] + Em[a][2] * X[3 * i + 2];
            eval_state();
            pc7_eval();
            pc7_dump(argv[2], 0.0);
            return 0;
        }
        pc7_mech_update();
        eval_state();
        its = pc7_solve(lam, &err);
        pc7_eval();
        if ((e = getenv("GH_PC7_DUMP")) && atoi(e)) { pc7_dump(argv[2], lam); return 0; }
        double r = pc7_rmax, p_sl = 1.0;
        FILE *fdcb=NULL,*farrest=NULL;
        if(dcb_on) {
            snprintf(fn,sizeof fn,"%s_dcb.txt",argv[2]);fdcb=fopen(fn,"w");
            fprintf(fdcb,"# event Delta_total_m P_before_N P_after_N K_before_Pasqrtm K_after_Pasqrtm a_before_m a_after_m next_rmax critical_rescales\n");
            dcb_delta=dcb_delta_at(lam);
            if(dcb_arrest_delta>0. || dcb_stage_on || dcb_approach_on) {
                if(dcb_arrest_delta>0. && dcb_arrest_delta<=dcb_delta) {fprintf(stderr,"Arrest opening must exceed initial opening\n");exit(14);}
                snprintf(fn,sizeof fn,"%s_arrest.txt",argv[2]);farrest=fopen(fn,"w");
                fprintf(farrest,"# event Delta_total_m P2_N K2_Pasqrtm a2_m rmax residual front_x_h_by_thickness_interval\n");
            }
        }
        long nres_tot = 0;
        printf("plmode 7 start: lam %.6f err %.2e rmax %.6e at particle %d (grain %d, plane %d %s), mechanisms %d\n", lam, err, r,
               pc7_arg, pc7_arg >= 0 ? pc7_gid[pc7_arg] : -1, pc7_arg >= 0 ? pc7_plane[pc7_arg] : -1,
               pc7_arg >= 0 ? pc7_fam[pc7_plane[pc7_arg]] : "-", pc7_nmech_last);
        fflush(stdout);
        while (!stop && omp_get_wtime() - T0 < tmax && pc7_nev < pc7_maxev) {
            if(dcb_stage_on && !dcb_stage_unloaded && r<1.) {
                stop=8;printf("STAGED_PREPARATION_STOP event=%ld rmax=%.17g: burst arrested before the prescribed arrival; no extra opening applied\n",pc7_nev,r);break;
            }
            double ts = omp_get_wtime();
            int nres = 0;
            its = 0;
            int seek_critical = !dcb_on || r < 1.0;
            while (seek_critical && !(r >= 1.0 && r <= 1.0 + pc7_rtol) && nres < 100) {      /* rescale to the critical load of the next event */
                double lam_a = lam, r_a = r, fac;
                if (!(r > 0.0)) fac = 1.1;
                else {
                    fac = pow((1.0 + 0.5 * pc7_rtol) / r, 1.0 / p_sl);
                    fac = (pc7_nev > 0) ? fmin(1.1, fmax(0.9, fac)) : fmin(2.0, fmax(0.5, fac));
                }
                lam = lam_a * fac;
                for (int64_t k = 0; k < 3 * N; k++) u[k] = fixd[k] ? lam * ubc[k] : fac * u[k];
                its += pc7_solve(lam, &err);
                pc7_eval();
                r = pc7_rmax;
                if (r_a > 0.0 && r > 0.0 && fabs(log(lam / lam_a)) > 1e-15) {
                    p_sl = log(r / r_a) / log(lam / lam_a);
                    p_sl = fmin(5.0, fmax(0.2, p_sl));
                }
                nres++;
            }
            if (!(r >= 1.0) && nres >= 100) {        /* fork retry: restart the secant with p = 1 (at most 3 times) */
                for (int rtry = 0; rtry < 3 && !(r >= 1.0); rtry++) {
                    p_sl = 1.0;
                    for (int q = 0; q < 100 && !(r >= 1.0 && r <= 1.0 + pc7_rtol); q++) {
                        double lam_a = lam, r_a = r, fac = (r > 0.0) ? fmin(1.1, fmax(0.9, pow((1.0 + 0.5 * pc7_rtol) / r, 1.0 / p_sl))) : 1.1;
                        lam = lam_a * fac;
                        for (int64_t k = 0; k < 3 * N; k++) u[k] = fixd[k] ? lam * ubc[k] : fac * u[k];
                        its += pc7_solve(lam, &err);
                        pc7_eval();
                        r = pc7_rmax;
                        if (r_a > 0.0 && r > 0.0 && fabs(log(lam / lam_a)) > 1e-15) p_sl = fmin(5.0, fmax(0.2, log(r / r_a) / log(lam / lam_a)));
                        nres++;
                    }
                }
            }
            nres_tot += nres;
            if (!(r >= 1.0)) { stop = 6; printf("stop reason 6: no critical load found (r %.9f at lam %.6f)\n", r, lam); break; }
            if (r > 1.0 + pc7_rtol) printf("  note: event at r %.9f > 1 + rtol (lam %.6f)\n", r, lam);
            if (pc7_unconv) { stop = 5; printf("stop reason 5 (unconverged solve before event %ld)\n", pc7_nev + 1); break; }
            if (lam > pc7_lammax) { stop = 4; printf("lam %.6f beyond the cap GH_PC7_LAMMAX %.4g: stop reason 4\n", lam, pc7_lammax); break; }
            if (pc7_dumpev > 0 && pc7_nev + 1 == pc7_dumpev) { char pf[1024]; snprintf(pf, sizeof pf, "%s_ev%d", argv[2], pc7_dumpev); pc7_dump(pf, lam); }
            if(dcb_on) {
                double required=dcb_delta_at(lam);
                if(required>dcb_delta)dcb_delta=required;
                else if(required<dcb_delta*(1.-1e-12)) {
                    double old_lam=lam;lam=dcb_lambda();
                    for(int64_t k=0;k<3*N;k++)u[k]=fixd[k]?lam*ubc[k]:lam/old_lam*u[k];
                    its+=pc7_solve(lam,&err);pc7_eval();r=pc7_rmax;
                }
            }
            double dcb_before_a=dcb_a;
            double dcb_before_K=lam*dcb_Kunit;
            double dcb_before_P=dcb_on?dcb_delta/dcb_C():0.;
            if(dcb_on && dcb_arrest_delta>0. && !dcb_arrest_done && dcb_delta>=dcb_arrest_delta*(1.-1e-12)) {
                double old_lam=lam;dcb_delta=dcb_arrest_delta;lam=dcb_lambda();
                for(int64_t k=0;k<3*N;k++)u[k]=fixd[k]?lam*ubc[k]:(lam/old_lam)*u[k];
                its+=pc7_solve(lam,&err);pc7_eval();r=pc7_rmax;
                if(r<1.) {dcb_record_arrest(farrest,r,err);p_sl=1.;continue;}
            }
            int bf = pc7_bridge_at(pc7_arg);
            int arg0 = pc7_arg, k0 = pc7_plane[pc7_arg];
            int ncut = pc7_event(r, lam, fpc);
            pc7_nev++; stepc++;
            fflush(fpc);
            pc7_mech_update();
            eval_state();
            its += pc7_solve(lam, &err);
            nsep = count_sep();
            int nrc = 0, nmain = 0, ncl = 0;
            double tx = a0c, ty = y0c;
            if (kmode) {
                for (nrc = 0; nrc < 30; nrc++) {
                    count_sep();
                    ncl = clusters(&tx, &ty, &nmain);
                    if (!(tx > kxc + 1.0 || (tx > kxc - 1e-9 && fabs(ty - kyc) > 1.0 && !getenv("GH_K_FIXED_Y")))) break;
                    kxc = tx, kyc = getenv("GH_K_FIXED_Y") ? y0c : ty;
                    set_kbc();
                    its += pc7_solve(lam, &err);
                }
                nsep = count_sep();
                ncl = clusters(&tx, &ty, &nmain);
            }
            if (ca_on) {
                for (int nca = 0; nca < 10; nca++) {
                    count_sep();
                    long nah0 = pc7_nallhid;
                    int ch = ca_update();
                    if (!ch) break;
                    n_ca_updates++; n_ca_changed += ch;
                    if (pc7_nallhid != nah0) pc7_mech_update();       /* an all-hidden ghost bond was cut (GH_CA=2) */
                    eval_state();
                    its += pc7_solve(lam, &err);
                }
                nsep = count_sep();
                if (kmode) ncl = clusters(&tx, &ty, &nmain);
            }
            if(dcb_on) {
                int stable=0;
                for(int closure=0;closure<12;closure++) {
                    double lam_old=lam;
                    dcb_update_front();lam=dcb_lambda();
                    double fac=lam/lam_old;
                    for(int64_t k=0;k<3*N;k++)u[k]=fixd[k]?lam*ubc[k]:fac*u[k];
                    its+=pc7_solve(lam,&err);
                    int ch=0;
                    if(ca_on) {
                        count_sep();long ah=pc7_nallhid;ch=ca_update();
                        if(ch) {
                            n_ca_updates++;n_ca_changed+=ch;
                            if(pc7_nallhid!=ah)pc7_mech_update();
                            eval_state();its+=pc7_solve(lam,&err);
                        }
                    }
                    if(!ch) {stable=1;break;}
                }
                nsep=count_sep();
                ncl=clusters(&tx,&ty,&nmain);
                if(!stable) {stop=7;printf("DCB support/front closure exceeded twelve updates\n");}
            }
            if (!first_sep && nsep > 0) { first_sep = 1; printf("RESULT first_separation lam=%.6f\n", lam); }
            int nnew = 0;
            for (int64_t b = 0; b < nb; b++) {
                int p = pairid[b];
                if (!sepf[p] || evstep[p] >= 0) continue;
                evstep[p] = stepc; nnew++;
                const double *n = bn + 3 * b; int i = own[b];
                double xm = X[3 * i] - 0.5 * n[0] * bd0[b], ym = X[3 * i + 1] - 0.5 * n[1] * bd0[b];
                double zm = fmod(X[3 * i + 2] - 0.5 * n[2] * bd0[b], Lz); if (zm < 0) zm += Lz;
                fprintf(fev, "%d %.6f %d %.4f %.4f %.4f %d %d %d\n", stepc, lam, p, xm, ym, zm, shl[b], flag[b] & 1, i);
                if (!kmode) {
                    if (fabs(ym - y0c) > 0.5 * Hd - 7.0) stop = 2;
                    if (xm >= Wd - 4.0) stop = 3;
                }
            }
            if (kmode) {
                if (getenv("GH_MIXED_T")) { if (mixed_front_coverage() >= 0.8) stop = 1; } else if (tx >= Wd - 22.0) stop = 1;
                for (int p = 0; p < npid && !stop; p++) {
                    if (!sepf[p]) continue;
                    if (fabs(pym_[p] - y0c) > 0.5 * Hd - 7.0) stop = 2;
                    else if (pxm_[p] >= Wd - 7.0) stop = 3;
                }
            }
            fflush(fev);
            double Rn[3] = {0, 0, 0}, Rabs = 0;
            for (int64_t k = 0; k < 3 * N; k++) if (fixd[k]) { Rn[k % 3] += fint[k]; Rabs += fabs(fint[k]); }
            fprintf(fh, "%d %.6f %d %d %d %.17e %.10e %d %ld %.1f %.3f %.3f %.3f %.3f %d %d %d %.6e %.6e %.6e %.6e\n", stepc, lam, nsep, nnew, its, err,
                    energy_acc, nres, n_newton, omp_get_wtime() - T0, tx, ty, kxc, kyc, nrc, nmain, ncl, Rn[0], Rn[1], Rn[2], Rabs);
            fflush(fh);
            int nbr = 0; double mxeg = 0.0;
            pc7_bridges(&nbr, &mxeg);
            printf("event %ld lam %.6f particle %d grain %d plane %d %s cut %d nsep %d new %d rescale %d its %d err %.1e tip (%.2f,%.2f) "
                   "centre (%.2f,%.2f) rc %d main %d clus %d mech %d spring %.3g dt %.1f t %.0f brg %d maxeg %.3f bf %d\n", pc7_nev, lam, arg0,
                   arg0 >= 0 ? pc7_gid[arg0] : -1, k0, k0 >= 0 ? pc7_fam[k0] : "-", ncut, nsep, nnew, nres, its, err, tx, ty, kxc, kyc, nrc, nmain,
                   ncl, pc7_nmech_last, pc7_maxspring(), omp_get_wtime() - ts, omp_get_wtime() - T0, nbr, mxeg, bf);
            fflush(stdout);
            if (pc7_unconv && !stop) { stop = 5; printf("unconverged solve after event %ld\n", pc7_nev); }
            pc7_eval();r=pc7_rmax;
            if(stop==1 && getenv("GH_DCB_STABLE_TARGET") && r>=1.)stop=0;
            if(dcb_on && dcb_arrest_delta>0. && !dcb_arrest_done && dcb_delta>=dcb_arrest_delta*(1.-1e-12) && r<1.)
                dcb_record_arrest(farrest,r,err);
            if(dcb_stage_on && dcb_stage_unloaded && !dcb_arrest_done && r<1.) {
                dcb_record_arrest(farrest,r,err);
                char state_prefix[1024];snprintf(state_prefix,sizeof state_prefix,"%s_arrest_state",argv[2]);
                pc7_dump(state_prefix,lam);
                double e1_before=pc7_e1,e2_before=pc7_e2;
                pc7_e1*=dcb_stage_postq;pc7_e2*=dcb_stage_postq;
                pc7_eval();r=pc7_rmax;
                printf("STAGED_POST event=%ld q=%.17g E1_before=%.17g E2_before=%.17g E1_after=%.17g E2_after=%.17g rmax=%.17g\n",pc7_nev,dcb_stage_postq,e1_before,e2_before,pc7_e1,pc7_e2,r);fflush(stdout);
            }
            if(dcb_approach_on && !dcb_arrest_done && r<1.) {
                int near=0;
                for(int k=0;k<dcb_bins;k++)near+=dcb_front[k]>=dcb_stage_arrival;
                if(near>=0.8*dcb_bins) {
                    dcb_record_arrest(farrest,r,err);
                    char state_prefix[1024];snprintf(state_prefix,sizeof state_prefix,"%s_arrest_state",argv[2]);
                    pc7_dump(state_prefix,lam);
                    printf("CONTINUOUS_ARREST event=%ld near=%d/%d stop=%d rmax=%.17g\n",pc7_nev,near,dcb_bins,stop,r);fflush(stdout);
                }
            }
            if (stop) printf("stop reason %d\n", stop);
            pc7_eval();
            r = pc7_rmax;
            if(fdcb) {
                fprintf(fdcb,"%ld %.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g %d\n",pc7_nev,dcb_delta,dcb_before_P,dcb_delta/dcb_C(),dcb_before_K,lam*dcb_Kunit,dcb_before_a,dcb_a,r,nres);
                fflush(fdcb);
            }
        }
        if(dcb_approach_on)printf("RESULT continuous approach=1 arrest=%d a_start=%.17g\n",dcb_arrest_done,dcb_a_start);
        if(dcb_stage_on)printf("RESULT staged unloading=%d arrest=%d postq=%.17g\n",dcb_stage_unloaded,dcb_arrest_done,dcb_stage_postq);
        if(fdcb)fclose(fdcb);
        if(farrest)fclose(farrest);
        if(pc7_precrack_vis)printf("RESULT initial_precrack_visibility active: hidden_tests=%ld\n",pc7_precrack_hidden);
        fclose(fpc);
        printf("RESULT pc7 events=%ld particles_failed=%ld bonds_cut=%ld foreign_ghost_cuts=%ld rescale_solves=%ld mechanisms=%d "
               "side_rule=%d continuity_decisions=%ld overrides_of_ec2=%ld ca_mode=%d patches=%d hidden_candidate_updates=%ld allhidden_cuts=%ld fewvisible_updates=%ld\n", pc7_nev,
               pc7_npart, pc7_ncut, pc7_nfcut, nres_tot, pc7_nmech_last, pc7_siderule, pc7_nside_cont, pc7_nside_over, ca_on, pc7_npatch,
               pc7_nhidden, pc7_nallhid, pc7_nfew);
    } else
    while (lam < lam1 - 1e-12 && omp_get_wtime() - T0 < tmax && !stop) {
        double lam_new = lam + step, sc = lam > 0 ? lam_new / lam : 1.0, ts = omp_get_wtime();
        memcpy(uprev, u, 3 * N * 8);
        for (int64_t k = 0; k < 3 * N; k++) u[k] = fixd[k] ? lam_new * ubc[k] : sc * u[k];
        int jump = nlive >= 3;                       /* drv_ghu17: runaway control off until a step with new separations (header (a)) */
        if (jump) { printf("  jump armed at lam %.5f (load steps backed off without new separations: %d)\n", lam_new, nlive); fflush(stdout); }
        its = solve(lam_new, jump ? 0 : 1, &err, &ra);
        int nbk = 0;
        while (ra && nbk < 80) {
            lam_new *= (1.0 - back);
            int i2 = solve(lam_new, 1, &err, &ra);
            its += i2; nbk++; n_backoff++;
            printf("  backoff %d lam %.5f its %d nsep %d runaway %d t %.0f\n", nbk, lam_new, i2, count_sep(), ra, omp_get_wtime() - T0);
            fflush(stdout);
        }
        nsep = count_sep();
        if (!first_sep && nsep > 0 && !refined && step > fine * 1.0001) {
            memcpy(u, uprev, 3 * N * 8); eval_state();
            refined = 1; step = fine; continue;
        }
        if (nsep > 0 && !first_sep) { first_sep = 1; printf("RESULT first_separation lam=%.5f\n", lam_new); }
        int nrc = 0, nmain = 0, ncl = 0;
        double tx = a0c, ty = y0c;
        if (kmode) {
            /* tip following (drv_px): re-centre the K field on the main-crack tip and re-solve at the same load, until it stays */
            for (nrc = 0; nrc < 30; nrc++) {
                count_sep();
                ncl = clusters(&tx, &ty, &nmain);
                if (!(tx > kxc + 1.0 || (tx > kxc - 1e-9 && fabs(ty - kyc) > 1.0 && !getenv("GH_K_FIXED_Y")))) break;
                kxc = tx, kyc = getenv("GH_K_FIXED_Y") ? y0c : ty;
                set_kbc();
                its += solve(lam_new, 1, &err, &ra);
                printf("  recentre %d centre (%.2f,%.2f) lam %.5f nsep %d runaway %d t %.0f\n", nrc + 1, kxc, kyc, lam_new, count_sep(), ra, omp_get_wtime() - T0);
                fflush(stdout);
                while (ra && nbk < 80) {
                    lam_new *= (1.0 - back);
                    its += solve(lam_new, 1, &err, &ra);
                    nbk++; n_backoff++;
                    printf("  backoff %d lam %.5f nsep %d runaway %d t %.0f\n", nbk, lam_new, count_sep(), ra, omp_get_wtime() - T0);
                    fflush(stdout);
                }
            }
            nsep = count_sep();
            ncl = clusters(&tx, &ty, &nmain);
        }
        if (ca_on) {                                 /* drv_ghu19: crack-aware supports, re-solve at the same load */
            for (int nca = 0; nca < 10; nca++) {
                count_sep();
                int ch = ca_update();
                if (!ch) break;
                n_ca_updates++; n_ca_changed += ch;
                eval_state();
                its += solve(lam_new, 1, &err, &ra);
                printf("  crack-aware %d: %d ghost supports changed, lam %.5f nsep %d runaway %d t %.0f\n", nca + 1, ch, lam_new,
                       count_sep(), ra, omp_get_wtime() - T0);
                fflush(stdout);
                while (ra && nbk < 80) {
                    lam_new *= (1.0 - back);
                    its += solve(lam_new, 1, &err, &ra);
                    nbk++; n_backoff++;
                    printf("  backoff %d lam %.5f nsep %d runaway %d t %.0f\n", nbk, lam_new, count_sep(), ra, omp_get_wtime() - T0);
                    fflush(stdout);
                }
            }
            nsep = count_sep();
            if (kmode) ncl = clusters(&tx, &ty, &nmain);
        }
        lam = lam_new; stepc++;
        int nnew = 0;
        for (int64_t b = 0; b < nb; b++) {
            int p = pairid[b];
            if (!sepf[p] || evstep[p] >= 0) continue;
            evstep[p] = stepc; nnew++;
            const double *n = bn + 3 * b; int i = own[b];
            double xm = X[3 * i] - 0.5 * n[0] * bd0[b], ym = X[3 * i + 1] - 0.5 * n[1] * bd0[b];
            double zm = fmod(X[3 * i + 2] - 0.5 * n[2] * bd0[b], Lz); if (zm < 0) zm += Lz;
            fprintf(fev, "%d %.6f %d %.4f %.4f %.4f %d %d %d\n", stepc, lam, p, xm, ym, zm, shl[b], flag[b] & 1, i);
            if (!kmode) {
                if (fabs(ym - y0c) > 0.5 * Hd - 7.0) stop = 2;
                if (xm >= Wd - 4.0) stop = 3;
            }
        }
        if (kmode) {                                 /* drv_px stop rules in K mode (all currently separated pairs) */
            if (getenv("GH_MIXED_T")) { if (mixed_front_coverage() >= 0.8) stop = 1; } else if (tx >= Wd - 22.0) stop = 1;
            for (int p = 0; p < npid && !stop; p++) {
                if (!sepf[p]) continue;
                if (fabs(pym_[p] - y0c) > 0.5 * Hd - 7.0) stop = 2;
                else if (pxm_[p] >= Wd - 7.0) stop = 3;
            }
        }
        fflush(fev);
        /* momentum check: net reaction on the prescribed particles (zero for a momentum-conserving model in equilibrium;
           force-based ghost coupling: spurious net force) and the total |reaction| for scale */
        double Rn[3] = {0, 0, 0}, Rabs = 0;
        for (int64_t k = 0; k < 3 * N; k++) if (fixd[k]) { Rn[k % 3] += fint[k]; Rabs += fabs(fint[k]); }
        fprintf(fh, "%d %.6f %d %d %d %.17e %.10e %d %ld %.1f %.3f %.3f %.3f %.3f %d %d %d %.6e %.6e %.6e %.6e\n", stepc, lam, nsep, nnew, its, err,
                energy_acc, nbk, n_newton, omp_get_wtime() - T0, tx, ty, kxc, kyc, nrc, nmain, ncl, Rn[0], Rn[1], Rn[2], Rabs);
        fflush(fh);
        printf("step %d lam %.5f nsep %d new %d its %d err %.1e back %d energy %.10e tip (%.2f,%.2f) centre (%.2f,%.2f) rc %d main %d clus %d"
               " dt %.0f t %.0f\n", stepc, lam, nsep, nnew, its, err, nbk, energy_acc, tx, ty, kxc, kyc, nrc, nmain, ncl,
               omp_get_wtime() - ts, omp_get_wtime() - T0);
        fflush(stdout);
        if (stop) printf("stop reason %d\n", stop);
        if (jump && nnew > 0) { n_jump++; printf("jump accepted at lam %.5f: %d new separations\n", lam, nnew); }
        if (nnew > 0) nlive = 0; else if (nbk > 0) nlive++;
        if ((nlive >= 2) != cap_relax) {
            cap_relax = nlive >= 2;
            printf("livelock breaker %s (load steps backed off without new separations: %d)\n", cap_relax ? "on" : "off", nlive);
        }
        ckpt_write(argv[2], lam, step, stepc, first_sep, refined, nlive, stop, evstep);
    }
    printf("RESULT cap_relaxed_solves=%ld jumps_accepted=%ld ca_updates=%ld ca_changed=%ld enriched=%ld enriched_fallback=%ld (cap %ld cond %ld)\n", n_cap_relaxed, n_jump, n_ca_updates, n_ca_changed, n_enr, n_enr_fb, n_enr_cap, n_enr_cond);
    printf("RESULT done final lam=%.5f nsep=%d steps=%d solves=%ld factorisations=%ld cgs_reuse=%ld relax_steps=%ld rejects=%ld backoffs=%ld "
           "cg_its=%ld switches=%ld exact_in_tn=%ld flow_steps=%ld energy_tn=%ld t_solve=%.0f t_assemble=%.0f time=%.1f s stop=%d\n",
           lam, nsep, stepc, n_newton, n_fact, n_cgs_ok, n_relax, n_reject, n_backoff, n_cg, n_switch, n_exact_in_tn, n_flow, n_etn, t_fact, t_asm,
           omp_get_wtime() - T0, stop);
    fclose(fh); fclose(fev);
    return 0;
}

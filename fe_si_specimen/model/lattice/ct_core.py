"""
ct_core.py -- crack-tip ground-truth (GT) validation of the 3D BCC LPM replica against the NEP alpha-Fe potential
(Xu et al. 2026, arXiv:2605.24880).  New file; imports (never modifies) bc_core / pc_core / cp_core / gt_fe_kcalc.

Contents
  1. NEP property sets (0 K Table 1; 300 K surface free energies of Table 2) and the DFT ideal strengths that are KEPT
     for the Rankine thresholds (NEP ideal strengths are not published) -> explicit property MIXING.
  2. fit_thresholds(): strain-Rankine thresholds e1 ({100},{111}) and e2 ({110}) re-fitted so that the NEP-elastic LPM
     reproduces the DFT <100> (Clatterbuck 2003: 12.6 GPa) and <110> (Liu 2009: 32.7 GPa) ideal tensile strengths.
  3. calib_soft(): per-bond softening energies g1, g2 (pc_core criterion 'soft') calibrated to 2*gamma{100}, 2*gamma{110}
     of the chosen NEP set (particle = atom, a = a_NEP = 2.835 A).
  4. Anisotropic (Stroh) K-field displacement u(r,theta; K_I, K_II, K_III) -> K-controlled boundary condition.
  5. KCrack: cylindrical (disc) specimen, periodic along the crack front, straight crack along -x ending at the disc
     centre; outer shell of particles prescribed to the anisotropic K-field (applied K = load factor lam, GPa*sqrt(a)).
     Same particle-level cleavage (strain Rankine + 2gamma softening) and CPLPM machinery as cp_core.CPCrack.
     Local K at the tip is measured by least-squares fitting of the particle displacements in an annulus to the
     K_I, K_II, K_III fields + rigid translation + in-plane rotation.
  6. Deterministic crack-tip emission criteria (EmissionCriterion): when the local K reaches the emission condition
     before the crack has cleaved, CP is switched on (low CRSS tau_e) for the Rice-easiest emission slip system(s) in a
     one-plane band of tip particles along the slip trace (and its mirror plane), so the tip can slip/blunt.
       'rice'  : athermal Rice 1992 (anisotropic Stroh form), emit when K_loc >= K_Ie
       'rb'    : thermally activated Rice-Beltz: Q3d(K) = s0 b * m (o/2) b^2 (1 - K/K_Ie)^(3/2) * (1 - T/Tm),
                 emit when Q3d(K_loc) <= n kB T      (closed form m = 0.287, exponent 3/2: Rice & Beltz 1994 as
                 quoted in Zhao 2026, arXiv:2609.30776 eq. 25; (1 - T/Tm): Zhu et al. 2008 PRL, ibid. eq. 37;
                 o/2 = anisotropic energy factor of the emitted dislocation, equals mu/(1-nu) for an isotropic edge)
       'beta'  : one-parameter calibrated: emit when K_loc >= beta * K_Ie
Units: particle lattice constant a = 1 (= a_NEP), GPa.  K [GPa sqrt(a)] * KCONV = K [MPa sqrt(m)].
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import itertools, time, json
import numpy as np
import scipy.sparse as sp
from bc_core import S3, BV, BSH, params, compliance, unit, BCCModel, miller_frame, lattice_period
from pc_core import Criterion, sep_energy, t33, pvec, sites, poshash, compl_strain, uni, homog_lambda, fam_normals
from cp_core import CPCrack, slip_table
import gt_fe_kcalc as gk

# ------------------------------------------------------------------------------------------- property sets
A_NEP = 2.835e-10                                  # m, NEP lattice constant (Xu Table 1)
KCONV = 1e3*np.sqrt(A_NEP)                         # GPa sqrt(a) -> MPa sqrt(m)
GPA_A = 1e9*A_NEP                                  # J/m^2 per (GPa * a)
NEP_C = (250.7, 123.8, 98.7)                       # GPa (Xu Table 1, 0 K)
OLD_C = (236.0, 140.0, 116.0)                      # previous replica (Meng 2021)
GS = {'0K': {'100': 2.502, '110': 2.356, '111': 2.707, '112': 2.599},     # Xu Table 1 (0 K)
      '300K': {'100': 2.39, '110': 2.26}}                                   # Xu Table 2 (300 K surface free energy)
GUS = {'0K': {'110': 0.99, '112': 1.11}, '300K': {'110': 0.99, '112': 1.12}}
# DFT ideal strengths KEPT for the Rankine thresholds (NEP values not available) -> mixing NEP elasticity/gamma + DFT strength
DFT_STRENGTH = {'t100': 12.6,      # Clatterbuck, Chrzan, Morris 2003 (PAW), <001> Bain-path tensile, GPa
                't110': 32.7,      # Liu et al. 2009 (Cerny & Pokluda 2010: 33.0), GPa
                't111': 27.3,      # held out (Friak 2003; Cerny 27.7)
                's110': 7.8, 's112': 7.2}   # Clatterbuck 2003 ideal shear (used only for the 'ideal' background CP)
# NEP MD ground truth (Xu 2026 Table 2, pure Fe, 300 K) and NEP-based analytical K (Xu)
GT = {'(100)[010]': dict(out='cleave', K_MD=0.97, K_IG=0.98, K_Ie=1.75),
      '(100)[011]': dict(out='cleave', K_MD=0.98, K_IG=0.99, K_Ie=2.00),
      '(110)[001]': dict(out='cleave', K_MD=1.02, K_IG=0.95, K_Ie=1.60),
      '(110)[1-10]': dict(out='emit', K_MD=1.02, K_IG=1.00, K_Ie=1.36)}
CASES4 = ['(100)[010]', '(100)[011]', '(110)[001]', '(110)[1-10]']
TAGS = {'(100)[010]': 'A', '(100)[011]': 'B', '(110)[001]': 'C', '(110)[1-10]': 'D'}
KB = 8.617333e-5                                   # eV/K
EV = 1.602176634e-19


def nep_params():
    return params(*NEP_C)


def fit_thresholds(C=NEP_C, t100=DFT_STRENGTH['t100'], t110=DFT_STRENGTH['t110']):
    """strain-Rankine thresholds reproducing the given <100>, <110> ideal tensile stresses with elasticity C."""
    p = params(*C)
    e = compl_strain(uni((1, 0, 0))[None], p)[0]
    e1 = t100*e[0, 0]
    e110 = compl_strain(uni((1, 1, 0))[None], p)[0]; n = unit((1, 1, 0))
    e2 = t110*(n @ e110 @ n)
    return dict(e1=float(e1), e2=float(e2))


def fit_thresholds3(C=NEP_C, t100=DFT_STRENGTH['t100'], t110=DFT_STRENGTH['t110'], t111=DFT_STRENGTH['t111']):
    """3-threshold variant: separate {111} threshold e3 fitted to the DFT <111> strength (with NEP elasticity the
    <100>/<111> equal-axial-strain coincidence of the PC report no longer holds)."""
    d = fit_thresholds(C, t100, t110)
    p = params(*C)
    e111 = compl_strain(uni((1, 1, 1))[None], p)[0]; n = unit((1, 1, 1))
    d['e3'] = float(t111*(n @ e111 @ n))
    return d


def make_crit(thr, kind='soft'):
    """pc_core strain-Rankine criterion; if thr has 'e3' the {111} planes get their own threshold."""
    c = Criterion(kind, dict(e1=thr['e1'], e2=thr['e2']))
    if 'e3' in thr:
        c.thr = np.where(c.fam == '111', thr['e3'], c.thr)
    return c


def lpm_cubic_constants(p):
    """C11, C12, C44 of the bulk LPM lattice (linear, paper mapping) from homogeneous strains."""
    from bc_core import homog_state
    out = {}
    for name, E in (('C11', np.diag([1e-6, 0, 0])), ('C44', np.array([[0, 0, 0], [0, 0, 1e-6], [0, 1e-6, 0]]))):
        _, sig, _, _ = homog_state(np.eye(3) + E, p, np.ones(14, bool), nonlinear=False)
        if name == 'C11':
            out['C11'] = sig[0, 0]/1e-6; out['C12'] = sig[1, 1]/1e-6
        else:
            out['C44'] = sig[1, 2]/2e-6
    return out


def calib_soft(p, thr, gs, iters=8, x0=None, verbose=True):
    """per-bond envelope energies g = (g1, g2) [Kn L0^2 units] so that the rigid-separation energy of the 'soft'
    criterion equals 2 gamma{100}, 2 gamma{110} (particle = atom, a = a_NEP)."""
    Kn, L = p['Kn'], p['L']
    target = np.array([2*gs['100'], 2*gs['110']])/GPA_A
    cs = Criterion('soft', thr)
    x = np.array([2.72/(Kn[0]*L[0]**2), 3.43/(Kn[1]*L[1]**2)]) if x0 is None else np.array(x0, float)
    hist = []
    for it in range(iters):
        G = np.array([sep_energy(m, cs, p, soft=dict(g=x))['Gamma'] for m in ((1, 0, 0), (1, 1, 0))])
        hist.append((x.tolist(), G.tolist()))
        if verbose: print('soft calib', it, x, G*GPA_A, 2*np.array([gs['100'], gs['110']]), flush=True)
        if np.abs(G/target - 1).max() < 2e-3: break
        J = np.zeros((2, 2))
        for j in range(2):
            dx = x.copy(); dx[j] *= 1.05
            Gj = np.array([sep_energy(m, cs, p, soft=dict(g=dx))['Gamma'] for m in ((1, 0, 0), (1, 1, 0))])
            J[:, j] = (Gj - G)/(dx[j] - x[j])
        x = x + np.linalg.solve(J, target - G)
    return x, hist


# --------------------------------------------------------------------------------- anisotropic K-field (Stroh)
def stroh_frame(C, R):
    Ct = gk.C4(*C, R)
    p, A, B = gk.stroh(Ct)
    return p, A, B, Ct


def kfield_disp(C, R, x, y, k):
    """displacements (n,3) of the anisotropic near-tip field, crack along -x, tip at origin, k = (K_II, K_I, K_III)
    [GPa sqrt(a)], x,y [a].  u = sqrt(2r/pi) Re[A <sqrt(cos th + p_a sin th)> B^-1 k]."""
    p, A, B, _ = stroh_frame(C, R)
    r = np.hypot(x, y); th = np.arctan2(y, x)
    z = np.cos(th)[:, None] + p[None, :]*np.sin(th)[:, None]        # (n,3)
    q = np.linalg.solve(B, np.asarray(k, complex))                  # (3,)
    u = np.real((np.sqrt(z)*q[None, :]) @ A.T)                       # (n,3)
    return np.sqrt(2*r/np.pi)[:, None]*u


def lambda22(C, R):
    L, _, _, _ = gk.Lam(gk.C4(*C, R))
    return L


# ---------------------------------------------------------------------------------------- emission systems
def rice_table(case, C, gs, gus):
    return gk.analyze(case, C, gs, gus)


def emission_systems(case, C, gus, Rm):
    """Rice-easiest emission system (anisotropic K_Ie) and its mirror (theta -> -theta) as cp slip-table indices."""
    r = gk.analyze(case, C, {'100': 1.0, '110': 1.0}, gus)['best_overall']
    ncp, scp, fam, phys = slip_table('48')
    ez = np.array([0, 0, 1.0])
    th0 = np.radians(r['theta'])
    out = []
    for sgn in (1, -1):                                   # upper plane and its mirror (y -> -y)
        tvec = np.array([np.cos(th0), sgn*np.sin(th0), 0.0]); nvec = np.cross(ez, tvec)
        found = []
        for a in range(len(fam)):
            if fam[a] != r['fam']: continue
            nsa = R_apply(Rm, ncp[a]); ssa = R_apply(Rm, scp[a])
            if abs(nsa @ ez) > 1e-8 or abs(abs(nsa @ nvec) - 1) > 1e-6: continue
            phi = np.degrees(np.arctan2(abs(ssa @ ez), abs(ssa @ tvec)))
            if abs(phi - r['phi']) > 0.2: continue
            found.append(a)
        out.append(dict(sign=sgn, theta=float(np.degrees(np.arctan2(sgn*np.sin(th0), np.cos(th0)))), idx=found))
    return r, out


def R_apply(Rm, v):
    return Rm @ unit(v)


class EmissionCriterion:
    """deterministic crack-tip emission criteria.  K's in MPa sqrt(m).
    kind: 'none' | 'rice' | 'rb' | 'beta'.  K_Ie: anisotropic Rice value for the case (property set chosen by caller).
    rb: Q(K) = E0 (1 - K/K_Ie)^1.5 (1 - T/Tm),  E0 = s0 * m * (o/2) * b^3  [eV];  emit when Q <= n kB T."""
    def __init__(self, kind, K_Ie, o=None, b=None, s0=1.0, m=0.287, T=300.0, Tm=1811.0, n=27.5, beta=0.75):
        self.kind, self.K_Ie, self.o, self.b, self.s0, self.m, self.T, self.Tm, self.n, self.beta = \
            kind, K_Ie, o, b, s0, m, T, Tm, n, beta
        if kind == 'rb':
            self.E0 = s0*m*(o/2)*1e9*b**3/EV        # o in GPa, b in m -> eV
        self.K_e = self.emission_K()

    def Q(self, K):
        x = np.clip(1 - np.asarray(K)/self.K_Ie, 0, None)
        return self.E0*x**1.5*(1 - self.T/self.Tm)

    def emission_K(self):
        if self.kind == 'none': return np.inf
        if self.kind == 'rice': return self.K_Ie
        if self.kind == 'beta': return self.beta*self.K_Ie
        if self.kind == 'rb':
            q = self.n*KB*self.T/(self.E0*(1 - self.T/self.Tm))
            return self.K_Ie*(1 - q**(2.0/3.0)) if q < 1 else 0.0
        raise ValueError(self.kind)

    def ratio(self, K):
        return K/self.K_e if np.isfinite(self.K_e) else 0.0

    def describe(self):
        d = dict(kind=self.kind, K_Ie=self.K_Ie, K_e=self.K_e)
        if self.kind == 'rb':
            d.update(E0_eV=self.E0, s0=self.s0, m=self.m, T=self.T, Tm=self.Tm, n=self.n, o_GPa=self.o, b_m=self.b)
        if self.kind == 'beta': d['beta'] = self.beta
        return d


def energy_factor_o(case, C, gus):
    """o = s.Lambda'^-1.s of the Rice-easiest system (GPa), cf. gt_fe_kcalc."""
    r = gk.analyze(case, C, {'100': 1.0, '110': 1.0}, gus)['best_overall']
    return r['o'], r


# ------------------------------------------------------------------------------------------ K-controlled crack
class KCrack(CPCrack):
    """disc specimen (radius Rd, periodic along the front z), crack on y = y0 for x < xc, outer shell (thickness
    `shell`) prescribed to the anisotropic mode-I K-field of unit K centred at (xc, y0): u_bc = lam * u_K.
    Particles within `prot` of the shell are protected (no cleavage, no CP).  Cleavage: pc 'soft' criterion on the
    elastic LSQ particle strain (as cp_core.CPCrack).  CP: only where switched on by the emission criterion
    (cp_seed) or everywhere (background CP dict)."""

    def __init__(self, case, C, crit, soft, Rd=20.0, shell=1.5, prot=4.0, noise=2e-3, seed=0, kg_rel=1e-7,
                 cp_bg=None, nper=None, cut_shift=0.0, e0_floor=None):
        plane, front = gk.CASES[case]
        self.e0_floor = e0_floor
        Rm = miller_frame(plane, front)
        p = params(*C)
        per = lattice_period(front)
        nper = nper or int(np.ceil(2.06/per)); Lz = per*nper
        X = sites(Rm, (-Rd - 2, -Rd - 2, 0), (Rd + 2, Rd + 2, Lz))
        ys = np.unique(np.round(X[:, 1], 6)); k = np.searchsorted(ys, 0.0)
        y0 = 0.5*(ys[k - 1] + ys[k]); dsp = ys[k] - ys[k - 1]
        # crack-plane crossing bond midpoints along x (to centre the tip between two of them)
        X0 = X[np.abs(X[:, 1] - y0) < 3]
        md0 = BCCModel(X0, Rm, p, Lz=Lz)
        P0 = md0.npair
        cr0 = (X0[md0.I[:P0], 1] - y0)*(X0[md0.J[:P0], 1] - y0) < 0
        xm0 = np.unique(np.round(0.5*(X0[md0.I[:P0], 0] + X0[md0.J[:P0], 0])[cr0], 6))
        j = np.searchsorted(xm0, 0.0)
        xc = 0.5*(xm0[j - 1] + xm0[j])
        r = np.hypot(X[:, 0] - xc, X[:, 1] - y0)
        X = X[r <= Rd + 1e-9]
        self.md = md = BCCModel(X, Rm, p, Lz=Lz)
        self.R, self.plane, self.front, self.Lz, self.p, self.Cel, self.case = Rm, plane, front, Lz, p, C, case
        self.W = self.H = 2*Rd; self.Rd = Rd
        N = md.N; P = md.npair
        self.y0, self.dsp, self.xc = y0, dsp, xc
        Xi = X[md.I[:P]]; Xj = X[md.J[:P]]
        cross = (Xi[:, 1] - y0)*(Xj[:, 1] - y0) < 0
        xm = 0.5*(Xi[:, 0] + Xj[:, 0])
        self.a0 = xc
        md.alive = np.ones(P)
        md.alive[cross & (xm < xc + cut_shift)] = 0.0
        rr = np.hypot(X[:, 0] - xc, X[:, 1] - y0); self.rr = rr
        bc = rr > Rd - shell
        fixed = np.concatenate([3*np.where(bc)[0] + c for c in range(3)])
        uK = kfield_disp(C, Rm, X[bc, 0] - xc, X[bc, 1] - y0, (0.0, 1.0, 0.0))
        uf = np.concatenate([uK[:, c] for c in range(3)])
        o = np.argsort(fixed); self.fixed = fixed[o]; self.uf = uf[o]
        self.free = np.ones(3*N, bool); self.free[self.fixed] = False
        self.protp = rr > Rd - shell - prot
        self.protb = self.protp[md.I[:P]] | self.protp[md.J[:P]]
        self.xm = xm; self.ym = 0.5*(Xi[:, 1] + Xj[:, 1])
        self.thrscale = 1 + noise*poshash(np.column_stack([X[:, 0], X[:, 1], np.mod(X[:, 2], Lz)]), seed)
        self.crit = crit; crit.setup(Rm)
        self.used = np.zeros((N, len(crit.thr)), bool)
        self.kg = kg_rel*p['Kn'][0]
        order = np.argsort(md.I, kind='stable'); self.adj_ptr = np.searchsorted(md.I[order], np.arange(N + 1))
        self.adj = order
        self.vij = -md.d
        self.Pv = pvec(md.n)
        nb = md.nb
        rows = ((6*md.I)[:, None] + np.arange(6)[None, :]).ravel()
        self.Q = sp.csr_matrix((self.Pv.ravel(), (rows, np.repeat(np.arange(nb), 6))), shape=(6*N, nb))
        self.Ainv = np.zeros((N, 6, 6)); self._update_A(np.arange(N))
        self.soft = soft; self.nteeth = 4
        self.s_state = np.ones(P); self.tooth = np.full(P, -1)
        self.e0 = np.zeros(P); self.uu = np.zeros(P); self.nt = np.zeros(P, int)
        self.events = []; self.broken = []; self.pfail = []
        self._factor()
        self.cp_on = cp_bg is not None
        base = dict(slip='48', p=50.0, eta=1.0, dt=1.0, h0=0.0, maxloop=10)
        if self.cp_on:
            self.cp_setup(Rm, dict(base, **cp_bg), active=~self.protp)
        else:
            self.cp_setup(Rm, dict(base, tau={'110': 1e9, '112': 1e9}), active=np.zeros(N, bool))
        # K-fit basis (annulus) prepared lazily
        self._kfit_cache = {}

    # ------------------------------------------------------------------------ local K by displacement fitting
    def kfit_basis(self, xt, rin, rout):
        key = (round(xt, 6), rin, rout)
        if key in self._kfit_cache: return self._kfit_cache[key]
        X = self.md.X
        x = X[:, 0] - xt; y = X[:, 1] - self.y0
        r = np.hypot(x, y)
        sel = np.where((r >= rin) & (r <= rout) & ~self.protp)[0]
        cols = []
        for k in ((0, 1.0, 0), (1.0, 0, 0), (0, 0, 1.0)):
            cols.append(kfield_disp(self.Cel, self.R, x[sel], y[sel], k).ravel())
        n = len(sel)
        for c in range(3):
            t = np.zeros((n, 3)); t[:, c] = 1.0; cols.append(t.ravel())
        rot = np.column_stack([-y[sel], x[sel], np.zeros(n)]); cols.append(rot.ravel())
        Bm = np.column_stack(cols)
        self._kfit_cache[key] = (sel, Bm)
        return sel, Bm

    def local_K(self, u, xt=None, rin=4.0, rout=None):
        """(K_I, K_II, K_III) in GPa sqrt(a) and rms residual, fitted on the annulus rin <= r <= rout around (xt, y0)."""
        xt = self.xc if xt is None else xt
        rout = rout or min(0.6*self.Rd, self.Rd - 6.0)
        sel, Bm = self.kfit_basis(xt, rin, rout)
        U = u.reshape(-1, 3)[sel].ravel()
        c, *_ = np.linalg.lstsq(Bm, U, rcond=None)
        res = U - Bm @ c
        return np.array([c[0], c[1], c[2]]), float(np.sqrt(np.mean(res**2))/max(1e-30, np.sqrt(np.mean(U**2))))

    # ------------------------------------------------------------------------ emission seeding
    def seed_band(self, systems, tau_e, width=0.75, length=None):
        """switch on CP (CRSS tau_e) for the given emission slip systems in the particles of a one-plane band along
        each slip trace starting at the crack tip.  systems: list of dict(theta (deg), idx (cp indices))."""
        X = self.md.X
        length = length or (self.Rd - 6.0)
        xt = self.tip_x()
        x = X[:, 0] - xt; y = X[:, 1] - self.y0
        band_all = np.zeros(self.md.N, bool)
        for sysd in systems:
            if not sysd['idx']: continue
            th = np.radians(sysd['theta'])
            t = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
            s_al = x*t[0] + y*t[1]; d = x*nrm[0] + y*nrm[1]
            band = (np.abs(d) <= width) & (s_al >= -0.5) & (s_al <= length) & ~self.protp
            band_all |= band
            ii = np.where(band)[0]
            for a in sysd['idx']:
                self.g_n[ii, a] = tau_e
            self.cp_active[ii] = True
        self.band = band_all
        return int(band_all.sum())

    # ------------------------------------------------------------------------ main run (adapted from run_cp)
    def run_k(self, emit=None, emit_systems=None, tau_e=0.5, lam_max=None, dlam_fac=0.01, max_sub=6000,
              adv_stop=4.0, band=0.002, over_tol=0.005, tmax=3600.0, verbose=False, emit_until_adv=0.01,
              rin=4.0, rout=None):
        """monotonic K loading.  lam = applied K_I [GPa sqrt(a)].  emit: EmissionCriterion (K in MPa sqrt m) or None."""
        t0 = time.time()
        md = self.md; P_ = md.npair; f = self.free
        xu = self.solve_rhs(self.b0)
        uu = np.zeros(3*md.N); uu[self.fixed] = self.uf; uu[f] = xu
        rp, kP, rb, _ = self.ratios(uu, np.zeros(md.nb))
        lam_cl0 = float(1.0/rp.max()); self.lam_cl0 = lam_cl0
        Kunit, res_unit = self.local_K(uu, rin=rin, rout=rout)
        self.Kunit = Kunit; self.kres_unit = res_unit
        lam_slip0 = np.inf
        if self.cp_on:
            sig_u = self.stress_from(md.B @ uu); rss = sig_u @ self.P.T
            with np.errstate(divide='ignore'):
                ls = np.where(rss > 1e-14, self.g_n/rss, np.inf).min(1)
            ls[~self.cp_active] = np.inf; lam_slip0 = float(ls.min())
        self.lam_slip0 = lam_slip0
        Ke_model = emit.K_e/KCONV if (emit is not None and np.isfinite(emit.K_e)) else np.inf
        lam = 0.97*min(lam_cl0, lam_slip0, Ke_model/max(Kunit[0], 1e-12))
        lam_max = lam_max or 3.0*lam_cl0
        u, info = self.equilibrate(lam, x0=lam*xu)
        self.commit()
        dlam = dlam_fac*lam_cl0; dmin = 2e-4*lam_cl0; dmaxs = 0.03*lam_cl0
        hist = []; first_fail = None; emitted = None; nsub = 0
        status = 'lam_max'
        while lam < lam_max:
            if time.time() - t0 > tmax:
                status = 'time'; break
            snap = self.snapshot(); xsave = u[f].copy()
            lam_try = min(lam + dlam, lam_max)
            u, info = self.equilibrate(lam_try, x0=u[f]*(lam_try/lam))
            rp, kP, rb, e = self.ratios(u, self.st_cur[0])
            rmax = max(rp.max(), rb.max() if len(rb) else 0.0)
            adv = self.tip_x() - self.a0
            Kl, kres = self.local_K(u, xt=self.tip_x(), rin=rin, rout=rout)
            er = emit.ratio(Kl[0]*KCONV) if (emit is not None and emitted is None and adv < emit_until_adv) else 0.0
            if (rmax > 1 + over_tol or er > 1 + over_tol) and dlam > dmin:
                self.restore(snap); u = np.zeros(3*md.N); u[self.fixed] = lam*self.uf; u[f] = xsave
                dlam = max(dlam/2, dmin); continue
            lam = lam_try
            self.commit()
            if er >= 1.0 and emitted is None:
                nb_ = self.seed_band(emit_systems, tau_e)
                emitted = dict(lam=lam, K_loc=float(Kl[0]*KCONV), K_app=float(lam*KCONV), nband=nb_,
                               adv=float(adv), nfail=len(self.pfail))
                u, info = self.equilibrate(lam, x0=u[f]); self.commit()
                rp, kP, rb, e = self.ratios(u, self.p_n)
                rmax = max(rp.max(), rb.max() if len(rb) else 0.0)
            k_sub = 0
            while rmax >= 1.0 and nsub < max_sub:
                sel_p = np.where(rp >= max(1.0, rmax/(1 + band)))[0]
                sel_b = np.where(rb >= max(1.0, rmax/(1 + band)))[0]
                changed = []
                pe = self.pair_elastic_strain(u, self.p_n)
                for i in sel_p:
                    k = kP[i]
                    self.used[i, :] = True
                    bl = self.halfspace(i, self.crit.Ns[k], e)
                    self.pfail.append((len(hist), int(i), str(self.crit.fam[k]), int(k), len(bl)))
                    if first_fail is None:
                        first_fail = dict(lam=lam, particle=int(i), plane=str(self.crit.fam[k]), x=md.X[i].tolist())
                    for b in bl:
                        if self.tooth[b] >= 0: continue
                        # reference (softening-onset) strain of the bond: PC/CP replica floor 0.25*e1 ('floor'
                        # = None); variant F: floor = threshold of the plane the particle picked (short tail)
                        e0 = max(pe[b], 0.25*self.crit.par['e1'] if self.e0_floor is None
                                 else self.e0_floor*self.crit.thr[k])
                        ush = self.soft['g'][md.sh[b]]/e0
                        if e0 >= ush:
                            changed.append((b, 0.0))
                        elif pe[b] < e0:          # variant F: armed, still elastic until its strain reaches e0
                            self.e0[b] = e0; self.uu[b], self.nt[b] = self.equiv_u(e0, ush); self.tooth[b] = 0
                        else:
                            self.e0[b] = e0; self.uu[b], self.nt[b] = self.equiv_u(e0, ush); self.tooth[b] = 1
                            self.s_state[b] = float(self.s_k(e0, self.uu[b], 1, self.nt[b]))
                            changed.append((b, np.sqrt(self.s_state[b])))
                for b in sel_b:
                    if any(c[0] == b for c in changed): continue
                    self.tooth[b] += 1
                    snew = float(self.s_k(self.e0[b], self.uu[b], self.tooth[b], self.nt[b]))
                    if snew <= 1e-12: snew = 0.0
                    self.s_state[b] = snew
                    changed.append((b, np.sqrt(snew)))
                if not changed: break
                if self.ncol + 2*len(changed) > 400:
                    for b, mn in changed: md.alive[b] = mn
                    self._factor()
                else:
                    self._set_many(changed)
                newly = [b for b, mn in changed if mn == 0.0]
                for b in newly: self.broken.append((len(hist), b))
                self._update_A(np.concatenate([[md.I[b], md.J[b]] for b, _ in changed]))
                self.cp_refresh()
                u, info = self.equilibrate(lam, x0=u[f]); self.commit()
                rp, kP, rb, e = self.ratios(u, self.p_n)
                rmax = max(rp.max(), rb.max())
                nsub += 1; k_sub += 1
                if self.tip_x() - self.a0 >= adv_stop: break
            tip = self.tip_x()
            Kl, kres = self.local_K(u, xt=tip, rin=rin, rout=rout)
            soft_n = int(((self.tooth >= 1) & (md.alive > 0)).sum())
            # process-zone extent: softening (not yet broken) bonds crossing the crack plane ahead of the tip
            sb = np.where((self.tooth >= 1) & (md.alive > 0))[0]
            pz = float(self.xm[sb].max() - tip) if len(sb) else 0.0
            hist.append(dict(lam=lam, K_app=lam*KCONV, KI_loc=float(Kl[0]*KCONV), KII_loc=float(Kl[1]*KCONV),
                             KIII_loc=float(Kl[2]*KCONV), kres=kres, adv=tip - self.a0, nfail=len(self.pfail),
                             nbroken=len(self.broken), nsoft=soft_n, pz=pz, npl=int(self.ever_plastic.sum()),
                             slipmax=float(self.slip_tot.max()), it=info['it'], conv=bool(info['conv']), nsub=k_sub,
                             t=time.time() - t0))
            if verbose and (len(hist) % 10 == 0 or k_sub):
                h = hist[-1]
                print(f"step {len(hist)} K {h['K_app']:.3f} Kloc {h['KI_loc']:.3f} adv {h['adv']:.2f} nfail {h['nfail']} "
                      f"soft {soft_n} pz {pz:.1f} npl {h['npl']} slip {h['slipmax']:.3f} it {info['it']} sub {k_sub} "
                      f"t {time.time() - t0:.0f}s", flush=True)
            if tip - self.a0 >= adv_stop:
                status = 'advanced'; break
            if nsub >= max_sub:
                status = 'max_sub'; break
            if k_sub == 0 and info['it'] < 8:
                dlam = min(dlam*1.3, dmaxs)
        self.hist = hist; self.status = status; self.first_fail = first_fail; self.emitted = emitted
        self.u_cur = u
        self.runtime = time.time() - t0
        return hist


def _tip_x_cross(self):
    """crack-tip x: furthest fully separated FIRST-shell bond that crosses the crack plane (falls back to a0)."""
    md = self.md; P_ = md.npair
    if not hasattr(self, '_cross_pl'):
        Xi = md.X[md.I[:P_]]; Xj = md.X[md.J[:P_]]
        self._cross_pl = ((Xi[:, 1] - self.y0)*(Xj[:, 1] - self.y0) < 0) & (md.sh[:P_] == 0)
        pre = self._cross_pl & (self.xm < self.xc)
        self._delta0 = float(self.xc - self.xm[pre].max())       # tip offset beyond the last cut first-shell bond
    br = (np.asarray(md.alive) <= 0) & self._cross_pl
    return max(self.a0, float(self.xm[br].max()) + self._delta0) if br.any() else self.a0


KCrack.tip_x = _tip_x_cross
XPERIOD = {'(100)[010]': 1.0, '(100)[011]': np.sqrt(2), '(110)[001]': np.sqrt(2), '(110)[1-10]': 1.0}


def _ratios_armed(self, u, p):
    """as cp_core.CPCrack.ratios, but 'armed' bonds (tooth 0, variant F) also report e/e0 (onset of their first tooth)."""
    md = self.md; crit = self.crit
    e = self.elastic_strain_dir(u, p)
    eps = self.particle_strain(e)
    lamP, kP = crit.eval(None, eps, self.used)
    rp = np.where(np.isfinite(lamP), 1.0/np.maximum(lamP*self.thrscale, 1e-300), 0.0)
    rp[self.protp] = 0.0
    rb = np.zeros(md.npair)
    act = np.where((self.tooth >= 0) & (md.alive > 0))[0]
    if len(act):
        eb = self.pair_elastic_strain(u, p)[act]
        ek = self.e_k(self.e0[act], self.uu[act], self.tooth[act])
        rb[act] = np.where(eb > 0, eb/ek, 0.0)
    return rp, kP, rb, e


KCrack.ratios = _ratios_armed

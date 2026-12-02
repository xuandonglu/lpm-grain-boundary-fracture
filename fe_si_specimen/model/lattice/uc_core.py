"""
uc_core.py -- size convergence + strength study of the bond-level cohesive law (new file; imports, never modifies,
sc_core / ct_core / bc_core / gt_fe_kcalc).

Contents
  1. Anisotropic Williams (Stroh) eigenfunction basis of a traction-free straight crack,
         u_lam(q) = Re[ A <(x + p_a y)^lam> c ],  c = B^-1 q (half-integer lam),  c = B^-1 (i q) (integer lam),
     lam = -1/2, 0, 1/2, 1, 3/2, 2 (3 real components each).  lam = 1/2 columns are exactly ct_core.kfield_disp for
     unit (K_II, K_I, K_III); lam = -1/2 columns are d/dx of them, so the coefficient of the lam = -1/2 mode-I column
     is -K*delta_eff (delta_eff = tip shift of the far field).  Far-field fit -> K_far, delta_eff, T-type terms.
  2. UCDisc(SCDisc): K-field disc with
       * a general cohesive bond-force shape  f(x) = k0 x g(x/l),  psi = x g(x/l)  (multibody term follows the same
         normalised force shape, so it vanishes with separation), with the families
           'uber'  g = exp(-t)                               (= sc_core bond-UBER)
           'sexp'  g = exp(-t^n / n)                         (stretched exponential, n = 1 is UBER)
           'rfs'   g = (1 - 3 f t + f t^2) exp(-t)           (Rose-Ferrante-Smith cubic, f = 0 is UBER)
         phi(x) = int_0^x f, E_s = phi(inf) = k0 l^2 c(shape).  Harmonic in compression (k0).
       * optional harmonic outer region (cohesive law only for r < r_core) -> exactly linear far field
       * 'flexible' (multipole-corrected) boundary: u_B = K u_K + sum_lam<0 c_lam u_lam with the decaying-term
         coefficients re-fitted from the interior after every load step (iterated to self-consistency).
  3. kramp_uc: K ramp recording applied K, far-field K (Williams fit), delta_eff, local K, damage.
Units: a = 1 (NEP a0), GPa, K in GPa sqrt(a) internally.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import time, json, math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import gamma as Gfun
from scipy.integrate import quad
from sc_core import SCDisc, crossing, rigid_sep_curve, calib_bond, plane_law_params, UBER_DFT, FAM_OF
from ct_core import NEP_C, GS, kfield_disp, lambda22, stroh_frame, A_NEP, CASES4, TAGS, GT, KCONV
from bc_core import BV, BSH, params
import gt_fe_kcalc as gk

CASE_OF = {v: k for k, v in TAGS.items()}
LAMS = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
LAMS_X = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)     # extended basis (core multipoles + images)


# ------------------------------------------------------------------------------------ 1. Williams / Stroh basis
def wbasis(C, Rm, x, y, lams=LAMS):
    """(3n, 3*len(lams)) displacement basis; column order: for each lam, q = e_II, e_I, e_III."""
    p, A, B, _ = stroh_frame(C, Rm)
    Bi = np.linalg.inv(B)
    z = x[:, None] + p[None, :]*y[:, None]                         # (n,3) complex, Im p > 0
    cols = []
    for lam in lams:
        half = abs(lam - round(lam)) > 1e-9
        if lam == 0.5:
            fac = np.sqrt(2/np.pi); zl = np.sqrt(z)
        elif lam == -0.5:
            fac = 0.5*np.sqrt(2/np.pi); zl = 1/np.sqrt(z)
        else:
            fac = 1.0; zl = np.power(z, lam)
        for k in range(3):
            q = np.zeros(3, complex); q[k] = 1.0 if half else 1j
            c = Bi @ q
            u = fac*np.real((zl*c[None, :]) @ A.T)                  # (n,3)
            cols.append(u.ravel())
    return np.column_stack(cols)


def wfit(X, u, C, Rm, xc, y0, r1, r2, lams=LAMS, sel_extra=None):
    """least-squares Williams fit of the displacement u (3N) of particles with r1 <= r <= r2 around (xc, y0).
    Returns dict(K=(K_II,K_I,K_III), D=coef of lam=-1/2, delta=-D_I/K_I, coefs, res)."""
    x = X[:, 0] - xc; y = X[:, 1] - y0; r = np.hypot(x, y)
    m = (r >= r1) & (r <= r2)
    if sel_extra is not None: m &= sel_extra
    idx = np.where(m)[0]
    Bm = wbasis(C, Rm, x[idx], y[idx], lams)
    U = u.reshape(-1, 3)[idx].ravel()
    c, *_ = np.linalg.lstsq(Bm, U, rcond=None)
    res = float(np.sqrt(np.mean((U - Bm @ c)**2))/max(1e-30, np.sqrt(np.mean(U**2))))
    j = list(lams).index(0.5); K = c[3*j:3*j + 3]
    out = dict(K=K.tolist(), res=res, n=len(idx), coefs={str(l): c[3*i:3*i + 3].tolist() for i, l in enumerate(lams)})
    if -0.5 in lams:
        jm = list(lams).index(-0.5); D = c[3*jm:3*jm + 3]
        out['D'] = D.tolist(); out['delta'] = float(-D[1]/K[1]) if abs(K[1]) > 1e-30 else None
    return out


# ------------------------------------------------------------------------------------ 2. cohesive force shapes
def shape_g(kind, par):
    """returns g(t) (vectorised), g'(t), and c = int_0^inf t g(t) dt (energy factor E = k0 l^2 c)."""
    if kind == 'uber':
        g = lambda t: np.exp(-t); dg = lambda t: -np.exp(-t); c = 1.0
    elif kind == 'sexp':
        n = float(par)
        g = lambda t: np.exp(-t**n/n); dg = lambda t: -t**(n - 1)*np.exp(-t**n/n)
        c = n**(2/n - 1)*Gfun(2/n)
    elif kind == 'rfs':
        f = float(par)
        g = lambda t: (1 - 3*f*t + f*t**2)*np.exp(-t); dg = lambda t: (-3*f + 2*f*t - (1 - 3*f*t + f*t**2))*np.exp(-t)
        c = 1.0 + f*(6 - 6)  # int t(1-3ft+ft^2)e^-t = 1 - 6f + 6f = 1
    else:
        raise ValueError(kind)
    return g, dg, c


def phi_of(kind, par, t):
    """phi/(k0 l^2) = int_0^t s g(s) ds (vectorised via closed forms where available)."""
    t = np.asarray(t, float)
    if kind == 'uber':
        return 1 - (1 + t)*np.exp(-t)
    if kind == 'rfs':
        f = float(par)
        return 1 - (1 + t + f*t**3)*np.exp(-t)
    if kind == 'sexp':
        from scipy.special import gammainc
        n = float(par)
        # int_0^t s exp(-s^n/n) ds ; u = s^n/n -> s = (n u)^(1/n), ds = (n u)^(1/n - 1) du
        # = n^(2/n - 1) * gamma_lower(2/n, t^n/n)
        return n**(2/n - 1)*Gfun(2/n)*gammainc(2/n, t**n/n)
    raise ValueError(kind)


class Law:
    """per-shell cohesive bond law: kinds[s], pars[s], l[s]; k0[s] = 2 Kn_s (exact small-strain stiffness)."""

    def __init__(self, p, kinds, pars, ls):
        self.kinds = list(kinds); self.pars = [float(x) for x in pars]; self.l = np.asarray(ls, float)
        self.k0 = 2*np.asarray(p['Kn'], float)
        self.c = np.array([shape_g(k, q)[2] for k, q in zip(self.kinds, self.pars)])
        self.E = self.k0*self.l**2*self.c

    def phi(self, s, x):
        t = np.maximum(x, 0)/self.l[s]
        return np.where(x > 0, self.k0[s]*self.l[s]**2*phi_of(self.kinds[s], self.pars[s], t), 0.5*self.k0[s]*x**2)

    def psi(self, s, x):
        g, _, _ = shape_g(self.kinds[s], self.pars[s])
        t = np.maximum(x, 0)/self.l[s]
        return np.where(x > 0, x*g(t), x)

    def as_dict(self):
        return dict(kinds=self.kinds, pars=self.pars, l=self.l.tolist(), E=self.E.tolist(), k0=self.k0.tolist())


def rigid_sep(m, law, p, deltas):
    """exact rigid separation energy/area and traction (GPa) of plane normal m for a Law (multibody included)."""
    m = np.asarray(m, float); m = m/np.linalg.norm(m)
    b = BV*1.0; L0 = np.linalg.norm(b, axis=1); bm = b @ m
    pts = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)], float)
    pts = np.vstack([pts, pts + 0.5])
    hs = np.unique(np.round(pts @ m, 9)); dsp = np.min(np.diff(hs))
    rho_layer = 2*dsp
    K = int(np.ceil(np.abs(bm).max()/dsp)) + 1
    z_low = -dsp/2 - dsp*np.arange(K)
    T = p['T']; deltas = np.asarray(deltas, float)
    Epair = np.zeros_like(deltas); Emb = np.zeros_like(deltas)
    for z in z_low:
        cr = np.where((z + bm) > 0)[0]
        Ds = np.zeros((2, len(deltas)))
        for q in cr:
            c = bm[q]/L0[q]; x = deltas*c; s = BSH[q]
            Epair += rho_layer*law.phi(s, x)                # each crossing pair is counted once (its lower end)
            Ds[s] += law.psi(s, x)
        Emb += 2*rho_layer*0.5*T*np.sum(Ds**2, axis=0)     # lower particle + its mirror above
    E = Epair*1.0 + Emb
    return E, np.gradient(E, deltas)


# ------------------------------------------------------------------------------------ 3. disc with general law
def nd_order(X, idx, hw=1.01, leaf=48):
    """geometric nested dissection of the (quasi-2D) disc in x-y; separator half-width hw >= half the coupling range
    (multibody coupling reaches 2 second-shell bonds = 2a)."""
    if len(idx) <= leaf: return list(idx)
    P = X[idx, :2]; ext = P.max(0) - P.min(0); d = int(np.argmax(ext))
    m = np.median(P[:, d])
    L = idx[P[:, d] < m - hw]; Rr = idx[P[:, d] > m + hw]; S = idx[np.abs(P[:, d] - m) <= hw]
    return nd_order(X, L, hw, leaf) + nd_order(X, Rr, hw, leaf) + list(S)


class _PermLU:
    def __init__(self, lu, perm):
        self.lu, self.perm = lu, perm
        self.iperm = np.empty_like(perm); self.iperm[perm] = np.arange(len(perm))

    def solve(self, b):
        return self.lu.solve(b[self.perm])[self.iperm]


class UCDisc(SCDisc):

    def _factor_ref(self, H):
        """same tangent LU as SCDisc but with a nested-dissection ordering (5-7x faster than MMD here)."""
        f = self.free
        if getattr(self, '_ndperm', None) is None:
            po = np.array(nd_order(self.md.X, np.arange(self.N)))
            dofs = (3*po[:, None] + np.arange(3)).ravel()
            pos = -np.ones(3*self.N, int); pos[np.where(f)[0]] = np.arange(int(f.sum()))
            pm = pos[dofs]; self._ndperm = pm[pm >= 0]
        pm = self._ndperm
        Hff = (H[f][:, f] + self.kg*sp.identity(int(f.sum()))).tocsc()
        lu = spla.splu(Hff[pm][:, pm].tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True))
        self.ref = _PermLU(lu, pm)
        self.nref = getattr(self, 'nref', 0) + 1

    def set_law(self, law, r_core=None):
        mask = ~self.protb & ~self.cut
        if r_core is not None:
            rm = np.hypot(self.xm - self.xc, self.ym - self.y0)
            mask &= rm < r_core
        self.coh[:] = False
        self.coh[mask] = True
        self.lawobj = law
        self.l = law.l[self.sh].copy()
        self.E = law.E[self.sh].copy()
        self.k0 = law.k0[self.sh].copy()
        self.kind_s = law.kinds; self.par_s = law.pars
        # per-shell shape functions
        self._g = [shape_g(k, q) for k, q in zip(law.kinds, law.pars)]

    def laws(self, x):
        al = self.alive
        phi = 0.5*self.k0*x**2; d1 = self.k0*x; d2 = self.k0.copy(); ps = x.copy(); dps = np.ones_like(x)
        d2ps = np.zeros_like(x)
        for s in (0, 1):
            c = self.coh & (x > 0) & (self.sh == s)
            if not c.any(): continue
            g, dg, _ = self._g[s]
            kind, par = self.kind_s[s], self.par_s[s]
            xc_, l, k0 = x[c], self.l[c], self.k0[c]
            t = xc_/l; gt = g(t); dgt = dg(t)
            phi[c] = k0*l**2*phi_of(kind, par, t)
            ps[c] = xc_*gt
            dps[c] = gt + t*dgt
            # d2 psi/dx2 = (2 g' + t g'')/l ; numerical g'' (cheap, smooth)
            h = 1e-5
            d2g = (dg(t + h) - dg(np.maximum(t - h, 0)))/(t + h - np.maximum(t - h, 0))
            d2ps[c] = (2*dgt + t*d2g)/l
            d1[c] = k0*ps[c]; d2[c] = k0*dps[c]
        self._d2ps = d2ps*al
        return phi*al, d1*al, d2*al, ps*al, dps*al

    # -------------------------------------------------------------- flexible (multipole-corrected) boundary
    def setup_flex(self, lams_dec=(-0.5,), fit_r=None, fit_lams=None):
        """boundary displacement = lam*u_K + sum over decaying terms (coefficients from the interior fit)."""
        X = self.md.X
        xb = X[:, 0] - self.xc; yb = X[:, 1] - self.y0
        self.flex_lams = tuple(lams_dec)
        self.flex_basis = wbasis(self.Cel, self.R, xb, yb, self.flex_lams)     # (3N, 3*nl)
        self.flex_c = np.zeros(3*len(self.flex_lams))
        self.flex_fit_r = fit_r or (max(6.0, 0.3*self.Rd), self.Rd - 2.5)
        if fit_lams is not None: self.fit_lams = tuple(fit_lams)

    def bc_vector(self, lam):
        ub = lam*self.uK
        if getattr(self, 'flex_c', None) is not None and np.any(self.flex_c != 0):
            ub = ub + self.flex_basis @ self.flex_c
        return ub

    def minimize_pcg(self, lam, u0=None, tol=1e-6, maxit=300, verbose=False, cg_max=60, cg_refac=25):
        # identical to SCDisc.minimize_pcg except for the boundary vector (flexible boundary)
        ub = self.bc_vector(lam)
        u = self.u.copy() if u0 is None else u0.copy()
        u[self.fixed] = ub[self.fixed]
        save = self.uK
        try:
            # SCDisc.minimize_pcg sets u[fixed] = lam*uK -> pass an equivalent uK so that lam*uK_eff = ub
            self.uK = ub/lam if lam != 0 else ub
            return SCDisc.minimize_pcg(self, lam, u0=u, tol=tol, maxit=maxit, verbose=verbose, cg_max=cg_max,
                                       cg_refac=cg_refac)
        finally:
            self.uK = save

    def extend_cut(self, dx):
        """move the pre-crack tip by dx (cut the crossing bonds with x_mid < xc + dx); BC centre unchanged."""
        self.cut = self.cross & (self.xm < self.xc + dx)
        self.alive = (~self.cut).astype(float)
        self.coh &= ~self.cut
        self.ref = None

    def far_fit(self, u=None, r1=None, r2=None, lams=None):
        lams = lams or getattr(self, 'fit_lams', LAMS)
        u = self.u if u is None else u
        r1 = r1 if r1 is not None else max(6.0, 0.3*self.Rd)
        r2 = r2 if r2 is not None else self.Rd - 2.5
        return wfit(self.md.X, u, self.Cel, self.R, self.xc, self.y0, r1, r2, lams)


def flex_solve(dc, lam, nit=6, tol=2e-3, verbose=False):
    """minimise with the flexible boundary, re-fitting the decaying-term coefficients until self-consistent
    (relative change of the lam=-1/2 mode-I coefficient < tol*K)."""
    info = None
    for it in range(nit):
        u, info = dc.minimize(lam, u0=dc.u)
        r1, r2 = dc.flex_fit_r
        f = dc.far_fit(u, r1, r2)
        cnew = np.concatenate([np.array(f['coefs'][str(l)]) for l in dc.flex_lams])
        # the fitted decaying coefficients include the boundary-imposed part; fixed point c = c_fit
        dlt = np.abs(cnew - dc.flex_c).max()
        dc.flex_c = cnew
        if verbose: print('   flex it', it, 'dc', dlt, 'D_I', cnew[1] if len(cnew) > 1 else None, flush=True)
        if dlt < tol*max(1e-12, abs(lam)):
            break
    return u, info, it + 1


# ------------------------------------------------------------------------------------ 4. K ramp
def kramp_uc(dc, KIG, Kstart=0.9, dK=0.01, Kmax=1.6, adv_stop=2.0, tmax=20000.0, fine=0.0025, flex=False,
             fit_r=None, verbose=False, save_pre=True):
    """applied-K ramp; per step records K_app, K_far (Williams fit, annulus fit_r), delta_eff, K_loc at the tip.
    Initiation = first step at which a NEW crack-plane first-shell bond separates (bracketed to `fine`).
    The last pre-initiation state ('pre') is kept: its far-field fit gives K_far at initiation."""
    t0 = time.time()
    hist = []
    lam = Kstart*KIG
    if flex:
        flex_solve(dc, lam)
    else:
        dc.minimize(lam, u0=lam*dc.uK)
    K_init = None; pre = None; refined = False; step = dK
    fr = fit_r or (max(6.0, 0.3*dc.Rd), dc.Rd - 2.5)
    last = None
    while lam/KIG < Kmax - 1e-12 and time.time() - t0 < tmax:
        lam_new = lam + step*KIG
        u_prev = dc.u.copy(); c_prev = dc.flex_c.copy() if flex else None
        if flex:
            u, info, nfl = flex_solve(dc, lam_new)
        else:
            u, info = dc.minimize(lam_new, u0=dc.u); nfl = 1
        x = dc.stretch(); tip = dc.tip_x(x); adv = tip - dc.xc
        if K_init is None and adv > 1e-9 and not refined and step > fine*1.0001:
            dc.u = u_prev; refined = True; step = fine
            if flex: dc.flex_c = c_prev
            continue
        f = dc.far_fit(u, *fr)
        Kl, kres = dc.local_K(xt=tip)
        ds = dc.damage_stats(x)
        h = dict(K=lam_new/KIG, Kfar=f['K'][1]/KIG, KfarII=f['K'][0]/KIG, delta=f.get('delta'), fres=f['res'],
                 KI_loc=float(Kl[0]/KIG), adv=adv, it=info['it'], conv=info['conv'], nflex=nfl,
                 t=time.time() - t0, **ds)
        if flex: h['flexD'] = float(dc.flex_c[1]/KIG)
        if K_init is None and adv > 1e-9:
            K_init = dict(K=lam_new/KIG, dK=step, adv=adv,
                          pre=dict(K=last['K'], Kfar=last['Kfar'], delta=last['delta'], KI_loc=last['KI_loc'],
                                   fres=last['fres']) if last else None,
                          post=dict(Kfar=h['Kfar'], delta=h['delta']))
            step = dK/2
        hist.append(h); lam = lam_new
        if adv < 1e-9:
            last = h
            if save_pre: pre = dict(u=dc.u.copy(), K=h['K'])
        if verbose:
            print(f"K {h['K']:.4f} Kfar {h['Kfar']:.4f} d {h['delta'] if h['delta'] is None else round(h['delta'], 3)} "
                  f"Kloc {h['KI_loc']:.4f} adv {adv:.2f} sep_off {ds['n_sep_off']} pp_off {ds['n_pp_off']} "
                  f"it {info['it']}{'' if info['conv'] else ' NC'} fl {nfl} t {h['t']:.0f}", flush=True)
        if adv >= adv_stop:
            break
    return dict(hist=hist, K_init=K_init, runtime=time.time() - t0, pre=pre)

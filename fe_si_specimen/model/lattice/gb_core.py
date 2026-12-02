"""
gb_core.py -- bicrystal / polycrystal cleavage with the bond-level cohesive law in the 3D BCC crystal-LPM replica
(NEP alpha-Fe).  New file; imports (never modifies) bc_core / pc_core / ct_core / sc_core / uc_core.

Geometry
  * every grain g has its own rotated BCC lattice (rows of Rm_g = specimen axes in crystal coordinates);
    sites are generated per grain and kept where the grain-assignment function says so (half spaces for the
    bicrystal, x-y Voronoi cells for the columnar polycrystal);
  * quasi-2D slab, periodic along z.  All grains share the z lattice period (tilt about the crack front [010] keeps
    period 1; the twist cases use Lz = 5, the common period of [010] and <034>);
  * grain-boundary (GB) construction as in Chen, Jiao & Liu 2015 (Mater. Sci. Eng. A 631:173): lattices meet at the
    boundary; overlapping particle pairs closer than r_merge = 1.2 R (R = particle radius = L1/2 = 0.433 a) are
    replaced by one particle at their midpoint (iterated); then ALL bonds are assigned BY DISTANCE with the LPM-C
    neighbour cut-offs (1.01 L1 -> shell 1, 1.01 L2 -> shell 2), i.e. inside a grain the normal BCC topology, across
    the boundary whatever pairs fall inside the cut-offs.  L0 = actual distance (stress-free reference).
    A bond is a GB bond if its two particles belong to different grains or one of them is a merged GB particle.
Bond laws
  * 'uber' / 'sexp:n'  : bond-level cohesive law of the UC gate (k0 = 2 Kn_s exact stiffness, l_s from 2gamma{100},
    2gamma{110}); GB bonds get the same shape with l scaled by s_gb so that the rigid-separation (cleavage) energy of
    the GB plane is 2 gamma_GB = (1 - f) (gamma_1 + gamma_2)   (gamma_1/2 = broken-bond energy of the GB plane in
    grain 1/2 with the same law).  f = 0 default.
  * 'lpmc'             : original LPM-C brittle law (harmonic, single critical bond strain dL/L0 >= s_c for both
    shells, paper sign of T), followed by sequentially-linear (event-driven) breaking.
Loading
  * 'disc' : K-field disc centred on the GB point (x_gb, y0); boundary shell prescribed to lam * u_K (grain-1
    anisotropic field); pre-crack in grain 1 up to x_tip (< x_gb).
  * 'strip': clamped-grip strip W x H, grips opened by +-lam/2, pre-crack from the left edge.
Units: a = 1 (NEP a0), GPa, K in GPa sqrt(a).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import time, json
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from bc_core import BCCModel, params, unit, BV, BSH, miller_frame
from pc_core import sites
from ct_core import NEP_C, GS, kfield_disp, lambda22, A_NEP
from sc_core import calib_bond
from uc_core import UCDisc, Law, shape_g
import gt_fe_kcalc as gk

R_A = miller_frame((1, 0, 0), (0, 1, 0))           # grain-1 frame: x=[001], y=[100] (crack normal), z=[010] (front)
S3_N = 1.2821


def rotz(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotx(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def roty(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def grain_frame(Q):
    """grain frame for a specimen-frame rotation Q applied to the grain-1 lattice: X_spec = Q R_A pts."""
    return Q @ R_A


def law_from_spec(spec, p, gs):
    if spec == 'uber':
        kinds, pars = ['uber', 'uber'], [0.0, 0.0]
    elif spec.startswith('aniso'):
        # sensitivity variant: bond-UBER with an EFFECTIVE cleavage-resistance anisotropy 2gamma{110}/2gamma{100} = r
        # (gamma{100} kept at the NEP value), mimicking the experimental K_Ic{110} >> K_Ic{100}
        r = float(spec.split(':')[1])
        gs = {'100': gs['100'], '110': r*gs['100']}
        kinds, pars = ['uber', 'uber'], [0.0, 0.0]
    elif spec.startswith('sexp'):
        n = float(spec.split(':')[1]) if ':' in spec else S3_N
        kinds, pars = ['sexp', 'sexp'], [n, n]
    else:
        raise ValueError(spec)
    E, _ = calib_bond(p, gs)
    tmp = Law(p, kinds, pars, [1.0, 1.0])
    return Law(p, kinds, pars, np.sqrt(E/(tmp.k0*tmp.c)))


def gamma_bb(m_cryst, Es):
    """broken-bond (full separation) energy 2gamma of a plane with crystal normal m for per-shell bond energies Es
    (GPa*a): 2gamma = sum_{b.m>0} rho_b E_b, rho_b = 2 (b.m) sites/a^3."""
    m = unit(m_cryst); bm = BV @ m
    s = bm > 1e-12
    return float(np.sum(2*bm[s]*np.asarray(Es)[BSH[s]]))


# ------------------------------------------------------------------------------------------- geometry builders
def _periodic_tree(X, Lz):
    Xs = X - X.min(0); Xs[:, 2] = np.mod(X[:, 2], Lz); Xs[Xs[:, 2] >= Lz, 2] -= Lz; Xs[Xs[:, 2] < 0, 2] = 0.0
    box = np.array([Xs[:, 0].max()*3 + 10, Xs[:, 1].max()*3 + 10, Lz])
    return cKDTree(Xs, boxsize=box)


def merge_overlaps(X, gid, rmerge, Lz, maxit=20):
    """Chen-Jiao-Liu 2015 replacing procedure: pairs closer than rmerge -> one particle at the midpoint (gid -1)."""
    X = X.copy(); gid = gid.copy(); nmerge = 0
    for it in range(maxit):
        tree = _periodic_tree(X, Lz)
        pr = tree.query_pairs(rmerge, output_type='ndarray')
        if len(pr) == 0: break
        used = np.zeros(len(X), bool); keep = np.ones(len(X), bool)
        for i, j in pr:
            if used[i] or used[j]: continue
            d = X[j] - X[i]; d[2] -= Lz*np.round(d[2]/Lz)
            X[i] = X[i] + 0.5*d; X[i, 2] = np.mod(X[i, 2], Lz)
            gid[i] = -1; keep[j] = False; used[i] = used[j] = True; nmerge += 1
        X = X[keep]; gid = gid[keep]
    return X, gid, nmerge


def build_cloud(frames, assign, lo, hi, Lz, rmerge=0.52, shifts=None):
    """frames: list of Rm per grain; assign(X) -> grain index array; shifts: specimen-frame rigid translation of
    each grain lattice (GB-structure variation).  Returns X, gid, nmerge."""
    Xs, G = [], []
    for g, Rm in enumerate(frames):
        sh = None if shifts is None or shifts[g] is None else Rm.T @ np.asarray(shifts[g], float)
        Xg = sites(Rm, (lo[0], lo[1], 0.0), (hi[0], hi[1], Lz), shift=sh)
        k = assign(Xg) == g
        Xs.append(Xg[k]); G.append(np.full(k.sum(), g))
    X = np.vstack(Xs); gid = np.concatenate(G)
    return merge_overlaps(X, gid, rmerge, Lz)


def crack_y0(Rm1, Lz):
    X = sites(Rm1, (-3, -3, 0), (3, 3, Lz))
    ys = np.unique(np.round(X[:, 1], 6)); k = np.searchsorted(ys, 0.0)
    return 0.5*(ys[k - 1] + ys[k])


# ------------------------------------------------------------------------------------------------ the model
class GBModel(UCDisc):
    """multi-grain LPM replica with the UC energy/solver machinery.  kind = 'disc' or 'strip'."""

    def __init__(self, frames, assign, kind='disc', Rd=20.0, x_gb=-0.25, x_tip=-3.0, W=60.0, H=36.0, a0=10.0,
                 Lz=3.0, C=NEP_C, shell=1.5, prot=4.0, rmerge=0.52, grip=1.2, shifts=None):
        p = params(*C)
        self.p, self.Cel, self.Lz, self.frames, self.kind = p, C, Lz, frames, kind
        self.R = frames[0]
        y0 = crack_y0(frames[0], Lz); self.y0 = y0; self.x_gb = x_gb
        if kind == 'disc':
            lo = (x_gb - Rd - 2, y0 - Rd - 2); hi = (x_gb + Rd + 2, y0 + Rd + 2)
        else:
            lo = (0.0, y0 - H/2); hi = (W, y0 + H/2)
        X, gid, nm = build_cloud(frames, assign, lo, hi, Lz, rmerge, shifts)
        if kind == 'disc':
            r = np.hypot(X[:, 0] - x_gb, X[:, 1] - y0); k = r <= Rd + 1e-9
            X, gid = X[k], gid[k]
        self.gid = gid; self.nmerge = nm
        self.md = md = BCCModel(X, frames[0], p, Lz=Lz)
        self.N = N = md.N; P = md.npair; self.P = P
        I, J = md.I[:P], md.J[:P]; self.Ip, self.Jp = I, J
        self.sh = md.sh[:P]; self.L0 = md.L0[:P]; self.n = md.n[:P]
        Xi, Xj = X[I], X[J]
        self.xm = 0.5*(Xi[:, 0] + Xj[:, 0]); self.ym = 0.5*(Xi[:, 1] + Xj[:, 1])
        dz = md.d[:P, 2]; self.zm = np.mod(Xi[:, 2] - 0.5*dz, Lz)
        self.gbb = (gid[I] != gid[J]) | (gid[I] < 0) | (gid[J] < 0)
        self.bgrain = np.where(self.gbb, -1, gid[I])                 # grain of an intra-grain bond, -1 for GB bonds
        self.cross = (Xi[:, 1] - y0)*(Xj[:, 1] - y0) < 0
        if kind == 'disc':
            self.Rd = Rd; self.xc = x_tip
            self.cut = self.cross & (self.xm < x_tip) & (self.bgrain == 0)
            rr = np.hypot(X[:, 0] - x_gb, X[:, 1] - y0); self.rr = rr
            bc = rr > Rd - shell
            self.protp = rr > Rd - shell - prot
            uK = kfield_disp(C, frames[0], X[:, 0] - x_gb, X[:, 1] - y0, (0.0, 1.0, 0.0))
        else:
            self.Rd = max(W, H); self.xc = a0; self.W, self.H = W, H
            self.cut = self.cross & (self.xm < a0)
            top = X[:, 1] > y0 + H/2 - grip; bot = X[:, 1] < y0 - H/2 + grip
            bc = top | bot
            self.protp = (X[:, 1] > y0 + H/2 - grip - prot) | (X[:, 1] < y0 - H/2 + grip + prot)
            uK = np.zeros((N, 3)); uK[top, 1] = 0.5; uK[bot, 1] = -0.5
        self.fixed = np.sort(np.concatenate([3*np.where(bc)[0] + c for c in range(3)]))
        self.uK = uK.ravel()
        self.free = np.ones(3*N, bool); self.free[self.fixed] = False
        self.protb = self.protp[I] | self.protp[J]
        self.Bp = md.B[:P].tocsr(); self.Bd = md.B.tocsr(); self.S = md.S.tocsr()
        self.rowI = 2*I + self.sh; self.rowJ = 2*J + self.sh
        self.k0 = 2*p['Kn'][self.sh].astype(float)
        self.coh = np.zeros(P, bool); self.E = np.zeros(P); self.l = np.ones(P)
        self.alive = (~self.cut).astype(float)
        self.T = p['T']; self.kg = 1e-7*p['Kn'][0]
        self.u = np.zeros(3*N); self._kfit_cache = {}
        self.Lam22 = lambda22(C, frames[0])[1, 1]
        self.kind_s = ['uber', 'uber']; self.par_s = [0.0, 0.0]; self._g = [shape_g('uber', 0)]*2
        self.brittle = False

    # ------------------------------------------------------------------ GB statistics and GB law scaling
    def gb_stats(self, ywin=8.0):
        """bonds across the GB plane x = x_gb (disc) in |y - y0| < ywin: count, shells, length histogram."""
        X = self.md.X
        I, J = self.Ip, self.Jp
        crossp = (X[I, 0] - self.x_gb)*(X[J, 0] - self.x_gb) < 0
        win = crossp & (self.ym - self.y0 >= -ywin) & (self.ym - self.y0 < ywin)
        A = 2*ywin*self.Lz
        g = self.gbb
        out = dict(n_merge=int(self.nmerge), n_gb_particles=int((self.gid < 0).sum()),
                   n_gb_bonds_total=int(g.sum()),
                   cross_per_area=float(win.sum()/A), cross_gb_per_area=float((win & g).sum()/A),
                   cross_sh1_per_area=float((win & (self.sh == 0)).sum()/A),
                   cross_sh2_per_area=float((win & (self.sh == 1)).sum()/A),
                   L0_hist=np.histogram(self.L0[win & g], bins=[0.5, 0.6, 0.7, 0.8, 0.875, 0.95, 1.01])[0].tolist(),
                   L0_min=float(self.L0[g].min()) if g.any() else None)
        return out, win, A

    def set_gb_law(self, law, f=0.0, gamma12=None, ywin=8.0):
        """bulk law on all bonds; GB bonds: same shape, l scaled so that the GB-plane cleavage energy equals
        (1 - f)(gamma_1 + gamma_2).  gamma12 = (2gamma_1 + 2gamma_2)/2 target average in GPa*a (2gamma units)."""
        self.set_law(law)
        st, win, A = self.gb_stats(ywin)
        g = self.gbb & self.coh
        # energy to separate the GB plane = sum of E_b of crossing bonds (fully separated, multibody -> 0)
        Ecross = float(np.sum((self.k0*self.l**2*law.c[self.sh])[win & self.coh]))/A        # 2gamma_GB(f=0 raw)
        Eint = float(np.sum((self.k0*self.l**2*law.c[self.sh])[win & self.coh & ~self.gbb]))/A
        Egb = float(np.sum((self.k0*self.l**2*law.c[self.sh])[win & g]))/A
        target = (1 - f)*gamma12 if gamma12 is not None else (1 - f)*Ecross
        # only GB bonds are rescaled: Eint + s^2 Egb = target
        s2 = max((target - Eint)/Egb, 1e-6) if Egb > 0 else 1.0
        s = np.sqrt(s2)
        self.l[g] *= s; self.E[g] *= s2
        self.gb_scale = dict(f=f, s=float(s), s2=float(s2), twoG_raw=Ecross, twoG_target=float(target),
                             twoG_intra=Eint, twoG_gbbonds=Egb, stats=st)
        return self.gb_scale

    # ------------------------------------------------------------------ measures
    def sep_mask(self, x=None):
        x = self.stretch() if x is None else x
        if self.brittle:
            return (self.alive == 0) & ~self.cut
        return self.coh & (x >= 3.8897*self.l)

    def tip(self, sep):
        s = sep & ~self.protb
        if not s.any(): return self.xc, self.y0
        k = np.argmax(self.xm[s]); return float(self.xm[s][k]), float(self.ym[s][k])


# ------------------------------------------------------------------------------------------ cohesive K ramp
def kramp_gb(m, K0, Kstart=0.85, dK=0.01, dK_fine=0.005, Kmax=2.2, x_stop=9.0, tmax=20000.0, verbose=True,
             r_stop=None):
    """applied-load ramp (lam = K*K0).  Records per step the separated-bond set changes (event list), tip, and
    counts by bond class.  Stops when the tip x >= x_stop, the damage reaches r_stop from the load centre, K > Kmax
    or time > tmax."""
    t0 = time.time(); hist = []; events = []
    lam = Kstart*K0
    m.minimize(lam, u0=lam*m.uK)
    sep_prev = m.sep_mask()
    step = dK
    while lam/K0 < Kmax - 1e-12 and time.time() - t0 < tmax:
        lam += step*K0
        u, info = m.minimize(lam, u0=m.u)
        x = m.stretch(); sep = m.sep_mask(x)
        new = np.where(sep & ~sep_prev)[0]; healed = int((sep_prev & ~sep).sum())
        if len(new): events.append((float(lam/K0), new.tolist()))
        sep_prev = sep
        tx, ty = m.tip(sep)
        s = sep & ~m.cut
        h = dict(K=lam/K0, tipx=tx, tipy=ty, nsep=int(s.sum()), nsep_gb=int((s & m.gbb).sum()),
                 nsep_g1=int((s & (m.bgrain == 0)).sum()), nsep_g2=int((s & (m.bgrain >= 1)).sum()),
                 nnew=len(new), healed=healed, it=info['it'], conv=info['conv'], t=time.time() - t0)
        hist.append(h)
        if verbose:
            print(f"K {h['K']:.4f} tip ({tx:.2f},{ty:.2f}) sep {h['nsep']} g1 {h['nsep_g1']} gb {h['nsep_gb']} "
                  f"g2 {h['nsep_g2']} new {len(new)} it {info['it']}{'' if info['conv'] else ' NC'} t {h['t']:.0f}",
                  flush=True)
        if m.kind == 'disc' and tx > m.x_gb - 1.5:
            step = dK_fine
        if tx >= x_stop: break
        if r_stop is not None and s.any():
            if m.kind == 'disc':
                rr = np.hypot(m.xm[s] - m.x_gb, m.ym[s] - m.y0).max()
            else:
                rr = np.abs(m.ym[s] - m.y0).max()
            if rr >= r_stop: break
    return dict(hist=hist, events=events, runtime=time.time() - t0)


# ------------------------------------------------------------------------------------ original LPM-C brittle law
def sla_lpmc(m, K0, s_c, x_stop=9.0, max_events=4000, tmax=20000.0, verbose=True, tie=1e-6, r_stop=None):
    """sequentially-linear event-driven breaking (= LPM-C plmode 6 with nbreak -> tie group, infinitesimal load
    steps): harmonic lattice, bond breaks when dL/L0 >= s_c (both shells).  Each event: unit-load solution with
    the current alive set, critical load factor of every intact unprotected bond, break the minimum (tie group)."""
    t0 = time.time(); m.brittle = True; m.coh[:] = False
    m.k0 = 2*m.p['Kn'][m.sh].astype(float)
    hist = []; events = []
    lamc_env = 0.0
    for ev in range(max_events):
        if time.time() - t0 > tmax: break
        u, info = m.minimize(1.0, u0=m.u if ev else None, tol=1e-9)
        x = m.stretch()
        e = x/m.L0
        ok = (m.alive > 0) & ~m.protb & (e > 1e-12)
        lc = np.full(m.P, np.inf); lc[ok] = s_c/e[ok]
        lmin = lc.min()
        grp = np.where(lc <= lmin*(1 + tie))[0]
        m.alive[grp] = 0.0; m.ref = None if len(grp) > 30 else m.ref
        lamc_env = max(lamc_env, lmin)
        sep = (m.alive == 0) & ~m.cut
        tx, ty = m.tip(sep)
        events.append((float(lmin/K0), grp.tolist()))
        h = dict(K=lmin/K0, Kenv=lamc_env/K0, tipx=tx, tipy=ty, nsep=int(sep.sum()), ngrp=len(grp),
                 nsep_gb=int((sep & m.gbb).sum()), nsep_g1=int((sep & (m.bgrain == 0)).sum()),
                 nsep_g2=int((sep & (m.bgrain >= 1)).sum()), sh=[int((m.sh[grp] == 0).sum()), int((m.sh[grp] == 1).sum())],
                 t=time.time() - t0)
        hist.append(h)
        if verbose and (ev % 10 == 0):
            print(f"ev {ev} K {h['K']:.4f} Kenv {h['Kenv']:.4f} tip ({tx:.2f},{ty:.2f}) sep {h['nsep']} g1 {h['nsep_g1']} "
                  f"gb {h['nsep_gb']} g2 {h['nsep_g2']} grp {len(grp)} t {h['t']:.0f}", flush=True)
        if tx >= x_stop: break
        if r_stop is not None:
            if m.kind == 'disc':
                rr = np.hypot(m.xm[sep] - m.x_gb, m.ym[sep] - m.y0).max() if sep.any() else 0
            else:
                rr = np.abs(m.ym[sep] - m.y0).max() if sep.any() else 0
            if rr >= r_stop: break
    m.u = u
    return dict(hist=hist, events=events, runtime=time.time() - t0)


# --------------------------------------------------------------------------------------------- linear checks
def linear_G(m, x_from, x_to, lam=1.0):
    """virtual crack extension in the harmonic lattice: G = -(Pi(a_to) - Pi(a_from)) / (area) at fixed boundary
    displacement lam*u_K (pre-crack in grain 1 extended from x_from to x_to along y0)."""
    m.coh[:] = False; m.brittle = False
    out = []
    for xt in (x_from, x_to):
        m.cut = m.cross & (m.xm < xt) & (m.bgrain == 0)
        m.alive = (~m.cut).astype(float); m.ref = None
        u, info = m.minimize(lam, u0=lam*m.uK, tol=1e-9)
        out.append(info['Pi'])
    return -(out[1] - out[0])/((x_to - x_from)*m.Lz)


def KIG_A(gs='300K', C=NEP_C):
    """K_IG of the grain-1 (100)[010] crack with the NEP gamma (GPa sqrt(a))."""
    G2 = 2*GS[gs]['100']/(1e9*A_NEP)
    return float(np.sqrt(G2/lambda22(C, R_A)[1, 1]))


def save_run(name, m, res, meta):
    x = m.stretch()
    sep = m.sep_mask(x) & ~m.cut
    out = dict(meta=meta, N=int(m.N), P=int(m.P), hist=res['hist'], runtime=res['runtime'],
               gb_scale=getattr(m, 'gb_scale', None))
    json.dump(out, open(f'outputs/{name}.json', 'w'), indent=1, default=float)
    ev_K = np.full(m.P, np.nan)
    for K, ids in res['events']:
        ids = np.asarray(ids, int); ev_K[ids] = np.where(np.isnan(ev_K[ids]), K, ev_K[ids])
    np.savez_compressed(f'outputs/{name}.npz', X=m.md.X, gid=m.gid, I=m.Ip, J=m.Jp, sh=m.sh, n=m.n, xm=m.xm, ym=m.ym,
                        zm=m.zm, gbb=m.gbb, bgrain=m.bgrain, cut=m.cut, sep=sep, x=x, l=m.l, ev_K=ev_K,
                        frames=np.array(m.frames), y0=m.y0, x_gb=m.x_gb, u=m.u, protb=m.protb)

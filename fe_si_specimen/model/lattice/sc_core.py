"""
sc_core.py -- SHARP-CRACK cleavage-law study for the 3D BCC crystal-LPM replica (NEP alpha-Fe), new file.
Imports (never modifies) bc_core / pc_core / ct_core / gt_fe_kcalc.

Model: same lattice, bonds, paper-mapping stiffness (Kn1, Kn2, T), small-strain kinematics and K-field disc
geometry as ct_core.KCrack (crack plane y = y0, pre-cut crossing bonds with x_mid < xc, outer shell prescribed to
the anisotropic K_I field, 4a protection band).  The difference: cleavage is represented by a NONLINEAR (hyperelastic,
reversible) bond law and the equilibrium is found by energy minimisation (molecular-statics style), so lattice
instabilities (bond snapping, crack jumps) are followed to the next local minimum.

Energy (pairs p, directed bonds b, particle-shell sums D_is):
    Pi(u) = sum_p phi_p(x_p) + 1/2 T sum_{i,s} D_is^2 ,  x_p = n_p.(u_i - u_j),  D_is = sum_{b in (i,s)} psi_b(x_b)
  harmonic bond:   phi = 1/2 k0 x^2 (k0 = 2 Kn),  psi = x                         (= LPM-C / replica energy)
  cohesive bond (x > 0, UBER):  phi = E [1 - (1 + x/l) exp(-x/l)],  phi' = (E/l^2) x exp(-x/l)
                                psi = x exp(-x/l)  (multibody contribution vanishes when the bond separates -> fix (c))
                    (x <= 0):   harmonic with k0 = E/l^2  (continuous curvature)
Cleavage-law variants (all deterministic):
  'bond'   : bond-UBER on ALL bonds (path free).  Elastic consistency E_s = 2 Kn_s l_s^2 -> only l_1, l_2 free;
             fitted (linear 2x2 solve) to the rigid-separation energies 2gamma{100}, 2gamma{110}.  Peak tractions,
             {111} energy and ideal strengths are predictions.
  'plane'  : exact per-plane UBER (energy 2gamma_plane, length l) on the crossing bonds of the KNOWN crack plane only
             (oracle path); bond share w_b ~ Kn_b c_b^2, l_b = c_b l.  l from elastic consistency ('el') or from
             l = 2gamma/(e sigma_max) with the DFT rigid-separation strength ('dft').
  'select' : bonds start harmonic; a particle that meets the CT strain-Rankine criterion (LSQ particle strain, 3
             thresholds) picks a plane and its half-space bonds switch to the bond-UBER law of 'bond' (one plane per
             particle) = current particle-level SELECTION + new softening law.
Units: particle lattice constant h = 1 (h = a_NEP for the atomistic regime; h = 5a, 10a for the coarse regime, in
which case gamma is expressed per h).  Stress GPa.  K in GPa sqrt(h).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import time, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from bc_core import BV, BSH, params, unit, BCCModel, miller_frame, lattice_period
from pc_core import sites, pvec, t33, poshash
from ct_core import (NEP_C, GS, kfield_disp, lambda22, fit_thresholds3, make_crit, KCONV, A_NEP, CASES4, TAGS, GT)
import gt_fe_kcalc as gk

E_ = np.e
UBER_DFT = {'100': 32.68, '110': 34.62}        # GPa, DFT rigid-separation (UBER) strength, Zhang 2023 (via CT report)
FAM_OF = {'(100)[010]': '100', '(100)[011]': '100', '(110)[001]': '110', '(110)[1-10]': '110'}


# ------------------------------------------------------------------------------- crossing-bond geometry per plane
def crossing(m, a=1.0):
    """bond types crossing a plane with normal m (crystal frame): density per unit area rho_b (undirected, counted
    once), cos c_b = |b.m|/L0, shell; plus layer structure for exact rigid separation."""
    m = unit(m)
    b = BV*a; L0 = np.linalg.norm(b, axis=1); bm = b @ m
    sel = bm > 1e-12
    rho = 2/a**3*bm[sel]
    return dict(rho=rho, c=bm[sel]/L0[sel], sh=BSH[sel], L0=L0[sel], bm=bm[sel], b=b[sel])


def rigid_sep_curve(m, law, p, deltas, a=1.0):
    """exact rigid separation energy per area E(delta) and traction for a given bond-law function
    law(sh, cos) -> (E, l) or None (harmonic).  Multibody included via layer classes."""
    m = unit(m)
    b = BV*a; L0 = np.linalg.norm(b, axis=1); bm = b @ m
    pts = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)], float)
    pts = np.vstack([pts, pts + 0.5])*a
    hs = np.unique(np.round(pts @ m, 9)); dsp = np.min(np.diff(hs))
    rho_layer = 2/a**3*dsp
    K = int(np.ceil(np.abs(bm).max()/dsp)) + 1
    z_low = -dsp/2 - dsp*np.arange(K)                     # layers below the plane
    T = p['T']
    out = []
    for d in deltas:
        Epair = 0.0; Emb = 0.0
        for z in z_low:
            # bonds from a particle at height z crossing upward
            cr = (z + bm) > 0
            for sgn in (1, -1):                          # the mirror layer above (owner of the reversed bonds)
                Ds = np.zeros(2)
                for q in np.where(cr)[0]:
                    c = bm[q]/L0[q]; x = d*c
                    E, l = law(BSH[q], c)
                    if E is None:
                        ph = p['Kn'][BSH[q]]*x**2; ps = x
                    else:
                        ph = E*(1 - (1 + x/l)*np.exp(-x/l)); ps = x*np.exp(-x/l)
                    if sgn == 1: Epair += rho_layer*ph          # count the pair once
                    Ds[BSH[q]] += ps
                Emb += rho_layer*0.5*T*np.sum(Ds**2)
        out.append(Epair + Emb)
    E = np.array(out)
    return E, np.gradient(E, deltas)


def calib_bond(p, gs, a_h=A_NEP):
    """bond-UBER (elastic-consistent) per-shell energies E_s solving 2gamma{100}, 2gamma{110} (exact, linear).
    gs in J/m^2; particle spacing a_h [m] (h).  Returns E (2,), l (2,)."""
    Gm = lambda g: 2*g/(1e9*a_h)                          # J/m^2 -> GPa*h
    A = np.zeros((2, 2)); rhs = np.zeros(2)
    for r, (f, m) in enumerate((('100', (1, 0, 0)), ('110', (1, 1, 0)))):
        cr = crossing(m)
        for s in (0, 1):
            A[r, s] = cr['rho'][cr['sh'] == s].sum()
        rhs[r] = Gm(gs[f])
    E = np.linalg.solve(A, rhs)
    l = np.sqrt(E/(2*p['Kn']))
    return E, l


def plane_law_params(p, fam, gamma2, l):
    """per-plane UBER on the crossing bonds of plane family fam: bond share w ~ Kn c^2 -> returns function
    (sh, c) -> (E_b, l_b) and k_int (pair rigid-separation interface stiffness)."""
    m = (1, 0, 0) if fam == '100' else (1, 1, 0)
    cr = crossing(m)
    kc = p['Kn'][cr['sh']]*cr['c']**2
    S = np.sum(cr['rho']*kc)
    def law(sh, c):
        return gamma2*p['Kn'][sh]*c**2/S, c*l
    return law, 2*S


# ----------------------------------------------------------------------------------------------- the disc model
class SCDisc:
    """K-field disc (geometry identical to ct_core.KCrack) with the nonlinear energy above."""

    def __init__(self, case, Rd=20.0, C=NEP_C, shell=1.5, prot=4.0, nper=None, seed=0, noise=2e-3):
        plane, front = gk.CASES[case]
        Rm = miller_frame(plane, front)
        p = params(*C)
        per = lattice_period(front)
        nper = nper or int(np.ceil(2.06/per)); Lz = per*nper
        X = sites(Rm, (-Rd - 2, -Rd - 2, 0), (Rd + 2, Rd + 2, Lz))
        ys = np.unique(np.round(X[:, 1], 6)); k = np.searchsorted(ys, 0.0)
        y0 = 0.5*(ys[k - 1] + ys[k]); dsp = ys[k] - ys[k - 1]
        X0 = X[np.abs(X[:, 1] - y0) < 3]
        md0 = BCCModel(X0, Rm, p, Lz=Lz); P0 = md0.npair
        cr0 = (X0[md0.I[:P0], 1] - y0)*(X0[md0.J[:P0], 1] - y0) < 0
        xm0 = np.unique(np.round(0.5*(X0[md0.I[:P0], 0] + X0[md0.J[:P0], 0])[cr0], 6))
        j = np.searchsorted(xm0, 0.0); xc = 0.5*(xm0[j - 1] + xm0[j])
        r = np.hypot(X[:, 0] - xc, X[:, 1] - y0)
        X = X[r <= Rd + 1e-9]
        self.md = md = BCCModel(X, Rm, p, Lz=Lz)
        self.case, self.R, self.p, self.Cel, self.Lz, self.Rd = case, Rm, p, C, Lz, Rd
        self.y0, self.dsp, self.xc = y0, dsp, xc
        N = md.N; P = md.npair; self.N, self.P = N, P
        I, J = md.I[:P], md.J[:P]; self.Ip, self.Jp = I, J
        self.sh = md.sh[:P]; self.L0 = md.L0[:P]; self.n = md.n[:P]
        Xi = X[I]; Xj = X[J]
        self.cross = (Xi[:, 1] - y0)*(Xj[:, 1] - y0) < 0
        self.xm = 0.5*(Xi[:, 0] + Xj[:, 0]); self.ym = 0.5*(Xi[:, 1] + Xj[:, 1])
        self.cut = self.cross & (self.xm < xc)
        rr = np.hypot(X[:, 0] - xc, X[:, 1] - y0); self.rr = rr
        bc = rr > Rd - shell
        self.fixed = np.sort(np.concatenate([3*np.where(bc)[0] + c for c in range(3)]))
        uK = kfield_disp(C, Rm, X[:, 0] - xc, X[:, 1] - y0, (0.0, 1.0, 0.0))
        self.uK = uK.ravel()
        self.free = np.ones(3*N, bool); self.free[self.fixed] = False
        self.protp = rr > Rd - shell - prot
        self.protb = self.protp[I] | self.protp[J]
        self.Bp = md.B[:P].tocsr()                         # pair rows (same as directed copy)
        self.Bd = md.B.tocsr()
        self.S = md.S.tocsr()                              # (2N x nb)
        self.rowI = 2*I + self.sh; self.rowJ = 2*J + self.sh
        # bond-law arrays (pair): coh flag, E, l, k0 (harmonic curvature)
        self.k0 = 2*p['Kn'][self.sh].astype(float)
        self.coh = np.zeros(P, bool); self.E = np.zeros(P); self.l = np.ones(P)
        self.alive = (~self.cut).astype(float)
        self.T = p['T']
        self.kg = 1e-7*p['Kn'][0]
        self.thrscale = 1 + noise*poshash(np.column_stack([X[:, 0], X[:, 1], np.mod(X[:, 2], Lz)]), seed)
        # crack-plane first-shell pairs for the tip measure
        self.cp1 = self.cross & (self.sh == 0)
        pre = self.cp1 & self.cut
        self.delta0 = float(xc - self.xm[pre].max())
        self.u = np.zeros(3*N)
        self._kfit_cache = {}
        self.Lam22 = lambda22(C, Rm)[1, 1]

    # ---------------------------------------------------------------- bond laws
    def set_bond_uber(self, E_s, l_s, mask=None):
        mask = (~self.protb & ~self.cut) if mask is None else (mask & ~self.protb & ~self.cut)
        self.coh[mask] = True
        self.E[mask] = E_s[self.sh[mask]]; self.l[mask] = l_s[self.sh[mask]]

    def set_plane_uber(self, law):
        """per-plane UBER on the crack-plane crossing bonds (ahead of the pre-crack)."""
        mask = self.cross & ~self.cut & ~self.protb
        c = np.abs(self.n[mask] @ np.array([0, 1.0, 0]))
        Eb = np.zeros(mask.sum()); lb = np.zeros(mask.sum())
        for q, (s, cq) in enumerate(zip(self.sh[mask], c)):
            Eb[q], lb[q] = law(s, cq)
        self.coh[mask] = True; self.E[mask] = Eb; self.l[mask] = lb

    def laws(self, x):
        """phi, phi', phi'' (pair), psi, psi' for all pairs at stretches x."""
        al = self.alive
        phi = 0.5*self.k0*x**2; d1 = self.k0*x; d2 = self.k0.copy(); ps = x.copy(); dps = np.ones_like(x)
        d2ps = np.zeros_like(x)
        c = self.coh & (x > 0)
        if c.any():
            xc, E, l = x[c], self.E[c], self.l[c]
            t = xc/l; e = np.exp(-t); kk = E/l**2
            phi[c] = E*(1 - (1 + t)*e); d1[c] = kk*xc*e; d2[c] = kk*(1 - t)*e
            ps[c] = xc*e; dps[c] = (1 - t)*e; d2ps[c] = (t - 2)*e/l
        c2 = self.coh & (x <= 0)
        if c2.any():
            kk = self.E[c2]/self.l[c2]**2
            phi[c2] = 0.5*kk*x[c2]**2; d1[c2] = kk*x[c2]; d2[c2] = kk
        self._d2ps = d2ps*al
        return phi*al, d1*al, d2*al, ps*al, dps*al

    # ---------------------------------------------------------------- energy, gradient, Hessian
    def energy_grad(self, u, need_H=False, mode='newton'):
        x = self.Bp @ u
        phi, d1, d2, ps, dps = self.laws(x)
        psd = np.concatenate([ps, ps])
        D = self.S @ psd
        Pi = phi.sum() + 0.5*self.T*np.sum(D**2)
        fx = d1 + self.T*dps*(D[self.rowI] + D[self.rowJ])
        g = self.Bp.T @ fx
        if not need_H:
            return Pi, g, x
        if mode == 'exact':
            k = d2 + self.T*self._d2ps*(D[self.rowI] + D[self.rowJ])
        elif mode == 'newton':
            k = np.maximum(d2 + self.T*self._d2ps*(D[self.rowI] + D[self.rowJ]), 1e-3*self.k0*self.alive)
        else:                                               # secant (majorising for concave-in-x^2 laws)
            with np.errstate(divide='ignore', invalid='ignore'):
                sec = np.where(np.abs(x) > 1e-12, d1/x, d2)
            k = np.maximum(sec, 1e-3*self.k0*self.alive)
        H = self.Bp.T @ sp.diags(k) @ self.Bp
        dpsd = np.concatenate([dps, dps])
        M = self.S @ sp.diags(dpsd) @ self.Bd
        H = H + self.T*(M.T @ M)
        return Pi, g, x, H

    def _factor_ref(self, H):
        f = self.free
        Hff = (H[f][:, f] + self.kg*sp.identity(int(f.sum()))).tocsc()
        self.ref = spla.splu(Hff, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        self.nref = getattr(self, 'nref', 0) + 1

    def minimize_pcg(self, lam, u0=None, tol=1e-6, maxit=300, verbose=False, cg_max=60, cg_refac=25):
        """truncated Newton: PD-clipped tangent solved by PCG, preconditioned with a stored LU of an earlier
        tangent (refactorised only when PCG needs > cg_refac iterations); Armijo backtracking on the energy."""
        f = self.free
        u = self.u.copy() if u0 is None else u0.copy()
        u[self.fixed] = lam*self.uK[self.fixed]
        info = dict(conv=False); err = np.inf; Pi = np.nan; ncg = 0
        if getattr(self, 'ref', None) is None:
            self._factor_ref(self.energy_grad(u, True)[3])
        nf = int(f.sum())
        mode = 'exact'; nbad = 0
        for it in range(1, maxit + 1):
            Pi, g, x, H = self.energy_grad(u, True, mode)
            gf = g[f]
            err = np.abs(gf).max()
            if err < tol:
                info['conv'] = True; break
            Hff = (H[f][:, f] + self.kg*sp.identity(nf)).tocsr()
            M = spla.LinearOperator((nf, nf), matvec=self.ref.solve)
            cnt = [0]
            def cb(xk): cnt[0] += 1
            du, flag = spla.cg(Hff, -gf, rtol=1e-4, maxiter=cg_max, M=M, callback=cb)
            ncg += cnt[0]
            slope = gf @ du
            if (flag != 0 or slope >= 0 or not np.all(np.isfinite(du))) and mode == 'exact':
                mode = 'newton'; nbad += 1; continue          # indefinite: retry with the PD-clipped tangent
            if cnt[0] > cg_refac or flag != 0:
                self._factor_ref(H)
                if flag != 0:
                    du = -self.ref.solve(gf); slope = gf @ du
            if slope >= 0:
                du = -self.ref.solve(gf); slope = gf @ du
            a = 1.0; ok = False
            for _ in range(40):
                un = u.copy(); un[f] += a*du
                Pn, _, _ = self.energy_grad(un)
                if Pn <= Pi + 1e-4*a*slope:
                    ok = True; break
                a *= 0.5
            if not ok:
                if mode == 'exact':
                    mode = 'newton'; continue
                self._factor_ref(H); continue
            u = un
            if verbose: print('  it', it, 'Pi', Pn, 'err', err, 'a', a, 'cg', cnt[0], mode, flush=True)
            # go back to the exact tangent when the step was a full one
            mode = 'exact' if a == 1.0 else 'newton'
        self.u = u
        info.update(it=it, err=float(err), Pi=float(Pi), ncg=ncg)
        return u, info

    def minimize(self, lam, u0=None, tol=1e-6, maxit=200, verbose=False, direct=False):
        if not direct:
            return self.minimize_pcg(lam, u0=u0, tol=tol, maxit=maxit + 100, verbose=verbose)
        return self.minimize_direct(lam, u0=u0, tol=tol, maxit=maxit, verbose=verbose)

    def minimize_direct(self, lam, u0=None, tol=1e-6, maxit=200, verbose=False):
        """minimise Pi over the free dofs with u_fixed = lam * u_K (Newton with PD-clipped tangent + Armijo
        backtracking on the energy; secant fallback)."""
        f = self.free
        u = self.u.copy() if u0 is None else u0.copy()
        u[self.fixed] = lam*self.uK[self.fixed]
        it = 0; info = dict(conv=False)
        mode = 'newton'; nfail = 0
        for it in range(1, maxit + 1):
            Pi, g, x, H = self.energy_grad(u, True, mode)
            gf = g[f]
            err = np.abs(gf).max()
            if err < tol:
                info['conv'] = True; break
            Hff = (H[f][:, f] + self.kg*sp.identity(int(f.sum()))).tocsc()
            try:
                lu = spla.splu(Hff, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                               options=dict(SymmetricMode=True))
                du = -lu.solve(gf)
            except RuntimeError:
                du = -gf/np.maximum(Hff.diagonal(), 1e-9)
            slope = gf @ du
            if slope >= 0:
                du = -gf; slope = -(gf @ gf)
            a = 1.0; ok = False
            for _ in range(40):
                un = u.copy(); un[f] += a*du
                Pn, _, _ = self.energy_grad(un)
                if Pn <= Pi + 1e-4*a*slope:
                    ok = True; break
                a *= 0.5
            if not ok:
                nfail += 1
                mode = 'secant' if mode == 'newton' else 'newton'
                if nfail > 6: break
                continue
            u = un
            if verbose: print('  it', it, 'Pi', Pn, 'err', err, 'a', a, mode, flush=True)
        self.u = u
        info.update(it=it, err=float(err), Pi=float(Pi))
        return u, info

    # ---------------------------------------------------------------- measures
    def stretch(self, u=None):
        return self.Bp @ (self.u if u is None else u)

    def separated(self, x=None):
        x = self.stretch() if x is None else x
        # cohesive bond separated: >= 90 % of its energy released ( (1+t)e^-t <= 0.1  <=> t >= 3.8897 )
        return self.cut | (self.coh & (x >= 3.8897*self.l))

    def post_peak(self, x=None):
        x = self.stretch() if x is None else x
        return self.coh & (x > self.l) & ~self.separated(x)

    def tip_x(self, x=None):
        sep = self.separated(x) & self.cp1
        return float(self.xm[sep].max() + self.delta0)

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
        cols.append(np.column_stack([-y[sel], x[sel], np.zeros(n)]).ravel())
        Bm = np.column_stack(cols)
        self._kfit_cache[key] = (sel, Bm)
        return sel, Bm

    def local_K(self, u=None, xt=None, rin=4.0, rout=None):
        u = self.u if u is None else u
        xt = self.xc if xt is None else xt
        rout = rout or min(0.6*self.Rd, self.Rd - 6.0)
        sel, Bm = self.kfit_basis(xt, rin, rout)
        U = u.reshape(-1, 3)[sel].ravel()
        c, *_ = np.linalg.lstsq(Bm, U, rcond=None)
        res = U - Bm @ c
        return np.array([c[0], c[1], c[2]]), float(np.sqrt(np.mean(res**2))/max(1e-30, np.sqrt(np.mean(U**2))))

    def damage_stats(self, x=None):
        x = self.stretch() if x is None else x
        sep = self.separated(x) & ~self.cut
        pp = self.post_peak(x)
        tip = self.tip_x(x)
        on = self.cross
        dmg = sep | pp
        off = dmg & ~on
        d = dict(n_sep_on=int((sep & on).sum()), n_sep_off=int((sep & ~on).sum()),
                 n_pp_on=int((pp & on).sum()), n_pp_off=int((pp & ~on).sum()),
                 pz=float(self.xm[pp & on].max() - tip) if (pp & on).any() else 0.0,
                 off_h=float(np.abs(self.ym[off] - self.y0).max()) if off.any() else 0.0,
                 off_ext=float(np.hypot(self.xm[off] - tip, self.ym[off] - self.y0).max()) if off.any() else 0.0)
        return d

    # ---------------------------------------------------------------- particle-level selection (variant 'select')
    def setup_select(self, thr, E_s, l_s):
        md = self.md
        self.crit = make_crit(thr, 'soft'); self.crit.setup(self.R)
        self.used = np.zeros(self.N, bool)
        self.selE, self.sell = E_s, l_s
        self.Pv = pvec(md.n)
        nb = md.nb
        rows = ((6*md.I)[:, None] + np.arange(6)[None, :]).ravel()
        self.Q = sp.csr_matrix((self.Pv.ravel(), (rows, np.repeat(np.arange(nb), 6))), shape=(6*self.N, nb))
        order = np.argsort(md.I, kind='stable'); self.adj_ptr = np.searchsorted(md.I[order], np.arange(self.N + 1))
        self.adj = order
        self.Ainv = np.zeros((self.N, 6, 6)); self._update_A(np.arange(self.N))
        self.pfail = []

    def _lsq_w(self):
        return ((self.alive > 0) & ~self.separated())[self.md.pair].astype(float)

    def _update_A(self, parts):
        w = self._lsq_w()
        for i in np.unique(parts):
            b = self.adj[self.adj_ptr[i]:self.adj_ptr[i + 1]]
            Pb = self.Pv[b]*w[b][:, None]
            self.Ainv[i] = np.linalg.pinv(Pb.T @ self.Pv[b], rcond=1e-8)

    def particle_strain(self, x):
        md = self.md
        e = np.concatenate([x, x])/md.L0
        w = self._lsq_w()
        rhs = (self.Q @ (w*e)).reshape(-1, 6)
        return t33(np.einsum('nij,nj->ni', self.Ainv, rhs))

    def select_events(self, x, lam_tag=None):
        """particles meeting the strain-Rankine criterion pick a plane; their half-space bonds become bond-UBER."""
        md = self.md
        sep = self.separated(x)
        if not hasattr(self, '_sep_last'): self._sep_last = self.cut.copy()
        ch = np.where(sep != self._sep_last)[0]
        if len(ch):
            self._update_A(np.concatenate([self.Ip[ch], self.Jp[ch]])); self._sep_last = sep.copy()
        eps = self.particle_strain(x)
        lamP, kP = self.crit.eval(None, eps, None)
        r = np.where(np.isfinite(lamP), 1.0/np.maximum(lamP*self.thrscale, 1e-300), 0.0)
        r[self.protp | self.used] = 0.0
        hit = np.where(r >= 1.0)[0]
        newb = []
        for i in hit:
            k = kP[i]; nrm = self.crit.Ns[k]
            b = self.adj[self.adj_ptr[i]:self.adj_ptr[i + 1]]
            pb = md.pair[b]
            ok = (self.alive[pb] > 0) & ~self.protb[pb]
            c = (-md.d[b] @ nrm)/md.L0[b]
            ed = x[pb]/md.L0[b]
            plus = ok & (c > 1e-6); minus = ok & (c < -1e-6)
            spl = np.sum(ed[plus]*c[plus]**2); smi = np.sum(ed[minus]*c[minus]**2)
            sel = np.unique(pb[plus if spl >= smi else minus])
            sel = sel[~self.coh[sel]]
            self.coh[sel] = True; self.E[sel] = self.selE[self.sh[sel]]; self.l[sel] = self.sell[self.sh[sel]]
            self.used[i] = True
            self.pfail.append((lam_tag, int(i), str(self.crit.fam[k]), len(sel)))
            newb.extend(sel.tolist())
        return hit, newb


# ------------------------------------------------------------------------------------------------ K-ramp driver
def kramp(dc, K_IG_model, Kstart=0.7, dK=0.01, Kmax=1.6, adv_stop=4.0, tmax=3000.0, select=False, emit_Ke=None,
          verbose=False, fine=0.0025, snapK=()):
    """monotonic applied-K ramp (K in units of K_IG).  Records per step: K_app, K_loc (fit at the current tip),
    advance, damage stats.  Initiation = first load step at which a NEW crack-plane first-shell bond separates
    (bracketed to `fine` by stepping back once).  emit_Ke: emission K (model units) checked on the local K before
    the crack has advanced 0.5a (decision-level coupling)."""
    t0 = time.time()
    hist = []; snaps = {}
    lam = Kstart*K_IG_model
    dc.minimize(lam, u0=lam*dc.uK)
    if select:
        _select_loop(dc, lam, K_IG_model)
    K_init = None; K_emit = None
    step = dK; refined = False
    while lam/K_IG_model < Kmax - 1e-12:
        if time.time() - t0 > tmax:
            break
        lam_new = lam + step*K_IG_model
        u_prev = dc.u.copy()
        u, info = dc.minimize(lam_new, u0=dc.u)
        if select:
            info = _select_loop(dc, lam_new, K_IG_model) or info
        x = dc.stretch()
        tip = dc.tip_x(x); adv = tip - dc.xc
        if K_init is None and adv > 1e-9 and not refined and not select and step > fine*1.0001:
            dc.u = u_prev; refined = True; step = fine        # step back once and bracket the first separation
            continue
        lam = lam_new
        Kl, kres = dc.local_K(xt=tip)
        ds = dc.damage_stats(x)
        h = dict(K=lam/K_IG_model, KI_loc=float(Kl[0]/K_IG_model), KII_loc=float(Kl[1]/K_IG_model), kres=kres,
                 adv=adv, it=info['it'], conv=info['conv'], t=time.time() - t0, **ds)
        if select: h['nsel'] = int(dc.used.sum())
        hist.append(h)
        for sk in snapK:
            if sk not in snaps and lam/K_IG_model >= sk - 1e-9:
                snaps[sk] = dict(u=dc.u.copy(), x=x.copy(), coh=dc.coh.copy())
        if emit_Ke is not None and K_emit is None and adv < 0.5 and Kl[0] >= emit_Ke:
            K_emit = dict(K=lam/K_IG_model, K_loc=float(Kl[0]/K_IG_model), adv=adv)
        if K_init is None and adv > 1e-9:
            K_init = dict(K=lam/K_IG_model, K_loc_prev=hist[-2]['KI_loc'] if len(hist) > 1 else None, adv=adv,
                          dK=step)
            snaps['init'] = dict(u=dc.u.copy(), x=x.copy(), coh=dc.coh.copy())
            step = dK/2
        if verbose:
            print(f"K {lam/K_IG_model:.4f} Kloc {Kl[0]/K_IG_model:.4f} adv {adv:.2f} sep_on {ds['n_sep_on']} "
                  f"pp_on {ds['n_pp_on']} pp_off {ds['n_pp_off']} sep_off {ds['n_sep_off']} pz {ds['pz']:.2f} "
                  f"offh {ds['off_h']:.2f} it {info['it']} {'' if info['conv'] else 'NC'} "
                  f"{('nsel %d' % h['nsel']) if select else ''} t {time.time()-t0:.0f}", flush=True)
        if adv >= adv_stop:
            break
    snaps['final'] = dict(u=dc.u.copy(), x=dc.stretch().copy(), coh=dc.coh.copy())
    return dict(hist=hist, K_init=K_init, K_emit=K_emit, runtime=time.time() - t0, snaps=snaps)


def _select_loop(dc, lam, KIG, maxrep=200):
    info = None
    for rep in range(maxrep):
        hit, nb = dc.select_events(dc.stretch(), lam/KIG)
        if len(hit) == 0: break
        u, info = dc.minimize(lam, u0=dc.u)
    return info

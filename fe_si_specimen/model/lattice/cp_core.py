"""
cp_core.py -- LPM crystal plasticity (CPLPM, Meng, Wei, Chen, Liu 2021 CMAME 385:114069) in the 3D BCC replica,
faithful to LPM-C plmode 1 (constitutive.c:866-1396 computeBondForceCPMiehe, :1864-1917 computeCab,
initialization.c:639-760 slipSysDefine3D), and its coupling with the particle-level crystallographic strain-Rankine
cleavage criterion with energy-calibrated softening (pc_core criterion 'soft', 4 parameters).

What is replicated from LPM-C plmode 1 (line refs = LPM-C_ref/src):
  * bond-level additive split dL = dL^e + dL^p; bond force from the ELASTIC stretch only (constitutive.c:922-926)
  * trial particle stress from the particle's OWN bonds: f_ij = 2Kn dL^e_ij + 2T D^e_i (only i's multibody sum,
    constitutive.c:963, :1082), opposite-bond weight w = 1/2 (bulk) or 1 (missing / broken opposite bond,
    constitutive.c:967-986) -- the Meng 2021 surface correction
  * Schmid tensors (code ordering s11,s22,s33,s23+s32,s13+s31,s12+s21) and RSS = sigma : P (:997-1009)
  * rate-dependent flow (Meng eq. 26-27): r_a = RSS_a - g_a (1 + eta gamma_a/dt)^(1/p) (:1149-1158)
  * local Newton on the active set with D = Cab + diag(g eta/(p dt)(1+eta gamma/dt)^((1-p)/p)) + h* (1+..)^(1/p)
    (:1168-1213), Cab = -dRSS/dgamma from the particle's own bonds (computeCab), MAXSMALL = 20 inner iterations,
    TOLITER = 1e-4 MPa (= 1e-7 GPa here)
  * active set: start empty; drop the active system with gamma <= 0 and the most negative yield function
    (only if negative, :1253-1277); add the inactive system with the largest positive yield function (:1279-1304);
    cp_maxloop = 10
  * hardening h = h0 sech^2(h0 A/(taus - tau0)), self h, latent q h, applied only to ACTIVE systems
    (cp_dgy = Jact * ..., :1124-1143)
  * plastic bond stretch dLp_ij += L0 n.(sum gamma P).n for each bond of the particle (:1059-1075)
  * global bond force F_ij = 2Kn (dL^e_ij + dL^e_ji)/2 + T (D^e_i + D^e_j) (:1343-1356): this derives from the
    energy E = sum_dir 1/2 Kn m^2 (dL - p)^2 + 1/2 T sum_{i,s} (sum m (dL - p))^2, so the plastic stretches act as
    an eigen-stretch load f_p on the elastic system K u = f_ext + f_p
  * global modified Newton with the ELASTIC stiffness (Meng Table 1); here accelerated by Anderson mixing on the
    same fixed-point map (same converged solution)
Slip sets: '24' = LPM-C lattice 4 (6 {110} x 4 directions incl. both signs); '48' = LPM-C lattice 5 (adds
12 {112}<111> x 2 signs, cp_tau0[1] for {112}).  NOTE: in the public LPM-C, lattice 5 has slip tables only
(no lattice generation / stiffness / computeCab for lattice 5), i.e. the 48-system variant is our completion.

Replica deviations (documented): small-strain kinematics (bond directions fixed), damage factor m included in Cab,
Anderson acceleration, cp_maxloop also applied to the drop branch (LPM-C can cycle there), crack runs: no CP in
the 4a grip-protection band (same practice as LPM-C CT example, sigmay = 1e6 near the wedge).
Extension (criterion ii, NOT in LPM-C): Peierls-type CRSS softening g = g0 - H Gamma_phys (self only, both slip
senses of a physical system), H = tau_c^2 d/(2 gamma_us), floor g_res: the slip energy dissipated per unit
slip-plane area before full softening equals gamma_us (Rice 1992 Peierls concept, crack-band regularised with the
interplanar spacing d of the particle lattice).
Units: lattice constant of the particle lattice a = 1, GPa.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import itertools, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from bc_core import S3, A_FE, FE, BV, BSH, VOIGT, params, compliance, unit, BCCModel, miller_frame, lattice_period
from pc_core import (PCrack, Criterion, t33, v6, pvec, sites, fam_normals, DFT, GAMMA, GPA_A)

S2 = np.sqrt(2.0); S6 = np.sqrt(6.0)
TOLITER = 1e-7          # GPa (LPM-C: 1e-4 MPa)
MAXSMALL = 20
EPSY = 1e-9             # GPa (LPM-C EPS = 1e-6 MPa)

# ---------------------------------------------------------------------- LPM-C slip tables (crystal frame)
_N110 = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
_D110 = [[(-1, 1, 1), (1, -1, -1), (1, -1, 1), (-1, 1, -1)],
         [(1, 1, 1), (-1, -1, -1), (1, 1, -1), (-1, -1, 1)],
         [(-1, 1, 1), (1, -1, -1), (1, 1, -1), (-1, -1, 1)],
         [(1, 1, 1), (-1, -1, -1), (1, -1, 1), (-1, 1, -1)],
         [(1, -1, 1), (-1, 1, -1), (1, 1, -1), (-1, -1, 1)],
         [(1, 1, 1), (-1, -1, -1), (-1, 1, 1), (1, -1, -1)]]
_N112 = [(2, 1, 1), (2, 1, -1), (2, -1, 1), (1, 2, 1), (1, 2, -1), (1, 1, 2), (1, 1, -2), (1, -1, 2), (1, -2, 1),
         (-1, 2, 1), (-1, 1, 2), (-2, 1, 1)]
_D112 = [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, 1, -1), (1, 1, 1), (-1, 1, 1), (1, 1, 1),
         (1, 1, -1), (1, -1, 1), (1, 1, 1)]


def slip_table(kind='48'):
    """returns n (Ns,3), s (Ns,3), fam (Ns,) ['110'|'112'], phys (Ns,) physical-system id (both senses share it)."""
    n, s, fam, phys = [], [], [], []
    k = 0
    for pl, ds in zip(_N110, _D110):
        for q in range(0, 4, 2):
            for sg in (0, 1):
                n.append(unit(pl)); s.append(unit(ds[q + sg])); fam.append('110'); phys.append(k)
            k += 1
    if kind == '48':
        for pl, d in zip(_N112, _D112):
            for sg in (1, -1):
                n.append(unit(pl)); s.append(sg*unit(d)); fam.append('112'); phys.append(k)
            k += 1
    n = np.array(n); s = np.array(s)
    assert np.allclose(np.sum(n*s, 1), 0), 'slip direction not in slip plane'
    # LPM-C order within a {110} plane is (d0, -d0, d1, -d1): reproduce exactly
    return n, s, np.array(fam), np.array(phys)


def schmid6(n, s):
    """LPM-C schmid_tensor: (n0s0, n1s1, n2s2, n1s2+n2s1, n0s2+n2s0, n0s1+n1s0)."""
    return np.column_stack([n[:, 0]*s[:, 0], n[:, 1]*s[:, 1], n[:, 2]*s[:, 2], n[:, 1]*s[:, 2] + n[:, 2]*s[:, 1],
                            n[:, 0]*s[:, 2] + n[:, 2]*s[:, 0], n[:, 0]*s[:, 1] + n[:, 1]*s[:, 0]])


def schmid_factor_uniaxial(d, kind='48'):
    n, s, fam, _ = slip_table(kind)
    d = unit(d)
    P = (n @ d)*(s @ d)
    return P, fam


# ---------------------------------------------------------------------------- vectorised return mapping
def return_map(sig_tr, C6, g_n, A_n, P, prm, H=None):
    """LPM-C computeBondForceCPMiehe local update, vectorised over particles.
    sig_tr (n,6) trial stress; C6 (n,6,6) particle elastic map (eng. strain -> stress); g_n (n,Ns) CRSS; A_n (n,)
    accumulated slip; P (Ns,6) Schmid 6-vectors; prm: dict(p, eta, dt, h0, taus, tau0, q, maxloop);
    H (n,Ns,Ns) optional constant hardening/softening matrix dg_a/dgamma_b (replaces the sech^2 law).
    returns deps (n,6) eng. plastic strain increment, gam (n,Ns), g (n,Ns), A (n,), plastic (n,) bool."""
    n, Ns = g_n.shape
    pp, eta, dt = prm['p'], prm['eta'], prm['dt']
    h0, q = prm.get('h0', 0.0), prm.get('q', 1.0)
    dts = prm.get('taus', 1.0) - prm.get('tau0', 0.0)
    maxloop = prm.get('maxloop', 10)
    RSS = sig_tr @ P.T
    yf = RSS - g_n
    plastic = yf.max(1) > EPSY
    deps = np.zeros((n, 6)); gam = np.zeros((n, Ns)); g = g_n.copy(); A = A_n.copy()
    idx = np.where(plastic)[0]
    if len(idx) == 0:
        return deps, gam, g, A, plastic
    st = sig_tr[idx]; C = C6[idx]; gn = g_n[idx]; An = A_n[idx]
    Cab = np.einsum('ai,nij,bj->nab', P, C, P)
    Hs = H[idx] if H is not None else None
    m = len(idx)
    J = np.zeros((m, Ns), bool)
    done = np.zeros(m, bool); nout = np.zeros(m, int)
    G = np.zeros((m, Ns)); Gs = np.zeros((m, 6)); Gg = gn.copy(); GA = An.copy()
    eye = np.eye(Ns)[None]

    def inner(rows):
        Jr = J[rows].astype(float); gm = np.zeros((len(rows), Ns)); conv = np.zeros(len(rows), bool)
        Cr, Cabr, gnr, Anr, sr = C[rows], Cab[rows], gn[rows], An[rows], st[rows]
        for it in range(MAXSMALL):
            de = (Jr*gm) @ P
            sig = sr - np.einsum('nij,nj->ni', Cr, de)
            Ak = Anr + gm.sum(1)
            if Hs is None and h0 == 0.0:
                gk = gnr
            elif Hs is None:
                hh = h0/np.cosh(h0*Ak/dts)**2
                hhp = -2.0*h0*h0/dts*np.tanh(h0*Ak/dts)*hh
                term = hh[:, None]*((1 - q)*(Jr*gm) + q*np.sum(Jr*gm, 1, keepdims=True))
                gk = gnr + Jr*term
            else:
                gk = gnr + Jr*np.einsum('nab,nb->na', Hs[rows], Jr*gm)
            rss = sig @ P.T
            base = np.maximum(1.0 + gm*eta/dt, 1e-12)
            r = Jr*(rss - gk*base**(1.0/pp))
            # Jacobian (LPM-C :1168-1209)
            t1 = gk*(eta/pp/dt)*base**((1.0 - pp)/pp)
            if Hs is None and h0 == 0.0:
                hstar = None
            elif Hs is None:
                # h_star_mn = sum_d J_d [q + (1-q) d_md][h d_dn + h' gamma_d]  (LPM-C :1174-1188)
                Jg = Jr*gm
                Smat = (q + (1 - q)*np.eye(Ns))[None]*Jr[:, None, :]
                Hdn = hh[:, None, None]*np.eye(Ns)[None] + hhp[:, None, None]*Jg[:, :, None]*np.ones((1, 1, Ns))
                hstar = np.einsum('nmd,ndk->nmk', Smat, Hdn*Jr[:, :, None])
            else:
                hstar = Hs[rows]
            # reduced solve on the active set (identical to LPM-C's full system with identity rows for
            # inactive systems, which decouple)
            kmax = int(Jr.sum(1).max())
            nr = np.linalg.norm(r, axis=1)
            todo = ~conv
            if kmax > 0 and todo.any():
                Jb = Jr[todo] > 0.5
                order = np.argsort(~Jb, axis=1, kind='stable')[:, :kmax]
                valid = np.take_along_axis(Jb, order, 1).astype(float)
                ar = np.arange(len(order))[:, None]
                Dr = Cabr[todo][ar[:, :, None], order[:, :, None], order[:, None, :]]
                if hstar is not None:
                    hs = hstar[todo][ar[:, :, None], order[:, :, None], order[:, None, :]]
                    Dr = Dr + hs*np.take_along_axis(base[todo], order, 1)[:, :, None]**(1.0/pp)
                kk = np.arange(kmax)
                Dr[:, kk, kk] += np.take_along_axis(t1[todo], order, 1)
                vv = valid[:, :, None]*valid[:, None, :]
                Dr = Dr*vv + np.eye(kmax)[None]*(1 - valid)[:, :, None]
                rr_ = np.take_along_axis(r[todo], order, 1)*valid
                dg = np.linalg.solve(Dr, rr_[:, :, None])[:, :, 0]*valid
                gsub = gm[todo]
                np.put_along_axis(gsub, order, np.take_along_axis(gsub, order, 1) + dg, 1)
                gm[todo] = gsub
            conv |= nr <= TOLITER
            if conv.all(): break
        de = (Jr*gm) @ P
        sig = sr - np.einsum('nij,nj->ni', Cr, de)
        Ak = Anr + (Jr*gm).sum(1)
        if Hs is None:
            hh = h0/np.cosh(h0*Ak/dts)**2
            term = hh[:, None]*((1 - q)*(Jr*gm) + q*np.sum(Jr*gm, 1, keepdims=True))
            gk = gnr + Jr*term
        else:
            gk = gnr + Jr*np.einsum('nab,nb->na', Hs[rows], Jr*gm)
        return gm, sig, gk, Ak, de

    for loop in range(3*maxloop + 3):
        rows = np.where(~done)[0]
        if len(rows) == 0: break
        nout[rows] += 1
        gm, sig, gk, Ak, de = inner(rows)
        G[rows] = gm; Gs[rows] = de; Gg[rows] = gk; GA[rows] = Ak
        yfr = sig @ P.T - gk
        Jr = J[rows]
        # drop
        cand = Jr & (gm <= 0.0) & (yfr < 0.0)
        hasd = cand.any(1)
        if hasd.any():
            k = np.argmin(np.where(cand, yfr, np.inf), axis=1)
            rr = rows[hasd]; J[rr, k[hasd]] = False
        # add (only rows without a drop)
        cand2 = (~Jr) & (yfr > 0.0)
        hasa = cand2.any(1) & ~hasd
        if hasa.any():
            k2 = np.argmax(np.where(cand2, yfr, -np.inf), axis=1)
            rr = rows[hasa]; J[rr, k2[hasa]] = True
        fin = (~hasd & ~hasa) | (hasa & (nout[rows] >= maxloop)) | (nout[rows] >= 3*maxloop)
        done[rows[fin]] = True
    Jf = J.astype(float)
    gam[idx] = Jf*G
    deps[idx] = (Jf*G) @ P
    g[idx] = Gg; A[idx] = GA
    return deps, gam, g, A, plastic


# ----------------------------------------------------------------------------------- CP on a BCC LPM lattice
class CPMixin:
    """needs: self.md (BCCModel), self.free (bool dofs), self.solve_rhs(rhs_f), self.b0 (rhs per unit lam),
    self.uf (prescribed dof pattern per unit lam), self.fixed."""

    def cp_setup(self, R, cp, active=None):
        md = self.md; N = md.N; nb = md.nb
        self.cp = cp = dict(cp)
        n, s, fam, phys = slip_table(cp.get('slip', '48'))
        self.sfam = fam; self.sphys = phys
        self.P = schmid6(n @ R.T, s @ R.T)                    # specimen frame
        self.Ns = Ns = len(fam)
        tau = cp['tau']
        self.g0 = np.array([tau[f] for f in fam])
        self.cp_active = np.ones(N, bool) if active is None else active
        # opposite bond (same owner, opposite vector)
        key = {}
        dc = np.round(md.d @ R, 5)
        for b in range(nb):
            key[(md.I[b], tuple(dc[b]))] = b
        self.opp = np.array([key.get((md.I[b], tuple(-dc[b])), -1) for b in range(nb)])
        self.nn6L = md.nn6*md.L0[:, None]                         # L0 * n n (stress-side / eng-strain map)
        rows = ((6*md.I)[:, None] + np.arange(6)[None, :]).ravel()
        self.Ms = sp.csr_matrix(((md.nn6*md.L0[:, None]/md.p['V']).ravel(), (rows, np.repeat(np.arange(nb), 6))),
                                shape=(6*N, nb))
        self.BtF = md.B[:, self.free].T.tocsr()
        self.p_n = np.zeros(nb); self.p_cur = np.zeros(nb)
        self.g_n = np.tile(self.g0, (N, 1)); self.A_n = np.zeros(N); self.gacc = np.zeros((N, Ns))
        self.slip_tot = np.zeros(N)
        self.ever_plastic = np.zeros(N, bool)
        self.Hmat = None
        if cp.get('mode') == 'peierls':
            # Peierls-type softening: dg_a/dgamma_b = -H_a if phys(a) == phys(b); slip displacement = gamma * d
            d = {'110': 1/S2, '112': 1/S6}
            gus = {f: cp['gus'][f]/(1e9*cp['h_phys']) for f in ('110', '112')}   # model units GPa*a
            self.Hval = np.array([tau[f]**2*d[f]/(2*gus[f]) for f in fam])
            self.gres = np.array([cp['gres_frac']*tau[f] for f in fam])
            same = (phys[:, None] == phys[None, :]).astype(float)
            self.Hbase = -self.Hval[:, None]*same
        self.cp_refresh()

    def cp_refresh(self):
        """weights w (opposite-bond surface correction), particle elastic maps C6 (damage m included)."""
        md = self.md; N = md.N
        m = np.asarray(md.alive, float)[md.pair]
        self.mdir = m
        brk = m <= 1e-12
        self.w = np.where((self.opp >= 0), np.where(brk[np.maximum(self.opp, 0)], 1.0, 0.5), 1.0)
        V = md.p['V']; T = md.p['T']
        Q = md.S @ (m[:, None]*self.nn6L)                        # (2N,6)
        a = (self.w*m/V)[:, None]*self.nn6L                       # stress-side (includes L0)
        qv = 2*md.Kn[:, None]*(m[:, None]*self.nn6L) + 2*T*Q[2*md.I + md.sh]
        outer = (a[:, :, None]*qv[:, None, :]).reshape(-1, 36)
        C = np.zeros((N, 36))
        for k in range(36):
            C[:, k] = np.bincount(md.I, weights=outer[:, k], minlength=N)
        self.C6 = C.reshape(N, 6, 6)

    def stress_from(self, e_el):
        """LPM-C yield-check particle stress from own elastic stretches (directed), with w and damage m."""
        md = self.md; m = self.mdir
        me = m*e_el
        D = md.S @ me
        f = m*(2*md.Kn*me + 2*md.p['T']*D[2*md.I + md.sh])
        return (self.Ms @ (self.w*f)).reshape(-1, 6)

    def f_plastic(self, p):
        md = self.md; m = self.mdir
        mp = m*p
        D = md.S @ mp
        v = md.Kn*m*mp + md.p['T']*m*D[2*md.I + md.sh]
        return self.BtF @ v

    def cp_update(self, u):
        """return mapping at displacement u from the committed state; returns p (directed), and state arrays."""
        md = self.md
        dL = md.B @ u
        e_tr = dL - self.p_n
        sig = self.stress_from(e_tr)
        cand = self.cp_active & ((sig @ self.P.T - self.g_n).max(1) > EPSY)
        idx = np.where(cand)[0]
        deps = np.zeros((md.N, 6)); gam = np.zeros((md.N, self.Ns)); g = self.g_n.copy(); A = self.A_n.copy()
        if len(idx):
            H = None
            if self.cp.get('mode') == 'peierls':
                H = np.repeat(self.Hbase[None], len(idx), 0)
                floor = self.g_n[idx] <= self.gres[None, :] + 1e-12
                H[floor] = 0.0
            prm = dict(p=self.cp['p'], eta=self.cp['eta'], dt=self.cp['dt'], h0=self.cp.get('h0', 0.0),
                       taus=self.cp.get('taus', 1.0), tau0=self.cp.get('tau0', 0.0), q=self.cp.get('q', 1.0),
                       maxloop=self.cp.get('maxloop', 10))
            d_, ga_, g_, A_, pl_ = return_map(sig[idx], self.C6[idx], self.g_n[idx], self.A_n[idx], self.P, prm, H)
            deps[idx] = d_; gam[idx] = ga_; g[idx] = g_; A[idx] = A_
            if self.cp.get('mode') == 'peierls':
                # both senses of a physical system share the softened CRSS; floor g_res
                gp = g[idx]
                for ph in np.unique(self.sphys):
                    cols = np.where(self.sphys == ph)[0]
                    gp[:, cols] = gp[:, cols].min(1, keepdims=True)
                g[idx] = np.maximum(gp, self.gres[None, :])
        mbr = self.mdir > 1e-12
        p = self.p_n + mbr*np.einsum('bk,bk->b', self.nn6L, deps[md.I])
        return p, deps, gam, g, A, idx

    def equilibrate(self, lam, x0=None, maxit=400, tol=1e-6, anderson=6, verbose=False):
        """solve K(m) u = lam*b0 + f_p(p(u)) by modified Newton (elastic stiffness) + Anderson mixing."""
        md = self.md; f = self.free
        u = np.zeros(3*md.N); u[self.fixed] = lam*self.uf
        rhs0 = lam*self.b0
        x = self.solve_rhs(rhs0 + self.f_plastic(self.p_n)) if x0 is None else x0.copy()
        Fh, Gh = [], []; xprev = None; fprev = None
        info = dict(it=0, conv=False)
        scale = max(1e-12, np.abs(x).max())
        st = None
        for it in range(maxit):
            u[f] = x
            st = self.cp_update(u)
            gx = self.solve_rhs(rhs0 + self.f_plastic(st[0]))
            fx = gx - x
            err = np.abs(fx).max()
            info['it'] = it + 1
            if err <= tol*max(scale, 1.0) or len(st[5]) == 0 and it > 0:
                x = gx; info['conv'] = True
                u[f] = x; st = self.cp_update(u)
                break
            if anderson and it > 0:
                Fh.append(fx - fprev); Gh.append(gx - xprev)
                if len(Fh) > anderson: Fh.pop(0); Gh.pop(0)
                Fm = np.column_stack(Fh); Gm = np.column_stack(Gh)
                try:
                    gma = np.linalg.lstsq(Fm, fx, rcond=None)[0]
                    xn = gx - Gm @ gma
                except np.linalg.LinAlgError:
                    xn = gx
            else:
                xn = gx
            xprev, fprev = gx.copy(), fx.copy()
            x = xn
            if len(st[5]) == 0 and it == 0:
                continue
        u[f] = x
        self.u_cur = u
        self.st_cur = st
        info['err'] = float(err); info['nplastic'] = int(len(st[5]))
        return u, info

    def commit(self):
        p, deps, gam, g, A, idx = self.st_cur
        self.p_n = p.copy(); self.g_n = g; self.A_n = A
        self.gacc += np.abs(gam)
        self.slip_tot += np.abs(gam).sum(1)
        self.ever_plastic[idx[np.abs(gam[idx]).sum(1) > 0]] = True

    def snapshot(self):
        return (self.p_n.copy(), self.g_n.copy(), self.A_n.copy(), self.gacc.copy(), self.slip_tot.copy(),
                self.ever_plastic.copy())

    def restore(self, s):
        self.p_n, self.g_n, self.A_n, self.gacc, self.slip_tot, self.ever_plastic = [x.copy() for x in s]


# ---------------------------------------------------------------------------------- finite single-crystal cube
class CPCube(CPMixin):
    """BCC cube (side L, units a), crystal direction u1 || z, u2 || y (Meng 2021 sec. 5.1, Table 4).
    BC (as LPM-C FCC example): bottom layer uz = -lam (compression) or +lam (tension) ; top layer uz = 0;
    corner particle fixed; second corner fixed in x,y (no rigid rotation)."""
    def __init__(self, u1, u2, L, p, cp, tension=True):
        ez = unit(u1); ey = unit(u2); ex = np.cross(ey, ez)
        R = np.vstack([ex, ey, ez]); self.R = R
        X = sites(R, (0, 0, 0), (L, L, L))
        X = X - X.min(0)
        self.md = md = BCCModel(X, R, p)
        N = md.N
        z = X[:, 2]; zmin, zmax = z.min(), z.max()
        bot = z < zmin + 0.5; top = z > zmax - 0.5            # boundary layers (0.5a slabs)
        self.bot, self.top = bot, top
        tp = np.where(top)[0]
        c0 = tp[np.argmin(X[tp, 0] + X[tp, 1])]
        c1 = tp[np.argmax(X[tp, 0] - X[tp, 1])]
        fixed = np.concatenate([3*np.where(bot)[0] + 2, 3*tp + 2, [3*c0, 3*c0 + 1, 3*c1 + 1]])
        uf = np.concatenate([np.full(bot.sum(), -1.0 if tension else 1.0), np.zeros(len(tp)), np.zeros(3)])
        fixed, ui = np.unique(fixed, return_index=True); uf = uf[ui]
        self.fixed = fixed; self.uf = uf
        self.free = np.ones(3*N, bool); self.free[fixed] = False
        K = md.K()
        f = self.free
        self.lu = spla.splu(K[f][:, f].tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                            options=dict(SymmetricMode=True))
        self.b0 = -(K[f][:, ~f] @ self.uf)
        self.K = K
        self.full = (md.nbcount == 14) & ~bot & ~top
        self.L = L
        self.cp_setup(R, cp)
        self.Lz = zmax - zmin

    def solve_rhs(self, rhs):
        return self.lu.solve(rhs)

    def response(self, u):
        """average stress (zz) of full-neighbour particles from LPM-C output stress (two-sided bond force),
        reaction force on the bottom layer / area, engineering strain."""
        md = self.md
        dL = md.B @ u
        e_el = dL - self.p_n
        m = self.mdir
        D = md.S @ (m*e_el)
        # LPM-C global bond force: 2Kn*(dLe_ij + dLe_ji)/2 + T(D_i + D_j); directed copies b, b+P
        P_ = md.npair
        dle_avg = 0.5*(e_el[:P_] + e_el[P_:])
        dle = np.concatenate([dle_avg, dle_avg])
        F = 2*md.Kn*dle + md.p['T']*(D[2*md.I + md.sh] + D[2*md.J + md.sh])
        sig = md.particle_stress(F)
        sav = sig[self.full].mean(0)
        return sav


# ------------------------------------------------------------------------------- cracked panel with CP + soft
class CPCrack(PCrack, CPMixin):
    """pc_core.PCrack geometry (periodic along the front, clamped grips, pre-crack, 4a grip protection) with
    CPLPM plasticity and the particle-level strain-Rankine cleavage criterion with saw-tooth softening (pc 'soft').
    Cleavage measure: LSQ particle strain of the ELASTIC bond stretches (dL - dLp)/L0 (LPM-C updateBrittleDamage
    also uses the elastic stretch).  Softening bonds use the pair-averaged elastic stretch."""

    def __init__(self, plane, front, p, crit, cp=None, W=40.0, soft=None, seed=0, **kw):
        PCrack.__init__(self, plane, front, p, crit, W=W, seed=seed, soft=soft, **kw)
        self._factor()
        self.cp_on = cp is not None
        if self.cp_on:
            self.cp_setup(self.R, cp, active=~self.protp)
        else:
            self.cp_setup(self.R, dict(slip='48', tau={'110': 1e9, '112': 1e9}, p=50, eta=1, dt=1), active=np.zeros(self.md.N, bool))

    def _factor(self):
        PCrack._factor(self)
        self.Cinv = None

    def _set_many(self, changes):
        PCrack._set_many(self, changes)
        self.Cinv = None

    def solve_rhs(self, rhs):
        x0 = self.lu.solve(rhs)
        if self.ncol == 0:
            return x0
        if self.Cinv is None:
            self.Cinv = np.linalg.inv(self.C)
        y = self.Cinv @ (self.Vbuf[:, :self.ncol].T @ x0)
        return x0 - self.Zbuf[:, :self.ncol] @ y

    # ---------------------------------------------------------------- state measures
    def elastic_strain_dir(self, u, p):
        md = self.md
        return ((md.B @ u) - p)/md.L0

    def pair_elastic_strain(self, u, p):
        md = self.md; P_ = md.npair
        dL = (md.B @ u)[:P_]
        return (dL - 0.5*(p[:P_] + p[P_:]))/md.L0[:P_]

    def ratios(self, u, p):
        """violation ratios: particles (cleavage initiation) and softening bonds (next tooth)."""
        md = self.md; crit = self.crit
        e = self.elastic_strain_dir(u, p)
        eps = self.particle_strain(e)
        lamP, kP = crit.eval(None, eps, self.used)
        rp = np.where(np.isfinite(lamP), 1.0/np.maximum(lamP*self.thrscale, 1e-300), 0.0)
        rp[self.protp] = 0.0
        rb = np.zeros(md.npair)
        act = np.where((self.tooth >= 1) & (md.alive > 0))[0]
        if len(act):
            eb = self.pair_elastic_strain(u, p)[act]
            ek = self.e_k(self.e0[act], self.uu[act], self.tooth[act])
            rb[act] = np.where(eb > 0, eb/ek, 0.0)
        return rp, kP, rb, e

    def tip_x(self):
        md = self.md
        br = (md.alive <= 0) & (md.sh[:md.npair] == 0)
        return max(self.a0, float(self.xm[br].max())) if br.any() else self.a0

    # ---------------------------------------------------------------- main incremental run
    def run_cp(self, lam_max_fac=2.5, dlam_fac=0.01, max_sub=6000, adv_stop=5.0, band=0.002, over_tol=0.005,
               verbose=False, tmax=3600.0, snap_adv=(0.0, 3.0), stop_on_emit=False):
        t0 = time.time()
        md = self.md; P_ = md.npair; f = self.free
        Xi = md.X[md.I[:P_]]; Xj = md.X[md.J[:P_]]
        self.cross_new = (Xi[:, 1] - self.y0)*(Xj[:, 1] - self.y0) < 0
        # elastic unit solution: first slip and first cleavage (exact, linear)
        xu = self.solve_rhs(self.b0)
        uu = np.zeros(3*md.N); uu[self.fixed] = self.uf; uu[f] = xu
        sig_u = self.stress_from(md.B @ uu)
        rss = sig_u @ self.P.T
        with np.errstate(divide='ignore'):
            ls = np.where(rss > 1e-14, self.g_n/rss, np.inf).min(1)
        ls[~self.cp_active] = np.inf
        lam_slip0 = float(ls.min()) if self.cp_on else np.inf
        rp, kP, rb, _ = self.ratios(uu, np.zeros(md.nb))
        lam_cl0 = float(1.0/rp.max())
        self.lam_slip0, self.lam_cl0 = lam_slip0, lam_cl0
        i_slip0 = int(np.argmin(ls)) if self.cp_on else -1
        self.slip0_sys = None
        if self.cp_on:
            a = int(np.argmin(np.where(rss[i_slip0] > 1e-14, self.g_n[i_slip0]/rss[i_slip0], np.inf)))
            self.slip0_sys = dict(particle=i_slip0, fam=str(self.sfam[a]), sys=a,
                                  x=md.X[i_slip0].tolist())
        lam = 0.97*min(lam_slip0, lam_cl0)
        x = lam*xu
        u, info = self.equilibrate(lam, x0=x)
        self.commit()
        dlam = dlam_fac*lam_cl0; dmin = 2e-4*lam_cl0; dmaxs = 0.04*lam_cl0
        hist = []; ev_log = []
        first_fail = None; first_plastic = None; first_emit = None
        nsub = 0
        snaps = {}
        lam_max = lam_max_fac*lam_cl0
        status = 'lam_max'
        while lam < lam_max:
            if time.time() - t0 > tmax:
                status = 'time'; break
            snap = self.snapshot(); xsave = u[f].copy()
            lam_try = min(lam + dlam, lam_max)
            u, info = self.equilibrate(lam_try, x0=u[f]*(lam_try/lam) if lam > 0 else None)
            rp, kP, rb, e = self.ratios(u, self.st_cur[0])
            rmax = max(rp.max(), rb.max() if len(rb) else 0.0)
            if rmax > 1 + over_tol and dlam > dmin:
                self.restore(snap); u = np.zeros(3*md.N); u[self.fixed] = lam*self.uf; u[f] = xsave
                dlam = max(dlam/2, dmin); continue
            lam = lam_try
            self.commit()
            npl = int(self.ever_plastic.sum())
            if first_plastic is None and npl > 0:
                first_plastic = dict(lam=lam, npl=npl)
            # events at fixed load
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
                        first_fail = dict(lam=lam, particle=int(i), plane=str(self.crit.fam[k]), x=md.X[i].tolist(),
                                          npl=int(self.ever_plastic.sum()))
                    for b in bl:
                        if self.tooth[b] >= 1: continue
                        e0 = max(pe[b], 0.25*self.crit.par['e1'])
                        ush = self.soft['g'][md.sh[b]]/e0
                        if e0 >= ush:
                            changed.append((b, 0.0))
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
                if not changed:
                    break
                if self.ncol + 2*len(changed) > 400:
                    for b, mn in changed: md.alive[b] = mn
                    self._factor()
                else:
                    self._set_many(changed)
                newly = [b for b, mn in changed if mn == 0.0]
                for b in newly: self.broken.append((len(hist), b))
                self._update_A(np.concatenate([[md.I[b], md.J[b]] for b, _ in changed]))
                self.cp_refresh()
                u, info = self.equilibrate(lam, x0=u[f])
                self.commit()
                rp, kP, rb, e = self.ratios(u, self.p_n)
                rmax = max(rp.max(), rb.max())
                nsub += 1; k_sub += 1
                ev_log.append((len(hist), lam, len(sel_p), len(sel_b), len(newly), info['it'], info['nplastic']))
                tip = self.tip_x()
                if tip - self.a0 >= adv_stop:
                    break
            tip = self.tip_x()
            # emission marker (Peierls mode): a physical system fully softened somewhere
            if self.cp.get('mode') == 'peierls' and first_emit is None:
                if np.any(self.g_n <= self.gres[None, :] + 1e-9):
                    ii = np.where((self.g_n <= self.gres[None, :] + 1e-9).any(1))[0]
                    first_emit = dict(lam=lam, n=int(len(ii)), x=md.X[ii[0]].tolist())
                    if stop_on_emit:
                        status = 'emitted'
            Eel = None
            hist.append(dict(lam=lam, adv=tip - self.a0, npl=int(self.ever_plastic.sum()),
                             slipmax=float(self.slip_tot.max()), nfail=len(self.pfail), nbroken=len(self.broken),
                             it=info['it'], conv=info['conv'], nsub=k_sub, t=time.time() - t0))
            for sa in snap_adv:
                if sa not in snaps and tip - self.a0 >= sa and (sa > 0 or first_fail is not None):
                    snaps[sa] = dict(lam=lam, u=u.copy(), slip=self.slip_tot.copy(), m=np.array(md.alive, float).copy())
            if verbose and (len(hist) % 10 == 0 or k_sub):
                print(f"step {len(hist)} lam {lam:.4f} ({lam/lam_cl0:.3f} lcl0) adv {tip - self.a0:.2f} npl {hist[-1]['npl']} "
                      f"slipmax {hist[-1]['slipmax']:.3f} nfail {len(self.pfail)} it {info['it']} sub {k_sub} "
                      f"t {time.time() - t0:.0f}s", flush=True)
            if tip - self.a0 >= adv_stop:
                status = 'advanced'; break
            if status == 'emitted':
                break
            if nsub >= max_sub:
                status = 'max_sub'; break
            if k_sub == 0 and info['it'] < 8:
                dlam = min(dlam*1.3, dmaxs)
        self.hist = hist; self.ev_log = ev_log; self.status = status
        self.first_fail = first_fail; self.first_plastic = first_plastic; self.first_emit = first_emit
        self.snaps = snaps
        self.runtime = time.time() - t0
        return hist

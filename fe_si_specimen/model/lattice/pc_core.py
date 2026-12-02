"""
pc_core.py -- deterministic PARTICLE-level failure criteria for the 3D BCC LPM replica (bc_core.py, paper mapping).

Each particle evaluates its stress (LPM particle stress, sigma_i = sum 1/2 L0 F n n / V) or its strain (least-squares
fit of the bond stretches of its intact bonds, eps : n n = dL/L0) in the CRYSTAL frame.  When the criterion is met
the particle picks a failure plane (a crystallographic plane normal) and breaks only its bonds on one side of that
plane (the side with the larger stretch).  The crack plane is therefore decided by the particle state, not by which
single bond is most stretched.

Criteria (crystal frame):
  rank_s : Rankine on crystallographic planes, stress:  n.sigma.n >= sc_F on {100} (sc100) or {110} (sc110)
  rank_e : Rankine on crystallographic planes, strain:  n.eps.n   >= ec_F; {100} and {111}: e1, {110}: e2
  hill   : cubic Hill quadratic f = F sum (s_ii - s_jj)^2 + G sum s_ij^2 >= 1; plane = max normal traction
           over {100} U {110}
  soft   : rank_e initiation + linear softening of the broken-side bonds (geometric saw-tooth, sequentially linear),
           per-bond envelope energy Kn L0^2 g1 (1st shell) / g2 (2nd shell) calibrated to 2*gamma{100},
           2*gamma{110} (particle = atom).
Solver: event-driven sequentially linear analysis; every bond stiffness change is a rank-2 Woodbury update (generalised
from bc_core.FastCrack to partial damage m in [0,1]: dL_eff = m dL in pair AND multibody terms).
Units: a = 1, GPa.  Nothing in bc_core is modified.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from bc_core import (S3, A_FE, FE, BV, BSH, VOIGT, params, compliance, unit, BCCModel, miller_frame,
                     lattice_period, homog_state, rot_to)

# ------------------------------------------------------------------------------------------- reference data
DFT = {'t100': 12.7, 't110': 32.7, 't111': 27.3,      # ideal tensile, GPa (Friak 2003; Liu 2009 for <110>)
       's112': 7.2, 's110': 7.8}                        # ideal shear <111>{112}, <111>{110} (Clatterbuck 2003)
GAMMA = {'100': 2.542, '110': 2.494, '111': 2.742}     # J/m^2 (Suzudo 2022, DFT-trained NNP; DFT scatter 2.3-2.6)
GPA_A = 1e9*A_FE                                        # J/m^2 per GPa*a  (particle = atom)


def fam_normals(f):
    base = {'100': (1, 0, 0), '110': (1, 1, 0), '111': (1, 1, 1), '112': (1, 1, 2)}[f]
    out = []
    for perm in set(itertools.permutations(base)):
        for sg in itertools.product((1, -1), repeat=3):
            v = np.array(perm, float)*np.array(sg)
            v = v/np.linalg.norm(v)
            if v[np.nonzero(np.abs(v) > 1e-12)[0][0]] < 0: v = -v
            if not any(np.allclose(v, w) for w in out): out.append(v)
    return np.array(out)


def slip_systems():
    """24 systems: 12 {110}<111> + 12 {112}<111>; returns (n, s, family)"""
    dirs = fam_normals('111')
    out = []
    for f in ('110', '112'):
        for n in fam_normals(f):
            for s in dirs:
                if abs(n @ s) < 1e-9: out.append((n, s, f))
    return out


SLIP = slip_systems()


def v6(t):
    return np.array([t[..., 0, 0], t[..., 1, 1], t[..., 2, 2], t[..., 1, 2], t[..., 0, 2], t[..., 0, 1]]).T


def t33(x6):
    x6 = np.atleast_2d(x6)
    t = np.zeros((len(x6), 3, 3))
    t[:, 0, 0], t[:, 1, 1], t[:, 2, 2] = x6[:, 0], x6[:, 1], x6[:, 2]
    t[:, 1, 2] = t[:, 2, 1] = x6[:, 3]; t[:, 0, 2] = t[:, 2, 0] = x6[:, 4]; t[:, 0, 1] = t[:, 1, 0] = x6[:, 5]
    return t


# ------------------------------------------------------------------------------------------------- criteria
class Criterion:
    """kind: rank_s | rank_e | hill | soft.  par: dict of thresholds.  eval() works on stacks of specimen-frame
    tensors; R maps crystal -> specimen (v_spec = R v_cr)."""
    def __init__(self, kind, par, name=None):
        self.kind = kind; self.par = dict(par); self.name = name or kind
        self.strain = kind in ('rank_e', 'soft')
        if kind == 'rank_s':
            fams = [('100', par['sc100']), ('110', par['sc110'])]
        elif kind in ('rank_e', 'soft'):
            fams = [('100', par['e1']), ('111', par['e1']), ('110', par['e2'])]
        elif kind == 'hill':
            fams = [('100', 1.0), ('110', 1.0)]
        self.Ncr = np.vstack([fam_normals(f) for f, _ in fams])
        self.thr = np.concatenate([[t]*len(fam_normals(f)) for f, t in fams])
        self.fam = np.concatenate([[f]*len(fam_normals(f)) for f, _ in fams])
        self.setup(np.eye(3))

    def setup(self, R):
        self.R = R; self.Ns = self.Ncr @ R.T

    def eval(self, sig, eps=None, used=None):
        """returns lam (N,) = load factor at which the criterion is met for the given (unit-load) state and the
        failure-plane index (N,).  used: (N, K) bool, planes already used by the particle."""
        X = eps if self.strain else sig
        t = np.einsum('ka,nab,kb->nk', self.Ns, X, self.Ns)
        if self.kind == 'hill':
            sc = np.einsum('ai,nab,bj->nij', self.R, sig, self.R)       # crystal frame
            d = sc[:, [0, 1, 2], [0, 1, 2]]
            f = self.par['F']*((d[:, 0] - d[:, 1])**2 + (d[:, 1] - d[:, 2])**2 + (d[:, 2] - d[:, 0])**2) + \
                self.par['G']*(sc[:, 1, 2]**2 + sc[:, 0, 2]**2 + sc[:, 0, 1]**2)
            tt = t.copy()
            if used is not None: tt[used] = -np.inf
            k = np.argmax(tt, axis=1)
            lam = np.where(f > 0, 1/np.sqrt(np.maximum(f, 1e-300)), np.inf)
            if used is not None: lam[used.all(1)] = np.inf
            return lam, k
        r = t/self.thr[None, :]
        if used is not None: r[used] = -np.inf
        k = np.argmax(r, axis=1)
        rm = r[np.arange(len(r)), k]
        lam = np.where(rm > 0, 1/np.maximum(rm, 1e-300), np.inf)
        return lam, k


def compl_strain(sig_cr, p):
    S = compliance(p['C11'], p['C12'], p['C44'])
    s6 = v6(sig_cr).reshape(-1, 6)
    e6 = s6 @ S.T
    e6[:, 3:] /= 2
    return t33(e6)


def homog_lambda(crit, sig_cr, p):
    """failure load factor for a homogeneous linear state sig_cr (crystal frame, unit) in the bulk lattice.
    For strain criteria the LSQ particle strain of the perfect lattice equals the continuum strain S:sigma."""
    crit.setup(np.eye(3))
    s = np.atleast_3d(sig_cr).reshape(-1, 3, 3)
    e = compl_strain(s, p)
    lam, k = crit.eval(s, e)
    return lam[0], crit.fam[k[0]], crit.Ncr[k[0]]


# -------------------------------------------------------------------------------- cubic Hill / fits (analytic)
def uni(d):
    d = unit(d); return np.outer(d, d)


def shear(n, s):
    n = unit(n); s = unit(s); return np.outer(n, s) + np.outer(s, n)


def fit_criteria(p):
    """2-parameter fits of each criterion to DFT <100> and <110> (linear elastic bulk lattice)."""
    S = compliance(p['C11'], p['C12'], p['C44'])
    out = {}
    out['rank_s'] = dict(sc100=DFT['t100'], sc110=DFT['t110'])      # <110> cannot be fitted (see report)
    e = compl_strain(uni((1, 0, 0))[None], p)[0]
    e1 = DFT['t100']*e[0, 0]
    e110 = compl_strain(uni((1, 1, 0))[None], p)[0]; n = unit((1, 1, 0))
    e2 = DFT['t110']*(n @ e110 @ n)
    out['rank_e'] = dict(e1=e1, e2=e2)
    # Hill: f = sigma^2 [2F(1-3q) + G q]
    F = 1/(2*DFT['t100']**2)
    G = 4*(1/DFT['t110']**2 - 2*F*(1 - 0.75))
    out['hill'] = dict(F=F, G=G)
    return out


# ------------------------------------------------------------------------------------ particle strain (LSQ)
def pvec(n):
    return np.column_stack([n[:, 0]**2, n[:, 1]**2, n[:, 2]**2, 2*n[:, 1]*n[:, 2], 2*n[:, 0]*n[:, 2],
                            2*n[:, 0]*n[:, 1]])


# ------------------------------------------------------------------------------------------- lattice sites
def sites(R, lo, hi, shift=None):
    corners = np.array(list(itertools.product(*zip(lo, hi))), float)
    cc = corners @ R
    m = int(np.ceil(np.abs(cc).max())) + 3
    g = np.arange(-m, m + 1)
    I, J, K = np.meshgrid(g, g, g, indexing='ij')
    base = np.column_stack([I.ravel(), J.ravel(), K.ravel()]).astype(float)
    pts = np.vstack([base, base + 0.5])
    if shift is not None: pts = pts + np.asarray(shift, float)
    X = pts @ R.T
    eps = 1e-7
    ok = np.all(X >= np.array(lo) - eps, axis=1) & np.all(X < np.array(hi) - eps, axis=1)
    return X[ok]


def poshash(X, seed):
    v = np.array([12.9898 + 0.37*seed, 78.233 + 1.71*seed, 37.719 + 0.53*seed])
    s = np.sin(X @ v)*43758.5453
    return (s - np.floor(s))*2 - 1


# ---------------------------------------------------------------------------------------- cracked specimen
class PCrack:
    """single-edge-cracked panel, periodic along the front (z), clamped grips, mode I by grip opening; failure by a
    particle-level criterion.  Geometry as bc_core.CrackRun (crack midway between the two layers nearest H/2,
    pre-cut over x < a0, bonds within 4a of the grips protected)."""
    def __init__(self, plane, front, p, crit, W=40.0, H=None, nper=None, a0frac=0.35, grip=1.2, noise=2e-3, seed=0,
                 shift=None, frame=None, kg_rel=1e-7, soft=None, nteeth=4):
        H = H or W
        R = miller_frame(plane, front) if frame is None else np.asarray(frame, float)
        per = lattice_period(front)
        nper = nper or int(np.ceil(2.06/per)); Lz = per*nper
        X = sites(R, (0, 0, 0), (W, H, Lz), shift)
        self.md = md = BCCModel(X, R, p, Lz=Lz)
        self.R, self.plane, self.front, self.W, self.H, self.Lz, self.p = R, plane, front, W, H, Lz, p
        N = md.N; P = md.npair
        ys = np.unique(np.round(X[:, 1], 6)); k = np.searchsorted(ys, H/2)
        self.y0 = y0 = 0.5*(ys[k - 1] + ys[k]); self.dsp = ys[k] - ys[k - 1]
        Xi = X[md.I[:P]]; Xj = X[md.J[:P]]
        cross = (Xi[:, 1] - y0)*(Xj[:, 1] - y0) < 0
        xm = 0.5*(Xi[:, 0] + Xj[:, 0])
        self.a0 = a0frac*W
        md.alive = np.ones(P)
        md.alive[cross & (xm < self.a0)] = 0.0
        top = X[:, 1] > H - grip - 1e-9; bot = X[:, 1] < grip - 1e-9
        fixed = np.concatenate([3*np.where(top | bot)[0] + c for c in range(3)])
        uf = np.zeros(len(fixed))
        uf[np.isin(fixed, 3*np.where(top)[0] + 1)] = 0.5
        uf[np.isin(fixed, 3*np.where(bot)[0] + 1)] = -0.5
        o = np.argsort(fixed); self.fixed = fixed[o]; self.uf = uf[o]
        self.free = np.ones(3*N, bool); self.free[self.fixed] = False
        self.protb = (np.minimum(Xi[:, 1], Xj[:, 1]) < grip + 4.0) | (np.maximum(Xi[:, 1], Xj[:, 1]) > H - grip - 4.0)
        self.protp = (X[:, 1] < grip + 4.0) | (X[:, 1] > H - grip - 4.0)
        self.xm = xm; self.ym = 0.5*(Xi[:, 1] + Xj[:, 1])
        self.thrscale = 1 + noise*poshash(np.column_stack([X[:, 0], X[:, 1], np.mod(X[:, 2], Lz)]), seed)
        self.crit = crit; crit.setup(R)
        self.used = np.zeros((N, len(crit.thr)), bool)
        self.kg = kg_rel*p['Kn'][0]
        # adjacency (directed bonds owned by each particle)
        order = np.argsort(md.I, kind='stable'); self.adj_ptr = np.searchsorted(md.I[order], np.arange(N + 1))
        self.adj = order
        self.vij = -md.d                                    # vector from owner I to partner J (specimen frame)
        # LSQ strain machinery
        if crit.strain:
            self.Pv = pvec(md.n)
            nb = md.nb
            rows = ((6*md.I)[:, None] + np.arange(6)[None, :]).ravel()
            self.Q = sp.csr_matrix((self.Pv.ravel(), (rows, np.repeat(np.arange(nb), 6))), shape=(6*N, nb))
            self.Ainv = np.zeros((N, 6, 6)); self._update_A(np.arange(N))
        # softening state (criterion 'soft')
        self.soft = soft; self.nteeth = nteeth
        self.s_state = np.ones(P)             # current stiffness fraction s = m^2
        self.tooth = np.full(P, -1)           # -1: elastic; k>=1 on tooth k
        self.e0 = np.zeros(P); self.uu = np.zeros(P); self.nt = np.zeros(P, int)
        self.events = []; self.broken = []; self.pfail = []

    # ---------------------------------------------------------------- LSQ particle strain
    def _update_A(self, parts):
        md = self.md
        w = (md.alive[md.pair] > 0).astype(float)
        for i in np.unique(parts):
            b = self.adj[self.adj_ptr[i]:self.adj_ptr[i + 1]]
            Pb = self.Pv[b]*w[b][:, None]
            A = Pb.T @ self.Pv[b]
            self.Ainv[i] = np.linalg.pinv(A, rcond=1e-8)

    def particle_strain(self, e):
        md = self.md
        w = (md.alive[md.pair] > 0).astype(float)
        rhs = (self.Q @ (w*e)).reshape(-1, 6)
        x = np.einsum('nij,nj->ni', self.Ainv, rhs)
        return t33(x)

    # ---------------------------------------------------------------- linear solver with Woodbury updates
    def _factor(self):
        md = self.md; f = self.free
        K = md.K()
        Kff = (K[f][:, f] + self.kg*sp.identity(int(f.sum()))).tocsc()
        self.lu = spla.splu(Kff, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        self.b0 = -(K[f][:, ~f] @ self.uf)
        self.u0 = self.lu.solve(self.b0)
        self.Bf = md.B[:, f].tocsr()
        nf = int(f.sum())
        self.Vbuf = np.zeros((nf, 64)); self.Zbuf = np.zeros((nf, 64)); self.ncol = 0
        self.C = np.zeros((0, 0)); self.Vu0 = np.zeros(0); self.Minv_blocks = []

    def _set_many(self, changes):
        """apply several bond-factor changes as one stacked Woodbury update (exact; h of each bond is evaluated
        after the preceding changes of the batch)."""
        md = self.md; T = md.p['T']
        cols = []; Mis = []
        for b, mnew in changes:
            mold = md.alive[b]
            if abs(mnew - mold) < 1e-15: continue
            dd = mnew - mold
            g = self.Bf[b].toarray().ravel()
            i, j, s = md.I[b], md.J[b], md.sh[b]
            h = self._hsum(i, s) + self._hsum(j, s)
            Kn = md.Kn[b]
            M = np.array([[2*Kn*(mnew**2 - mold**2) + 2*T*dd*dd, T*dd], [T*dd, 0.0]])
            cols += [g, h]; Mis.append(np.linalg.inv(M))
            md.alive[b] = mnew
        if not cols: return
        V = np.column_stack(cols); nn = V.shape[1]
        Z = self.lu.solve(V)
        Mi = np.zeros((nn, nn))
        for q, B in enumerate(Mis): Mi[2*q:2*q + 2, 2*q:2*q + 2] = B
        k = self.ncol
        while k + nn > self.Vbuf.shape[1]:
            nV = np.zeros((self.Vbuf.shape[0], 2*self.Vbuf.shape[1])); nZ = np.zeros_like(nV)
            nV[:, :k] = self.Vbuf[:, :k]; nZ[:, :k] = self.Zbuf[:, :k]; self.Vbuf, self.Zbuf = nV, nZ
        if k:
            top = self.Vbuf[:, :k].T @ Z
            self.C = np.block([[self.C, top], [top.T, Mi + V.T @ Z]])
        else:
            self.C = Mi + V.T @ Z
        self.Vu0 = np.concatenate([self.Vu0, V.T @ self.u0])
        self.Vbuf[:, k:k + nn] = V; self.Zbuf[:, k:k + nn] = Z; self.ncol = k + nn

    def _set(self, b, mnew):
        self._set_many([(b, mnew)])

    def _hsum(self, i, s):
        """sum over particle i's bonds of shell s of m_b * (bond row), free dofs (state before the change)."""
        md = self.md
        bb = self.adj[self.adj_ptr[i]:self.adj_ptr[i + 1]]
        bb = bb[md.sh[bb] == s]
        w = md.alive[md.pair[bb]]
        return np.asarray(self.Bf[bb].T @ w).ravel()

    def _solve(self):
        if self.ncol == 0: return self.u0
        y = np.linalg.solve(self.C, self.Vu0)
        return self.u0 - self.Zbuf[:, :self.ncol] @ y

    def solve_unit_full(self):
        u = np.zeros(3*self.md.N); u[self.fixed] = self.uf; u[self.free] = self._solve()
        return u

    # ---------------------------------------------------------------- softening (saw-tooth, energy-equivalent)
    # geometric saw-tooth (Rots-type SLA): stiffness s_k = A^k on the linear envelope F/F0 = (u - e)/(u - e0);
    # the last tooth (envelope force <= 10% of F0) drops to zero; u is replaced by the energy-equivalent u'.
    TA = 0.5

    def ntooth(self, e0, u):
        k = np.arange(1, 60); sk = self.TA**k
        ek = e0*u/(sk*(u - e0) + e0)
        f = sk*ek/e0
        return int(k[np.argmax(f <= 0.1)]) + 1

    def e_k(self, e0, u, k):
        sk = self.TA**np.asarray(k, float)
        return e0*u/(sk*(u - e0) + e0)

    def s_k(self, e0, u, k, nt):
        return np.where(np.asarray(k) >= nt, 0.0, self.TA**np.asarray(k, float))

    def sawtooth_energy(self, e0, u, nt):
        k = np.arange(nt + 1)
        s = self.s_k(e0, u, k, nt); ek = self.e_k(e0, u, k)
        return np.sum((s[:-1] - s[1:])*ek[:-1]**2)

    def equiv_u(self, e0, u):
        """(u', nt): envelope ultimate strain and tooth count whose saw-tooth dissipates the envelope energy e0*u."""
        target = e0*u
        lo, hi = 0.3*u, 2*u
        f = lambda x: self.sawtooth_energy(e0, x, self.ntooth(e0, x))
        while f(lo) > target and lo > 1.01*e0: lo = max(0.5*lo, 1.01*e0)
        while f(hi) < target: hi *= 2
        for _ in range(60):
            mid = 0.5*(lo + hi)
            if f(mid) < target: lo = mid
            else: hi = mid
        up = 0.5*(lo + hi)
        return up, self.ntooth(e0, up)

    # ---------------------------------------------------------------- event loop
    def run(self, max_events=4000, stop_drop=0.02, stop_x=None, refac=400, verbose=False, tipcheck=True):
        md = self.md; P = md.npair; crit = self.crit
        stop_x = stop_x if stop_x is not None else self.W - 3.0
        self._factor()
        Fpk = 0.0
        self.tip = None
        for ev in range(max_events):
            u = self.solve_unit_full()
            dL = md.B @ u
            e = dL/md.L0
            Fb = md.bond_forces(dL)
            sig = t33(md.particle_stress(Fb))
            eps = self.particle_strain(e) if crit.strain else None
            lamP, kP = crit.eval(sig, eps, self.used)
            lamP = lamP*self.thrscale
            lamP[self.protp] = np.inf
            lp = lamP.min() if len(lamP) else np.inf
            lb = np.inf
            if self.soft is not None:
                act = np.where((self.tooth >= 1) & (md.alive > 0))[0]
                if len(act):
                    eb = e[act]
                    ek = self.e_k(self.e0[act], self.uu[act], self.tooth[act])
                    lam_b = np.where(eb > 1e-14, ek/np.maximum(eb, 1e-300), np.inf)
                    jb = np.argmin(lam_b); lb = lam_b[jb]; bsel = act[jb]
            lam = min(lp, lb)
            if not np.isfinite(lam) or lam <= 0: break
            E = md.energy(dL); F = 2*E*lam; Fpk = max(Fpk, F)
            if ev == 0 and tipcheck:
                self.tip = self.tip_state(sig*lam)
            changed = []
            if lp <= lb:
                parts = np.where(lamP <= lp*(1 + 1e-9))[0]
                for i in parts:
                    k = kP[i]
                    self.used[i, k] = True
                    if self.soft is not None: self.used[i, :] = True      # one failure plane per particle
                    bl = self.halfspace(i, crit.Ns[k], e)
                    self.pfail.append((ev, int(i), str(crit.fam[k]), int(k), len(bl)))
                    for b in bl:
                        if self.soft is None:
                            changed.append((b, 0.0))
                        else:
                            if self.tooth[b] >= 1: continue           # already softening
                            e0 = max(lam*e[b], 0.25*crit.par['e1'])   # unstretched bonds: reference strain
                            ush = self.soft['g'][md.sh[b]]/e0
                            if e0 >= ush:
                                changed.append((b, 0.0))
                            else:
                                self.e0[b] = e0; self.uu[b], self.nt[b] = self.equiv_u(e0, ush); self.tooth[b] = 1
                                self.s_state[b] = float(self.s_k(e0, self.uu[b], 1, self.nt[b]))
                                changed.append((b, np.sqrt(self.s_state[b])))
                etype = 0
            else:
                b = bsel; etype = 1
                self.tooth[b] += 1
                snew = float(self.s_k(self.e0[b], self.uu[b], self.tooth[b], self.nt[b]))
                if snew <= 1e-12:
                    snew = 0.0
                self.s_state[b] = snew
                changed.append((b, np.sqrt(snew)))
            if self.ncol + 2*len(changed) > refac:
                for b, mn in changed: md.alive[b] = mn
                self._factor()
            else:
                self._set_many(changed)
            newly = [b for b, mn in changed if mn == 0.0]
            for b in newly: self.broken.append((ev, b))
            if self.crit.strain and changed:
                self._update_A(np.concatenate([[md.I[b], md.J[b]] for b, _ in changed]))
            self.events.append((ev, etype, float(lam), float(F), float(E), len(changed), len(newly)))
            if verbose and ev % 50 == 0:
                print(ev, etype, round(lam, 5), round(F, 3), len(changed), len(self.broken), flush=True)
            sep = [b for b in newly if md.sh[b] == 0]
            if (sep and self.xm[sep].max() > stop_x) or (ev > 10 and F < stop_drop*Fpk):
                break
        return self.events

    def halfspace(self, i, n, e):
        """bonds of particle i on the more-stretched side of the plane with normal n (specimen frame)."""
        md = self.md
        b = self.adj[self.adj_ptr[i]:self.adj_ptr[i + 1]]
        pb = md.pair[b]
        ok = (md.alive[pb] > 0) & (~self.protb[pb])
        c = (self.vij[b] @ n)/md.L0[b]
        plus = ok & (c > 1e-6); minus = ok & (c < -1e-6)
        sp_ = np.sum(e[b][plus]*c[plus]**2); sm = np.sum(e[b][minus]*c[minus]**2)
        sel = plus if sp_ >= sm else minus
        return np.unique(pb[sel])

    def tip_state(self, sig):
        """resolved shear (24 bcc slip systems) and max crystallographic normal traction near the initial tip."""
        X = self.md.X
        r = np.hypot(X[:, 0] - self.a0, X[:, 1] - self.y0)
        near = np.where(r < 2.5)[0]
        out = dict(tau110=0.0, tau112=0.0, t100=0.0, t110=0.0)
        for n, s, f in SLIP:
            ns = self.R @ n; ss = self.R @ s
            tau = np.abs(np.einsum('a,nab,b->n', ns, sig[near], ss)).max()
            out['tau' + f] = max(out['tau' + f], float(tau))
        for f in ('100', '110'):
            for n in fam_normals(f):
                ns = self.R @ n
                out['t' + f] = max(out['t' + f], float(np.einsum('a,nab,b->n', ns, sig[near], ns).max()))
        return out

    def solve_unit_energy(self):
        self._factor()
        u = self.solve_unit_full()
        return self.md.energy(self.md.B @ u)


# ------------------------------------------------------------------------- rigid separation (layered model)
def sep_energy(m, crit, p, soft=None, a_si=A_FE, nstep=6000, dmax=None, ret_curve=False):
    """Energy per unit area to separate two half-crystals rigidly across the plane with normal m (crystal frame),
    with particle-level failure (crit) and optional softening (soft = dict(u=(u1,u2))).  Exact for the perfect
    lattice: all particles at the same height are equivalent.  Returns Gamma in GPa*a."""
    m = unit(m); a = p['a']
    b = BV*a; L0 = np.linalg.norm(b, axis=1); nb = b/L0[:, None]; cosm = nb @ m
    pts = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)], float)
    pts = np.vstack([pts, pts + 0.5])*a
    hs = np.unique(np.round(pts @ m, 9)); dsp = np.min(np.diff(hs))
    rho = 2/a**3*dsp
    K = int(np.ceil(np.abs(b @ m).max()/dsp)) + 2
    z = np.concatenate([-dsp/2 - dsp*np.arange(K)[::-1], dsp/2 + dsp*np.arange(K)])
    nc = len(z)
    zp = z[:, None] + (b @ m)[None, :]                     # partner height
    cls = {round(v, 6): k for k, v in enumerate(z)}
    pc = np.array([[cls.get(round(v, 6), -1) for v in row] for row in zp])
    cross = (np.sign(z)[:, None] != np.sign(zp))
    up = (z[:, None] < 0) & cross                         # crossing, owner below
    opp = np.array([[np.where(np.all(np.isclose(b, -b[q]), axis=1))[0][0] for q in range(14)]]*nc)
    Kn = p['Kn'][BSH]; T = p['T']; V = p['V']
    Pv = pvec(nb)
    crit.setup(np.eye(3))
    used = np.zeros((nc, len(crit.thr)), bool)
    mm = np.ones((nc, 14))                                 # damage per slot
    s_state = np.ones((nc, 14)); e0 = np.zeros((nc, 14)); soft_on = np.zeros((nc, 14), bool)
    sgn = np.where(cross, np.sign(zp - z[:, None]), 0.0)   # stretch = delta * sgn * cos
    stretch1 = sgn*cosm[None, :]                            # per unit delta

    def state(delta):
        dLs = delta*stretch1*mm
        D = np.stack([dLs[:, BSH == s].sum(1) for s in (0, 1)], 1)
        Dp = np.where(pc >= 0, D[np.clip(pc, 0, None), BSH[None, :]], 0.0)
        F = mm*(2*Kn[None, :]*dLs + T*(D[:, BSH] + Dp))
        sig = np.einsum('cq,qa,qb->cab', 0.5*L0[None, :]*F, nb, nb)/V
        e = delta*stretch1/L0[None, :]
        w = (mm > 0).astype(float)
        eps = np.zeros((nc, 3, 3))
        for c in range(nc):
            A = (Pv*w[c][:, None]).T @ Pv
            x = np.linalg.pinv(A, rcond=1e-8) @ ((Pv*w[c][:, None]).T @ e[c])
            eps[c] = t33(x)[0]
        trac = rho*np.sum(np.where(up, F*cosm[None, :], 0.0))
        Epa = rho*np.sum(np.where(up, Kn[None, :]*dLs**2, 0.0)) + rho*0.5*T*np.sum(D**2)
        return sig, eps, e, trac, Epa

    def fail_class(c, k, e):
        n = crit.Ns[k]
        cq = (b @ n)/L0
        ok = mm[c] > 0
        plus = ok & (cq > 1e-6); minus = ok & (cq < -1e-6)
        spl = np.sum(e[c][plus]*cq[plus]**2); smi = np.sum(e[c][minus]*cq[minus]**2)
        return np.where(plus if spl >= smi else minus)[0]

    def kill(c, q, val):
        mm[c, q] = val
        if pc[c, q] >= 0: mm[pc[c, q], opp[c, q]] = val

    if soft is None:
        # event driven, piecewise linear in delta
        G = 0.0; delta = 0.0; events = []
        for it in range(2000):
            if not np.any(up & (mm > 0)): break
            sig, eps, e, trac, Epa = state(1.0)
            lam, kk = crit.eval(sig, eps if crit.strain else None, used)
            c = int(np.argmin(lam)); dl = max(lam[c], delta)
            if not np.isfinite(dl): break
            delta = dl
            _, _, e_, _, E1 = state(delta)
            used[c, kk[c]] = True
            qs = fail_class(c, kk[c], e_)
            for q in qs: kill(c, q, 0.0)
            _, _, _, _, E2 = state(delta)
            G += E1 - E2
            events.append((float(delta), float(z[c]), str(crit.fam[kk[c]])))
        stuck = bool(np.any(up & (mm > 0)))
        if stuck:                                  # some crossing bonds never selected: count their stored energy
            G += state(delta)[4]
        return dict(Gamma=G, Gamma_Jm2=G*1e9*a_si, events=events[:12], dsp=dsp, stuck=stuck,
                    nevents=len(events))
    # softening: incremental delta
    gsh = np.asarray(soft['g'], float)          # per-bond envelope energy e0*u (units Kn L0^2), per shell
    uslot = np.ones((nc, 14))
    dd = dmax/nstep if dmax else 5e-4
    W = 0.0; delta = 0.0; tr_prev = 0.0; curve = []
    for it in range(40000):
        delta += dd
        for rep in range(20):
            sig, eps, e, trac, Epa = state(delta)
            # damage update of softening slots (secant, monotone)
            on = soft_on & (mm > 0)
            if on.any():
                uu = uslot
                ee = e
                snew = np.where(ee >= uu, 0.0, np.where(ee > e0, e0*(uu - ee)/np.maximum(ee*(uu - e0), 1e-300), 1.0))
                snew = np.minimum(s_state, np.clip(snew, 0, 1))
                s_state[on] = snew[on]
                for c, q in zip(*np.where(on)):
                    kill(c, q, np.sqrt(s_state[c, q]))
            sig, eps, e, trac, Epa = state(delta)
            lam, kk = crit.eval(sig, eps if crit.strain else None, used)
            hit = np.where(lam <= 1.0 + 1e-12)[0]     # lam is relative to the current delta (state at delta)
            if len(hit) == 0: break
            for c in hit:
                used[c, kk[c]] = True
                for q in fail_class(c, kk[c], e):
                    if soft_on[c, q]: continue
                    e00 = e[c, q]
                    uq = gsh[BSH[q]]/max(e00, 1e-12)
                    if e00 <= 1e-3 or e00 >= uq:
                        kill(c, q, 0.0); continue
                    for (cc, qq) in ((c, q), (pc[c, q], opp[c, q])):
                        if cc >= 0:
                            soft_on[cc, qq] = True; e0[cc, qq] = e00; s_state[cc, qq] = 1.0; uslot[cc, qq] = uq
        sig, eps, e, trac, Epa = state(delta)
        W += 0.5*(trac + tr_prev)*dd; tr_prev = trac
        if ret_curve and it % 10 == 0: curve.append((delta, trac))
        if not np.any(up & (mm > 0)) and it > 5: break
    out = dict(Gamma=W, Gamma_Jm2=W*1e9*a_si, dsp=dsp, delta_end=delta)
    if ret_curve: out['curve'] = curve
    return out

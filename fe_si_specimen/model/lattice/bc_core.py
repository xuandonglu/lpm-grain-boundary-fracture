"""
bc_core.py -- 3D BCC replica of LPM-C (ymlasu/LPM-C @8568a0b), elastic + brittle bond failure.

Faithful to LPM-C for lattice==4 (BCC):
  initialization.c:461-479  BCC lattice, lattice constant a = 4r/sqrt(3); shell 1 = 8 bonds along <111>, |d| = 2r;
                            shell 2 = 6 bonds along <100>, |d| = 4r/sqrt(3) = a;  V = 32 sqrt(3)/9 r^3 = a^3/2
  neighbor.c:9-44           neighbour cut-offs 1.01*2r and 1.01*a, nsign 0/1
  stiffness.c:238-266       Kn1 = sqrt3 r C44 ; Kn2 = r (C11-C12)/sqrt3 ; T = sqrt3 r (C12 + C44)/14   <-- CODE
                            Meng et al. 2021 CMAME eq.(8) (paper):   T = sqrt3 r (C12 - C44)/14       <-- PAPER
                            Only the PAPER sign reproduces C11, C12, C44 (verified in bc_verify.py).
  constitutive.c:228-283    F_ij = 2 Kn dL_ij + T (D_i^s + D_j^s), D_i^s = sum of intact bond stretches of i in shell s
                            broken bonds: dL *= damage_broken (=0) -> excluded from D as well
  lpm_basic.c:53-125        sigma_i = sum_j w/V L0 F n(x)n, w = 1/2 in the bulk
  constitutive.c:1437-1526  brittle damage (plmode 6): bond breaks when dL/L0 >= critical_bstrain (ONE value for
                            both shells), at most nbreak bonds per iteration (largest strain first).

Replica choices (not LPM-C):  small-strain kinematics in the crack runs (bond directions fixed); event-driven
sequentially-linear breaking (one bond / one tie-group per event = LPM-C with nbreak=1 and infinitely small load
steps); optional periodicity along the crack front (LPM-C has no PBC; pbc[] is unused).
Undirected bonds: LPM-C stores i->j and j->i separately but both carry the same strain, so they break together.
Units: a = 1 (lattice constant), stresses in GPa.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

S3 = np.sqrt(3.0)
A_FE = 2.8665e-10                    # m, alpha-Fe lattice constant
FE = dict(C11=236.0, C12=140.0, C44=116.0)    # GPa, alpha-Fe (Meng 2021 CMAME, ref [51]); within the target range

SH1 = np.array([(i, j, k) for i in (1, -1) for j in (1, -1) for k in (1, -1)], float) * 0.5   # in units of a
SH2 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
BV = np.vstack([SH1, SH2])           # 14 bond vectors (crystal frame, units of a)
BSH = np.array([0]*8 + [1]*6)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def params(C11=FE['C11'], C12=FE['C12'], C44=FE['C44'], a=1.0, mapping='paper'):
    r = S3*a/4
    Kn1 = S3*r*C44
    Kn2 = r*(C11 - C12)/S3
    T = S3*r*((C12 - C44) if mapping == 'paper' else (C12 + C44))/14.0
    return dict(C11=C11, C12=C12, C44=C44, a=a, r=r, Kn=np.array([Kn1, Kn2]), T=T, V=a**3/2,
                L=np.array([S3*a/2, a]), mapping=mapping)


def compliance(C11, C12, C44):
    C = np.zeros((6, 6))
    C[:3, :3] = C12; np.fill_diagonal(C[:3, :3], C11); C[3, 3] = C[4, 4] = C[5, 5] = C44
    return np.linalg.inv(C)


def unit(v):
    v = np.asarray(v, float); return v/np.linalg.norm(v)


def uniaxial_strain(d, p):
    """small-strain tensor (crystal frame) per unit uniaxial stress along d (continuum, cubic)."""
    S = compliance(p['C11'], p['C12'], p['C44'])
    d = unit(d); sig = np.outer(d, d)
    s6 = np.array([sig[i, j] for i, j in VOIGT])
    e6 = S @ s6
    e = np.zeros((3, 3))
    for k, (i, j) in enumerate(VOIGT):
        if k < 3: e[i, j] = e6[k]
        else: e[i, j] = e[j, i] = e6[k]/2
    return e


# ------------------------------------------------------------------------------------------- lattice generation
def bcc_sites(R, lo, hi, period_z=None):
    """BCC sites (lattice constant 1) rotated by R (rows = specimen axes in crystal coords), kept inside the box
    lo <= x < hi (specimen frame). Returns positions (specimen frame)."""
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [lo[0], hi[1], lo[2]], [lo[0], lo[1], hi[2]],
                        [hi[0], hi[1], lo[2]], [hi[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]]])
    cc = corners @ R          # crystal coords of box corners
    m = int(np.ceil(np.abs(cc).max())) + 2
    g = np.arange(-m, m + 1)
    I, J, K = np.meshgrid(g, g, g, indexing='ij')
    base = np.column_stack([I.ravel(), J.ravel(), K.ravel()]).astype(float)
    pts = np.vstack([base, base + 0.5])
    X = pts @ R.T
    eps = 1e-7
    ok = np.all(X >= np.array(lo) - eps, axis=1) & np.all(X < np.array(hi) - eps, axis=1)
    return X[ok]


class BCCModel:
    """BCC LPM model, directed bonds (i->j and j->i), optional periodicity along z (specimen frame)."""
    def __init__(self, X, R, p, Lz=None):
        self.X = X; self.N = N = len(X); self.p = p; self.R = R; self.Lz = Lz
        L1, L2 = p['L']
        if Lz is not None:
            assert Lz > 2.05*L2, 'periodic length too short (double images)'
            Xs = X - X.min(0); Xs[:, 2] = np.mod(X[:, 2], Lz); Xs[Xs[:, 2] >= Lz, 2] -= Lz; Xs[Xs[:, 2] < 0, 2] = 0.0
            box = np.array([Xs[:, 0].max()*3 + 10, Xs[:, 1].max()*3 + 10, Lz])
            tree = cKDTree(Xs, boxsize=box)
        else:
            Xs = X; tree = cKDTree(Xs)
        pairs = tree.query_pairs(1.01*L2, output_type='ndarray')
        d = X[pairs[:, 0]] - X[pairs[:, 1]]
        if Lz is not None:
            d[:, 2] -= Lz*np.round(d[:, 2]/Lz)
        dist = np.linalg.norm(d, axis=1)
        sh = np.where(dist < 1.01*L1, 0, 1)
        # directed bonds: (i,j,d=Xi-Xj) and (j,i,-d)
        self.I = np.concatenate([pairs[:, 0], pairs[:, 1]]); self.J = np.concatenate([pairs[:, 1], pairs[:, 0]])
        self.d = np.vstack([d, -d]); self.sh = np.concatenate([sh, sh])
        self.L0 = np.concatenate([dist, dist]); self.n = self.d/self.L0[:, None]
        self.npair = len(pairs); nb = self.nb = 2*len(pairs)
        self.pair = np.concatenate([np.arange(len(pairs)), np.arange(len(pairs))])   # undirected id
        self.Kn = p['Kn'][self.sh]
        I, J = self.I, self.J
        rows = np.repeat(np.arange(nb), 6)
        cols = np.column_stack([3*I, 3*I + 1, 3*I + 2, 3*J, 3*J + 1, 3*J + 2]).ravel()
        vals = np.column_stack([self.n, -self.n]).ravel()
        self.B = sp.csr_matrix((vals, (rows, cols)), shape=(nb, 3*N))     # dL = n.(u_i - u_j)
        self.S = sp.csr_matrix((np.ones(nb), (2*I + self.sh, np.arange(nb))), shape=(2*N, nb))
        self.Aown = sp.csr_matrix((self.n.ravel(), (np.column_stack([3*I, 3*I + 1, 3*I + 2]).ravel(),
                                                     np.repeat(np.arange(nb), 3))), shape=(3*N, nb))
        self.nbcount = np.bincount(I, minlength=N)
        self.nn6 = np.column_stack([self.n[:, i]*self.n[:, j] for i, j in VOIGT])
        self.alive = np.ones(self.npair, bool)

    def K(self, alive=None):
        alive = self.alive if alive is None else alive
        m = alive[self.pair].astype(float)
        Bm = sp.diags(m) @ self.B
        SB = (self.S @ Bm).tocsr()
        return (Bm.T @ sp.diags(self.Kn) @ Bm + self.p['T']*(SB.T @ SB)).tocsr()

    def bond_forces(self, dL, alive=None):
        alive = self.alive if alive is None else alive
        m = alive[self.pair].astype(float)
        dL = dL*m
        D = self.S @ dL
        F = (2*self.Kn*dL + self.p['T']*(D[2*self.I + self.sh] + D[2*self.J + self.sh]))*m
        return F

    def particle_stress(self, F):
        c = 0.5/self.p['V']*self.L0*F
        return np.column_stack([np.bincount(self.I, weights=c*self.nn6[:, k], minlength=self.N) for k in range(6)])

    def energy(self, dL, alive=None):
        alive = self.alive if alive is None else alive
        m = alive[self.pair].astype(float)
        dL = dL*m
        D = self.S @ dL
        return 0.5*np.sum(self.Kn*dL**2) + 0.5*self.p['T']*np.sum(D**2)


# ------------------------------------------------------------------------------- homogeneous (ideal) strength
def homog_state(Fdef, p, alive14, nonlinear=True):
    """per-particle energy, Cauchy stress (and LPM-C output stress) and bond strains for homogeneous deformation
    gradient Fdef (crystal frame).  alive14: (14,) bool."""
    b0 = BV*p['a']; L0 = np.linalg.norm(b0, axis=1)
    if nonlinear:
        b = b0 @ Fdef.T; l = np.linalg.norm(b, axis=1); dL = l - L0; n = b/l[:, None]
    else:
        E = 0.5*(Fdef + Fdef.T) - np.eye(3)
        n0 = b0/L0[:, None]; dL = L0*np.einsum('bi,ij,bj->b', n0, E, n0); n = n0; l = L0
    m = alive14.astype(float); dL = dL*m
    D = np.array([dL[BSH == 0].sum(), dL[BSH == 1].sum()])
    Kn = p['Kn'][BSH]
    W = 0.5*np.sum(Kn*dL**2) + 0.5*p['T']*np.sum(D**2)          # per particle (each bond shared: 1/2 Kn per end)
    Fb = (2*Kn*dL + 2*p['T']*D[BSH])*m                            # homogeneous: D_i = D_j
    J = np.linalg.det(Fdef) if nonlinear else 1.0
    sig = np.einsum('b,bi,bj->ij', 0.5*Fb*l, n, n)/(p['V']*J)     # Cauchy (virial)
    sig_lpmc = np.einsum('b,bi,bj->ij', 0.5*Fb*L0, n, n)/p['V']    # LPM-C formula (L0, V0, current n)
    return W, sig, sig_lpmc, dL/L0


def rot_to(d):
    """rotation Q with Q[0] = unit(d) (rows = new axes in crystal frame)."""
    e1 = unit(d)
    t = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
    e2 = unit(np.cross(t, e1)); e3 = np.cross(e1, e2)
    return np.vstack([e1, e2, e3])


def uniaxial_path(d, p, sc, nonlinear=True, emax=0.4, nstep=400, progressive=True):
    """uniaxial stress along crystal direction d.  Axial engineering strain prescribed, 5 lateral/shear stretch
    components relaxed to zero stress.  Brittle families: when dL/L0 >= sc[shell] the bond (and its symmetry
    images that also exceed) breaks; equilibrium re-solved at the same strain.  Returns dict with path."""
    from scipy.optimize import least_squares
    Q = rot_to(d)
    alive = np.ones(14, bool)
    x = np.zeros(5)
    out = dict(eps=[], sig=[], sig_lpmc=[], events=[], first=None)

    def Fof(e11, x):
        U = np.array([[e11, x[3], x[4]], [x[3], x[0], x[2]], [x[4], x[2], x[1]]])   # symmetric stretch - I (rotated)
        return np.eye(3) + Q.T @ U @ Q

    def resid(x, e11):
        _, sig, _, _ = homog_state(Fof(e11, x), p, alive, nonlinear)
        s = Q @ sig @ Q.T
        return np.array([s[1, 1], s[2, 2], s[1, 2], s[0, 1], s[0, 2]])

    # elastic guess
    eu = uniaxial_strain(d, p); eu = Q @ eu @ Q.T; eu = eu/eu[0, 0]
    sig_scale = p['C11']
    for k in range(1, nstep + 1):
        e11 = emax*k/nstep
        if k == 1:
            x = np.array([eu[1, 1], eu[2, 2], eu[1, 2], eu[0, 1], eu[0, 2]])*e11
        for rep in range(20):
            sol = least_squares(resid, x, args=(e11,), xtol=1e-14, ftol=1e-14, gtol=1e-14)
            x = sol.x
            W, sig, sigl, strain = homog_state(Fof(e11, x), p, alive, nonlinear)
            s = Q @ sig @ Q.T
            if np.abs(sol.fun).max() > 1e-6*sig_scale:
                out['unstable_at'] = e11; out['eps'].append(e11); out['sig'].append(np.nan)
                out['sig_lpmc'].append(np.nan)
                return out
            over = alive & (strain >= sc[BSH] - 1e-12)
            if not over.any() or not progressive:
                break
            # exact crossing: bisect strain for the first event (for the first-failure stress)
            if out['first'] is None:
                lo, hi = (k - 1)*emax/nstep, e11; xx = x.copy()
                for _ in range(50):
                    mid = 0.5*(lo + hi)
                    s2 = least_squares(resid, xx, args=(mid,), xtol=1e-14, ftol=1e-14, gtol=1e-14)
                    _, sg, _, st = homog_state(Fof(mid, s2.x), p, alive, nonlinear)
                    if np.any(alive & (st >= sc[BSH])): hi = mid
                    else: lo = mid; xx = s2.x
                _, sg, sgl, st = homog_state(Fof(lo, xx), p, alive, nonlinear)
                sq = Q @ sg @ Q.T
                out['first'] = dict(eps=lo, sig=sq[0, 0], sig_lpmc=(Q @ sgl @ Q.T)[0, 0],
                                    shell=int(BSH[np.argmax(np.where(alive, st/sc[BSH], -1))]),
                                    nfam=int(np.sum(st/sc[BSH] >= (st/sc[BSH]).max() - 1e-6)))
            # break the family with the largest overshoot (and its ties)
            ratio = np.where(over, strain/sc[BSH], 0)
            brk = ratio >= ratio.max() - 1e-9
            alive = alive & ~brk
            out['events'].append(dict(eps=e11, shells=BSH[brk].tolist(), vecs=BV[brk].tolist(),
                                      sig_before=s[0, 0]))
            if not alive.any():
                break
        out['eps'].append(e11); out['sig'].append(s[0, 0]); out['sig_lpmc'].append((Q @ sigl @ Q.T)[0, 0])
        if not progressive and over.any():
            break
        if not alive.any():
            break
    return out


# ---------------------------------------------------------------------------------------- plane cutting energy
def plane_energy(m, p, sc, a_si=A_FE):
    """rigid normal separation of two half-crystals across plane with normal m (crystal frame).
    Bond-cutting energy per unit area = sum of the energy drops when bonds break (pair + multibody), linear
    kinematics.  Returns dict(Gamma (energy/area, model units), Gamma_pair, counts per shell per a^2)."""
    m = unit(m)
    # periodic slab representation: crossing bonds per unit area for bond vector b: rho*|b.m| (rho = 2/a^3)
    a = p['a']; rho = 2/a**3
    b = BV*a; L0 = np.linalg.norm(b, axis=1); cos = (b @ m)/L0
    half = cos > 1e-12                       # count each crossing bond once (direction pointing to +m side)
    dens = rho*np.abs(b @ m)                 # bonds per unit area of type b
    # rigid opening delta: dL_b = delta*cos_b (b with cos>0); breaks at delta_b = sc L0 / cos
    # a particle just below the plane owns all crossing bonds with cos>0 that start from it... we use a
    # per-unit-area event simulation with particle-level D: each particle on the lower side at depth z owns bonds
    # with b.m > z (crossing).  Build the layered structure explicitly.
    # layers: depth of particle below plane t in (0, max b.m); bonds of type b from particle at depth t cross iff t < b.m
    # Sample particles: positions of BCC sites projected on m, within one period of the plane stacking.
    pts = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)], float)
    pts = np.vstack([pts, pts + 0.5])*a
    h = pts @ m
    hs = np.unique(np.round(h, 9))
    dsp = np.min(np.diff(hs))                # interplanar spacing
    nlayer_pa = rho*dsp                      # particles per unit area per layer
    # plane placed midway between layer 0 (h=0) and layer 1 (h=dsp); lower particles at depth t = dsp/2 + k dsp
    Kn = p['Kn'][BSH]; T = p['T']
    owners = []                              # (weight per area, list of bond ids crossing)
    k = 0
    while True:
        t = dsp/2 + k*dsp
        cross = np.where(half & (b @ m > t))[0]
        if len(cross) == 0: break
        owners.append((nlayer_pa, cross, +1)); k += 1
    # upper side particles own the reversed bonds; by symmetry the same multiset -> double the multibody part
    # bond density check: sum over owners of nlayer_pa*count == sum dens over half
    tot = sum(w*len(c) for w, c, _ in owners)
    assert abs(tot - dens[half].sum()) < 1e-6, (tot, dens[half].sum())
    delta_b = np.where(half, sc[BSH]*L0/np.where(half, cos, 1), np.inf)
    events = np.unique(delta_b[half])
    Gp = 0.0; Gm = 0.0
    for e in events:
        # energy just before breaking at delta=e of bonds with delta_b == e
        brk = half & np.isclose(delta_b, e)
        alive_b = half & (delta_b >= e - 1e-15)
        # pair: per bond energy Kn dL^2 (both ends), density dens
        dL = e*cos
        Gp += np.sum(dens[brk]*Kn[brk]*dL[brk]**2)
        # multibody: each owner particle (both sides) 1/2 T D_s^2 ; drop = before - after
        for w, cross, _ in owners:
            for s in (0, 1):
                ids = cross[BSH[cross] == s]
                Db = np.sum(dL[ids][alive_b[ids]]); Da = np.sum(dL[ids][alive_b[ids] & ~brk[ids]])
                Gm += 2*w*0.5*T*(Db**2 - Da**2)
    return dict(Gamma=Gp + Gm, Gamma_pair=Gp, Gamma_mb=Gm, dsp=dsp,
                n1=dens[half & (BSH == 0)].sum()*a**2, n2=dens[half & (BSH == 1)].sum()*a**2)


# --------------------------------------------------------------------------------------------- cracked specimen
def miller_frame(plane, front):
    """specimen frame: y = crack-plane normal, z = crack front, x = y cross z (propagation)."""
    ey = unit(plane); ez = unit(front); assert abs(ey @ ez) < 1e-12
    ex = np.cross(ey, ez)
    return np.vstack([ex, ey, ez])


def lattice_period(v):
    """shortest BCC lattice vector parallel to integer direction v (units of a)."""
    v = np.asarray(v, int)
    from math import gcd
    g = gcd(gcd(abs(v[0]), abs(v[1])), abs(v[2])); v = v//g
    if np.all(v % 2 == 1):       # all odd -> half vector is a BCC lattice vector
        return np.linalg.norm(v)/2
    return np.linalg.norm(v)


class CrackRun:
    """single-edge-cracked panel, periodic along the crack front (z), clamped grips (top/bottom rows), mode I by
    opposite y displacement of the grips.  Event-driven brittle breaking with shell-dependent critical stretch."""
    def __init__(self, plane, front, p, W=40.0, H=40.0, nper=None, a0frac=0.35, grip=1.2, sc=(1.0, 1.0),
                 noise=0.0, seed=0, ycut=None, periodic=True):
        R = miller_frame(plane, front)
        per = lattice_period(front)
        nper = nper or int(np.ceil(2.06/per))
        Lz = per*nper
        X = bcc_sites(R, (0, 0, 0), (W, H, Lz))
        self.md = md = BCCModel(X, R, p, Lz=Lz if periodic else None)
        self.R = R; self.plane = plane; self.front = front; self.W = W; self.H = H; self.Lz = Lz
        N = md.N
        # crack plane: midway between the two atomic layers closest to H/2
        ys = np.unique(np.round(X[:, 1], 6))
        k = np.searchsorted(ys, H/2)
        self.y0 = y0 = 0.5*(ys[k - 1] + ys[k]) if ycut is None else ycut
        self.dsp = ys[k] - ys[k - 1]
        P = md.npair
        Xi = X[md.I[:P]]; Xj = X[md.J[:P]]
        cross = (Xi[:, 1] - y0)*(Xj[:, 1] - y0) < 0
        xm = 0.5*(Xi[:, 0] + Xj[:, 0])
        self.a0 = a0frac*W
        cut = cross & (xm < self.a0)
        md.alive[cut] = False
        self.precut = cut.copy()
        # grips
        top = X[:, 1] > H - grip - 1e-9; bot = X[:, 1] < grip - 1e-9
        fixed = np.concatenate([3*np.where(top | bot)[0] + c for c in range(3)])
        uf = np.zeros(len(fixed))
        uf[np.isin(fixed, 3*np.where(top)[0] + 1)] = 0.5
        uf[np.isin(fixed, 3*np.where(bot)[0] + 1)] = -0.5
        o = np.argsort(fixed); self.fixed = fixed[o]; self.uf = uf[o]
        self.free = np.ones(3*N, bool); self.free[self.fixed] = False
        self.topdof = 3*np.where(top)[0] + 1
        rng = np.random.default_rng(seed)
        scb = np.asarray(sc, float)[md.sh[:P]]
        self.scb = scb*(1 + noise*rng.uniform(-1, 1, P))
        # protect the grip regions (LPM-C users do the same, e.g. sigmay = 1e6 near the CT wedge)
        prot = (np.minimum(Xi[:, 1], Xj[:, 1]) < grip + 4.0) | (np.maximum(Xi[:, 1], Xj[:, 1]) > H - grip - 4.0)
        self.scb[prot] = np.inf
        self.xm = xm; self.ym = 0.5*(Xi[:, 1] + Xj[:, 1]); self.cross0 = cross
        self.bvec_cr = (md.d[:P] @ R)              # bond vectors in crystal frame (for classification)

    def solve_unit(self):
        md = self.md
        K = md.K()
        f = self.free
        u = np.zeros(3*md.N); u[self.fixed] = self.uf
        Kff = K[f][:, f].tocsc(); Kfc = K[f][:, ~f]
        lu = spla.splu(Kff, permc_spec='COLAMD')
        u[f] = lu.solve(-(Kfc @ self.uf))
        Fr = (K @ u)[self.topdof].sum()        # reaction on top grip per unit grip opening
        E = 0.5*u @ (K @ u)
        return u, Fr, E

    def run(self, max_events=4000, stop_x=None, stop_drop=0.05, verbose=False, max_break_frac=None):
        md = self.md; P = md.npair
        stop_x = stop_x if stop_x is not None else self.W - 4.0
        hist = []; broken_order = []
        Fpk = 0
        for ev in range(max_events):
            u, Fr, E = self.solve_unit()
            dL = (md.B @ u)[:P]
            strain = dL/md.L0[:P]
            ratio = np.where(md.alive, strain/self.scb, -np.inf)
            rmax = ratio.max()
            lam = 1.0/rmax
            brk = np.where(ratio >= rmax*(1 - 1e-9))[0]
            md.alive[brk] = False
            F = lam*Fr; Fpk = max(Fpk, F)
            hist.append(dict(ev=ev, lam=lam, F=F, E1=E, nbrk=len(brk)))
            for b in brk: broken_order.append((ev, b))
            xmax = self.xm[brk].max()
            if verbose and ev % 25 == 0:
                print(ev, round(lam, 5), round(F, 4), len(brk), np.round(self.xm[brk][:3], 2), np.round(self.ym[brk][:3], 2), flush=True)
            if xmax > stop_x or (ev > 10 and F < stop_drop*Fpk):
                break
            if np.any(self.xm[brk] < 1.0) and ev > 5:
                pass
        self.hist = hist; self.broken = np.array(broken_order)
        return hist


class FastCrack(CrackRun):
    """same model as CrackRun.run, but each broken bond is a rank-2 update of the stiffness handled with the
    Woodbury identity (exact; the factorisation is refreshed every `refac` broken bonds).
    Breaking bond b (row g, shell s, ends i,j): Delta K = -2Kn g g^T + T(2 g g^T - g h^T - h g^T), h = h_is + h_js
    (h_is = sum of intact bond rows of particle i in shell s, before the break)."""
    def _factor(self):
        md = self.md; f = self.free
        K = md.K()
        self.Kfull = K
        self.lu = spla.splu(K[f][:, f].tocsc(), permc_spec='COLAMD')
        self.b0 = -(K[f][:, ~f] @ self.uf)
        self.u0 = self.lu.solve(self.b0)
        self.Zs = []; self.Vs = []; self.Minv = []
        self.nupd = 0; self.ncol = 0
        Bm = sp.diags(md.alive[md.pair].astype(float)) @ md.B
        self.H = (md.S @ Bm).tocsr()[:, f]       # rows: particle-shell sums of intact bond rows (free dofs)
        self.Bf = md.B[:, f].tocsr()

    def _break(self, b):
        md = self.md; P = md.npair
        g = self.Bf[b]                          # directed copy b (i->j); copy b+P has the same row
        i, j, s = md.I[b], md.J[b], md.sh[b]
        h = self.H[2*i + s] + self.H[2*j + s]
        V = sp.vstack([g, h]).T.tocsc()         # nfree x 2
        Kn = md.Kn[b]; T = md.p['T']
        M = np.array([[-2*Kn + 2*T, -T], [-T, 0.0]])
        if abs(T) < 1e-14:
            V = g.T.tocsc(); M = np.array([[-2*Kn]])
        Vd = V.toarray()
        Z = self.lu.solve(Vd) if Vd.shape[1] > 0 else Vd
        # correct Z for previous updates: Z_cur = K_cur^{-1} V  (needed for the stacked Woodbury form we keep
        # the plain K0^{-1} V and solve the full capacitance system)
        Mi = np.linalg.inv(M)
        if self.Zs:
            k = self.ncol
            Vo = self.Vbuf[:, :k]; Zo = self.Zbuf[:, :k]
            top = Vo.T @ Z; bot = Vd.T @ Zo
            self.C = np.block([[self.C, top], [bot, Mi + Vd.T @ Z]])
            self.Vu0 = np.concatenate([self.Vu0, Vd.T @ self.u0])
        else:
            self.C = Mi + Vd.T @ Z; self.Vu0 = Vd.T @ self.u0
        self.Vs.append(Vd); self.Zs.append(Z); self.Minv.append(Mi)
        if not hasattr(self, 'Vbuf') or self.Vbuf.shape[0] != Vd.shape[0] or self.ncol + Vd.shape[1] > self.Vbuf.shape[1]:
            k = self.ncol if self.Zs[:-1] else 0
            nV = np.zeros((Vd.shape[0], max(64, 2*(k + Vd.shape[1])))); nZ = np.zeros_like(nV)
            if k: nV[:, :k] = self.Vbuf[:, :k]; nZ[:, :k] = self.Zbuf[:, :k]
            self.Vbuf, self.Zbuf = nV, nZ
        k = self.ncol if len(self.Zs) > 1 else 0
        self.Vbuf[:, k:k + Vd.shape[1]] = Vd; self.Zbuf[:, k:k + Vd.shape[1]] = Z
        self.ncol = k + Vd.shape[1]
        # update H (bond removed from both particle-shell sums)
        self.H = self.H.tolil() if False else self.H
        md.alive[b] = False
        rows = sp.csr_matrix((np.array([1.0, 1.0]), ([2*i + s, 2*j + s], [0, 0])), shape=(self.H.shape[0], 1))
        self.H = (self.H - rows @ g).tocsr()
        self.nupd += 1

    def _solve(self):
        if not self.Zs:
            return self.u0
        y = np.linalg.solve(self.C, self.Vu0)
        return self.u0 - self.Zbuf[:, :self.ncol] @ y

    def run(self, max_events=6000, stop_x=None, stop_drop=0.03, verbose=False, refac=250):
        md = self.md; P = md.npair; f = self.free
        stop_x = stop_x if stop_x is not None else self.W - 4.0
        fixed_nodes = np.zeros(md.N, bool); fixed_nodes[self.fixed//3] = True
        self._factor()
        hist = []; broken = []; Fpk = 0
        u = np.zeros(3*md.N); u[self.fixed] = self.uf
        for ev in range(max_events):
            u[f] = self._solve()
            dL = (md.B @ u)[:P]
            strain = dL/md.L0[:P]
            ratio = np.where(md.alive, strain/self.scb, -np.inf)
            rmax = ratio.max()
            if rmax <= 0: break
            lam = 1.0/rmax
            E = md.energy(md.B @ u)
            F = 2*E*lam                         # reaction per grip opening x opening (unit opening -> 2E)
            brk = np.where(ratio >= rmax*(1 - 1e-9))[0]
            Fpk = max(Fpk, F)
            hist.append(dict(ev=ev, lam=float(lam), F=float(F), E1=float(E), nbrk=int(len(brk))))
            if verbose and ev % 50 == 0:
                print(ev, round(lam, 5), round(F, 3), len(brk), np.round(self.xm[brk][:2], 2), np.round(self.ym[brk][:2], 2), flush=True)
            touches_fixed = fixed_nodes[md.I[brk]].any() or fixed_nodes[md.J[brk]].any()
            for b in brk:
                broken.append((ev, b))
            if touches_fixed or self.nupd + len(brk) > refac:
                md.alive[brk] = False
                self._factor()
            else:
                for b in brk:
                    self._break(b)
            # stop when a FIRST-shell bond (needed for separation in every plane) breaks near the far edge
            sep = brk[md.sh[brk] == 0]
            if (len(sep) and self.xm[sep].max() > stop_x) or (ev > 10 and F < stop_drop*Fpk):
                break
        self.hist = hist; self.broken = np.array(broken)
        return hist

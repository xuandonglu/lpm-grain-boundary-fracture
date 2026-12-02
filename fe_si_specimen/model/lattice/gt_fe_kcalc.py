"""gt_fe_kcalc.py -- analytical anisotropic Griffith K_IG and Rice (1992) K_Ie for alpha-Fe crack systems,
for the ground-truth dataset (GT_FE_DATASET.md, section d).  Self-contained (does not import other project files).

Formulas (straight front, plane-strain generalised, 0 K-type energetics, no T-stress):
  Stroh:  N [a;b] = p [a;b],  N = [[-T^-1 R^T, T^-1], [R T^-1 R^T - Q, -R T^-1]],  Q_ik = C_i1k1, R_ik = C_i1k2, T_ik = C_i2k2
          Lambda = 1/2 Re(i A B^-1)   (G = k.Lambda.k, k = (K_II, K_I, K_III); isotropic: Lambda_22 = (1-nu)/(2 mu))
  Griffith:  K_IG = sqrt(2 gamma_s / Lambda_22)
             cross-check (orthotropic crack frames only): Sih-Paris-Irwin B = sqrt(b11 b22/2 * ((2 b12 + b66)/(2 b11) + sqrt(b22/b11)))
             with plane-strain reduced compliances b_ij = s_ij - s_i3 s_j3 / s_33 (x = propagation, y = normal) -> K_IG = sqrt(2 gs/B)
  Rice (anisotropic form of Zhang et al. 2023 Suppl. S2.3 / Sun & Beltz 1994):
             K_Ie = sqrt(gamma_us * o(theta,phi)) / F(theta,phi),   o = s . Lambda'(theta)^-1 . s,   s = (cos phi, 0, sin phi)
             F = s . t(theta)   with t = traction on the slip plane per unit K_I (sqrt(2 pi r) sigma . n'), expressed in slip-plane frame;
             isotropic limit: K_Ie = sqrt(2 mu gamma_us [1 + (1-nu) tan^2 phi] / (1-nu)) / F12(theta),  F12 = cos^2(theta/2) sin(theta/2)
             (= Rice 1992 eq. 51:  G_e = 8[1+(1-nu)tan^2 phi] gamma_us / [(1+cos theta) sin^2 theta])
Units: C in GPa, gamma in J/m^2 -> K in MPa sqrt(m).
Output: outputs/gt_fe_kcalc.json
"""
import json, itertools, os
import numpy as np

VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
CASES = {'(100)[010]': ((1, 0, 0), (0, 1, 0)), '(100)[011]': ((1, 0, 0), (0, 1, 1)),
         '(110)[001]': ((1, 1, 0), (0, 0, 1)), '(110)[1-10]': ((1, 1, 0), (1, -1, 0)),
         '(110)[1-11]': ((1, 1, 0), (1, -1, 1))}


def unit(v):
    v = np.asarray(v, float); return v/np.linalg.norm(v)


def C66(C11, C12, C44):
    C = np.zeros((6, 6)); C[:3, :3] = C12; np.fill_diagonal(C[:3, :3], C11); C[3, 3] = C[4, 4] = C[5, 5] = C44
    return C


def C4(C11, C12, C44, R=np.eye(3)):
    C = C66(C11, C12, C44); T = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            for ii, jj in {(i, j), (j, i)}:
                for kk, ll in {(k, l), (l, k)}:
                    T[ii, jj, kk, ll] = C[a, b]
    return np.einsum('ai,bj,ck,dl,ijkl->abcd', R, R, R, R, T)


def to_voigt(T4):
    C = np.zeros((6, 6))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            C[a, b] = T4[i, j, k, l]
    return C


def stroh(Ct):
    Q = Ct[:, 0, :, 0]; Rm = Ct[:, 0, :, 1]; T = Ct[:, 1, :, 1]; Ti = np.linalg.inv(T)
    N = np.block([[-Ti @ Rm.T, Ti], [Rm @ Ti @ Rm.T - Q, -Rm @ Ti]])
    w, v = np.linalg.eig(N); sel = np.argsort(-w.imag)[:3]
    return w[sel], v[:3, sel], v[3:, sel]


def Lam(Ct):
    p, A, B = stroh(Ct)
    return 0.5*np.real(1j*A @ np.linalg.inv(B)), p, A, B


def stress(p, B, th, k):
    z = np.cos(th) + p*np.sin(th); Bi = np.linalg.inv(B)
    s2 = np.real(B @ np.diag(1/np.sqrt(z)) @ Bi @ k); s1 = -np.real(B @ np.diag(p/np.sqrt(z)) @ Bi @ k)
    S = np.zeros((3, 3)); S[:, 0] = s1; S[:, 1] = s2; S[0, :] = s1; S[1, :] = s2
    return S


def frame(plane, front):
    ey = unit(plane); ez = unit(front); assert abs(ey @ ez) < 1e-12
    return np.vstack([np.cross(ey, ez), ey, ez])


def slip_systems():
    """{110}<111> and {112}<111>, both senses (twinning/antitwinning asymmetry of {112} ignored)."""
    out = []
    dirs = [np.array(d) for d in itertools.product([1, -1], repeat=3) if d[0] == 1]
    for fam, base in (('110', (1, 1, 0)), ('112', (1, 1, 2))):
        planes = set()
        for perm in set(itertools.permutations(base)):
            for sg in itertools.product([1, -1], repeat=3):
                n = tuple(np.array(perm)*np.array(sg))
                if tuple(-np.array(n)) not in planes: planes.add(n)
        for n in planes:
            for d in dirs:
                if np.dot(n, d) == 0:
                    for sgn in (1, -1): out.append((fam, np.array(n, float), sgn*d.astype(float)))
    return out


SLIP = slip_systems()


def spi_B(Ct):
    S = np.linalg.inv(to_voigt(Ct))            # engineering compliance, crack frame
    i3 = 2
    b = lambda i, j: S[i, j] - S[i, i3]*S[j, i3]/S[i3, i3]
    b11, b22, b12, b66 = b(0, 0), b(1, 1), b(0, 1), b(5, 5)
    return np.sqrt(b11*b22/2*((2*b12 + b66)/(2*b11) + np.sqrt(b22/b11)))


def analyze(case, C, gs, gus, families=('110', '112')):
    plane, front = CASES[case]
    R = frame(plane, front); Ct = C4(*C, R)
    L, p, A, B = Lam(Ct)
    fam_s = '100' if case.startswith('(100)') else '110'
    KIG = np.sqrt(2*gs[fam_s]*1e-9/L[1, 1])*1e3
    KIG_spi = np.sqrt(2*gs[fam_s]*1e-9/spi_B(Ct))*1e3
    rows = []
    for fam, n, s in SLIP:
        if fam not in families or abs(n @ unit(front)) > 1e-9: continue
        ns = R @ unit(n); sv = R @ unit(s)
        for sg in (1, -1):
            t = sg*np.cross([0, 0, 1.0], ns); t = t/np.linalg.norm(t)
            th = np.arctan2(t[1], t[0])
            if np.sin(th) < 1e-6: continue                # use upper slip planes (lower ones are mirror images)
            nrm = np.cross([0, 0, 1.0], t); Rp = np.vstack([t, nrm, [0, 0, 1.0]])
            S = stress(p, B, th, np.array([0, 1.0, 0])); S[2, 2] = 0.0
            sp = Rp @ sv
            if abs(sp[1]) > 1e-9: continue
            F = float(sp @ (Rp @ (S @ nrm)))
            if F <= 1e-9: continue
            Lp, _, _, _ = Lam(C4(*C, Rp @ R))          # Lambda in the slip-plane frame (same line direction)
            o = float(sp @ np.linalg.inv(Lp) @ sp)
            KIe = np.sqrt(gus[fam]*1e-9*o)/F*1e3
            phi = np.degrees(np.arctan2(abs(sp[2]), abs(sp[0])))
            rows.append(dict(fam=fam, n=n.astype(int).tolist(), s=s.astype(int).tolist(), theta=round(float(np.degrees(th)), 2),
                             phi=round(float(phi), 2), F=F, o=o, K_Ie=float(KIe)))
    rows.sort(key=lambda r: r['K_Ie'])
    best = {}
    for r in rows:
        best.setdefault(r['fam'], r)
    b = rows[0] if rows else None
    return dict(case=case, Lambda22=float(L[1, 1]), B_SPI=float(spi_B(Ct)), gs=gs[fam_s], K_IG=float(KIG), K_IG_SPI=float(KIG_spi),
                best_overall=b, best_by_family=best,
                D=(float(b['K_Ie']/KIG) if b else None),
                D_by_family={f: float(r['K_Ie']/KIG) for f, r in best.items()})


def iso_check():
    mu, nu = 78.0, 0.27; lam = 2*mu*nu/(1 - 2*nu)
    Ct = C4(lam + 2*mu, lam, mu)
    L, p, A, B = Lam(Ct)
    out = dict(Lambda22=float(L[1, 1]), Lambda22_iso=(1 - nu)/(2*mu))
    # Suzudo 2022 Table 1 isotropic K_R (E 204, nu 0.27, mu 78, gus 0.982) for (theta, phi)
    suz = [(45, 35.3, 1.639), (90, 54.7, 2.031), (90, 35.3, 1.514), (60, 19.5, 1.276), (35.3, 54.7, 1.477), (90, 0.0, 1.296)]
    res = []
    for th, ph, ref in suz:
        t = np.radians(th); f = np.radians(ph)
        S = stress(p, B, t, np.array([0, 1.0, 0])); S[2, 2] = 0
        tv = np.array([np.cos(t), np.sin(t), 0]); nv = np.array([-np.sin(t), np.cos(t), 0])
        F12 = tv @ S @ nv
        K = np.sqrt(2*mu*0.982e-9*(1 + (1 - nu)*np.tan(f)**2)/(1 - nu))/F12*1e3
        # anisotropic code path in the isotropic limit
        Rp = np.vstack([tv, nv, [0, 0, 1.0]]); Lp, _, _, _ = Lam(C4(lam + 2*mu, lam, mu, Rp))
        sp = np.array([np.cos(f), 0, np.sin(f)]); o = sp @ np.linalg.inv(Lp) @ sp
        Ka = np.sqrt(0.982e-9*o)/(F12*np.cos(f))*1e3
        res.append(dict(theta=th, phi=ph, F12=float(F12), F12_closed=float(np.cos(t/2)**2*np.sin(t/2)), K_R_closed=float(K),
                        K_R_aniso_path=float(Ka), Suzudo_TableI=ref))
    E = 204.0; KG = np.sqrt(2*E*1e9*2.542/(1 - nu**2))/1e6
    out['Suzudo_KR'] = res; out['Suzudo_KG100_check'] = dict(calc=float(KG), table=1.058)
    return out


SETS = {
    # Xu et al. 2026 (arXiv:2605.24880) NEP: Table 1 (0 K) elastic constants; Table 2 300 K surface free energies & gus used in their K's
    'NEP_Xu2026_300K_Table2': dict(C=(250.7, 123.8, 98.7), gs={'100': 2.39, '110': 2.26}, gus={'110': 0.99, '112': 1.12}),
    'NEP_Xu2026_0K_Table1':   dict(C=(250.7, 123.8, 98.7), gs={'100': 2.502, '110': 2.356}, gus={'110': 0.99, '112': 1.11}),
    # DFT column of Xu Table 1 (C, gs); gus: DFT PAW {110} 0.98 (Mori 2009 via Wang 2015 Table 1) and {112}: Moller&Bitzek/Ventelon 1.116 (secondary)
    'DFT_mixed':              dict(C=(297.0, 151.0, 105.0), gs={'100': 2.488, '110': 2.449}, gus={'110': 0.98, '112': 1.116}),
    # current LPM elastic constants with the DFT-type gammas used in CP report (for continuity only)
    'LPM_C_236_140_116_DFTgamma': dict(C=(236.0, 140.0, 116.0), gs={'100': 2.47, '110': 2.37}, gus={'110': 0.966, '112': 1.116}),
    # Zhang et al. 2023 Suppl. Table S2 classical potentials (check against their Fig. 1, figure-read)
    'EAM_Zhou_ZhangTS2':      dict(C=(230.0, 136.0, 117.0), gs={'100': 1.689, '110': 1.429}, gus={'110': 0.7161, '112': 0.8315}),
    'EAM_Olsson_ZhangTS2':    dict(C=(239.55, 135.75, 120.75), gs={'100': 1.621, '110': 1.482}, gus={'110': 0.8115, '112': 0.9457}),
}

if __name__ == '__main__':
    res = dict(iso_check=iso_check(), sets={})
    print('iso:', json.dumps(res['iso_check'], indent=0)[:1500])
    for name, P in SETS.items():
        res['sets'][name] = dict(params=P, cases={})
        print('==', name)
        for c in CASES:
            r = analyze(c, P['C'], P['gs'], P['gus']); res['sets'][name]['cases'][c] = r
            bf = r['best_by_family']
            s = '  '.join(f"{f}: th={v['theta']:.1f} phi={v['phi']:.1f} KIe={v['K_Ie']:.3f}" for f, v in sorted(bf.items()))
            print(f"{c:12s} KIG={r['K_IG']:.3f} (SPI {r['K_IG_SPI']:.3f})  {s}  D={r['D']:.2f}")
    os.makedirs('outputs', exist_ok=True)
    json.dump(res, open('outputs/gt_fe_kcalc.json', 'w'), indent=1)

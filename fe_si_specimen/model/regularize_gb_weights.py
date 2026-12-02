"""Production grain-boundary weight fit, independent of fracture observations.

Same moment-nullspace/Tikhonov objective as ghost_energy_opt.py, mu=1e-3.
Six exact planar anisotropic bicrystal fields are constructed in full 3D.
The steel-carrier mesh ties are held fixed; only A|B ghost weights are fitted.
No experimental force, crack length, failure threshold or fracture history is read.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys,time
assert sys.flags.isolated
import numpy as np
from scipy.sparse.linalg import LinearOperator,lsqr
import os
P=Path(os.environ.get('FESI_WORK','.')).resolve()
O=Path(os.environ.get('FESI_RECORDS',str(P/'records'))).resolve()
ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--mu',type=float,default=1e-3);ap.add_argument('--label',default='reg1e3');a=ap.parse_args()
assert a.mu>0
base=P/'inputs'/a.input;dest=P/'inputs'/(a.input+'_'+a.label)
assert not dest.with_suffix('.bin').exists()
meta=json.loads(base.with_suffix('.json').read_text());clock=time.monotonic()
with base.with_suffix('.bin').open('rb')as f:
    hd=np.fromfile(f,'<i8',8);cfg=np.fromfile(f,'<f8',16);N,nb,ns=map(int,hd[:3])
    X=np.fromfile(f,'<f8',3*N).reshape(N,3);f.seek(int(3*N+24*N),1)
    own=np.fromfile(f,'<i4',nb);shell=np.fromfile(f,'<i4',nb);f.seek(4*nb,1)
    flag=np.fromfile(f,'u1',nb);n=np.fromfile(f,'<f8',3*nb).reshape(nb,3)
    length=np.fromfile(f,'<f8',nb);kn=np.fromfile(f,'<f8',nb);f.seek(8*nb,1)
    sptr=np.fromfile(f,'<i8',nb+1);sid=np.fromfile(f,'<i4',ns);weight_offset=f.tell();sw=np.fromfile(f,'<f8',ns)
with Path(str(base)+'_frames.txt').open()as f:
    ng=int(f.readline().split()[0]);frames=np.asarray([[float(x)for x in f.readline().split()]for _ in range(ng)]).reshape(ng,3,3)
    gid=np.asarray([int(line.split()[0])for line in f])
T=np.fromfile(str(base)+'.nodeT','<f8')
ghost=np.flatnonzero(flag&1);assert np.all(np.diff(sptr)[ghost]==16)
c_all=sid[sptr[ghost,None]+np.arange(16)];w_all=sw[sptr[ghost,None]+np.arange(16)]
target=gid[c_all[:,0]]
choose=((gid[own[ghost]]==1)&(target==2))|((gid[own[ghost]]==2)&(target==1))
gb=ghost[choose];cand=c_all[choose];w0=w_all[choose];G=len(gb)
assert G>0
h=meta['h_m'];beta=np.radians(meta['boundary_trace_deg']);normal=np.array([np.cos(beta),0,np.sin(beta)])
centre=np.array([meta['grain_boundary_x_m']/h,cfg[7],.004/h/2])
site=X[own[gb]]-length[gb,None]*n[gb]
Y=X[cand]-site[:,None,:]
A=np.concatenate([np.ones((G,1,16)),Y.transpose(0,2,1)],axis=1)
_,sv,vt=np.linalg.svd(A,full_matrices=True);assert np.min(sv[:,-1]/sv[:,0])>1e-10
Nb=np.ascontiguousarray(vt[:,4:,:].transpose(0,2,1));assert np.max(abs(A@Nb))<1e-10
real=np.flatnonzero(~(flag&1).astype(bool));jreal=sid[sptr[real]]
counts=np.bincount(own,minlength=N)
touch=np.zeros(N,bool);touch[own[gb]]=True;touch[cand]=True
left,right=np.asarray(meta['insert_x_m'])/h;y0=cfg[7];yh=meta['insert_y_halfheight_m']/h;thick=.004/h
weld_distance=np.minimum.reduce([X[:,0]-left,right-X[:,0],X[:,1]-(y0-yh),(y0+yh)-X[:,1]])
eq=touch&(gid>0)&(counts==14)&(weld_distance>3)&(X[:,2]>1.5)&(X[:,2]<thick-1.5)
eq[jreal[counts[own[real]]<14]]=False
eq[c_all[counts[own[ghost]]<14]]=False
eqp=np.flatnonzero(eq);assert len(eqp)>0
eqid=np.full(N,-1,int);eqid[eqp]=np.arange(len(eqp));ce=eqid[cand];valid=ce>=0
print(f'GB weight fit: {G} ghost bonds, {G*12} nullspace variables, {len(eqp)} interior particles',flush=True)

def stress(g,E):
    F=frames[g];ec=F.T@E@F;sc=2*123.*ec
    np.fill_diagonal(sc,135.5*np.trace(ec)+(222.3-135.5)*np.diag(ec))
    return F@sc@F.T

def fields(E):
    def sym(a):return .5*(np.outer(a,normal)+np.outer(normal,a))
    rhs=(stress(1,E)-stress(2,E))@normal
    M=np.column_stack([.5*(stress(1,sym(v))+stress(2,sym(v)))@normal for v in np.eye(3)])
    jump=np.linalg.solve(M,rhs);HA=E-.5*np.outer(jump,normal);HB=E+.5*np.outer(jump,normal)
    err=np.linalg.norm((stress(1,.5*(HA+HA.T))-stress(2,.5*(HB+HB.T)))@normal)
    assert err<1e-9
    return HA,HB,float(err)

modes=[np.diag(v)for v in np.eye(3)]
for i,j in [(0,1),(0,2),(1,2)]:
    E=np.zeros((3,3));E[i,j]=E[j,i]=.5;modes.append(E)
F0=np.zeros((N,18));coef=np.zeros((G,18));traction_errors=[]
sx=((X-centre)@normal>=0)
for mi,E in enumerate(modes):
    HA,HB,err=fields(E);traction_errors.append(err)
    U=np.empty((N,3));U[~sx]=(X[~sx]-centre)@HA.T;U[sx]=(X[sx]-centre)@HB.T
    xb=np.empty(nb)
    for start in range(0,nb,200000):
        sl=slice(start,min(start+200000,nb));S=X[own[sl]]-length[sl,None]*n[sl]
        sb=(S-centre)@normal>=0;V=np.empty_like(S)
        V[~sb]=(S[~sb]-centre)@HA.T;V[sb]=(S[sb]-centre)@HB.T
        xb[sl]=np.einsum('bi,bi->b',n[sl],U[own[sl]]-V)
    D=np.bincount(2*own+shell,weights=xb,minlength=2*N)
    q=kn*xb+T[own]*D[2*own+shell]
    fg=n[ghost]*q[ghost,None]
    for k in range(3):
        v=np.bincount(own,weights=n[:,k]*q,minlength=N)-np.bincount(jreal,weights=n[real,k]*q[real],minlength=N)
        np.add.at(v,c_all.ravel(),(-w_all*fg[:,k,None]).ravel())
        F0[:,mi*3+k]=v
    coef[:,mi*3:mi*3+3]=-n[gb]*q[gb,None]
    print(f'  reference field {mi+1}/6 assembled',flush=True)

r0=F0[eqp].ravel();nr=len(r0);nv=G*12
diag=(coef*coef).sum(axis=1)[:,None]*np.einsum('gkj,gk->gj',Nb*Nb,valid)
mu=a.mu;lam=mu*float(diag.mean());assert lam>0
dc=np.sqrt(diag.ravel()+lam);root=np.sqrt(lam)

def forward(x):
    z=x/dc;dw=np.einsum('gkj,gj->gk',Nb,z.reshape(G,12))
    f=np.zeros((len(eqp),18))
    np.add.at(f,ce[valid],(dw[:,:,None]*coef[:,None,:])[valid])
    return np.r_[f.ravel(),root*z]

def transpose(y):
    yy=y[:nr].reshape(-1,18)[np.maximum(ce,0)]
    q=np.einsum('gkc,gc->gk',yy,coef);q[~valid]=0
    return (np.einsum('gkj,gk->gj',Nb,q).ravel()+root*y[nr:])/dc

op=LinearOperator((nr+nv,nv),matvec=forward,rmatvec=transpose,dtype=float)
rng=np.random.default_rng(20261122);tx=rng.normal(size=nv);ty=rng.normal(size=nr+nv)
ad1=ty@forward(tx);ad2=tx@transpose(ty);adjerr=abs(ad1-ad2)/max(abs(ad1),abs(ad2),1)
assert adjerr<1e-10
sol=lsqr(op,np.r_[-r0,np.zeros(nv)],atol=1e-10,btol=1e-10,iter_lim=10000,show=False)
assert sol[1] in (1,2),f'Weight fit did not converge: istop={sol[1]} its={sol[2]}'
z=sol[0]/dc;dw=np.einsum('gkj,gj->gk',Nb,z.reshape(G,12));w=w0+dw
after=r0+forward(sol[0])[:nr]
mom=A@w[:,:,None];target_m=np.zeros_like(mom);target_m[:,0]=1
moment_error=float(np.max(abs(mom-target_m)));assert moment_error<1e-9
new_sw=sw.copy();new_sw[sptr[gb,None]+np.arange(16)]=w
stats={'input':a.input,'output':dest.name,'mu':mu,'relative_scale':float(diag.mean()),
       'ghost_bonds_optimized':G,'steel_weld_weights_unchanged':True,'six_full_3D_fields':True,
       'constitutive_tensors':'Same physical cubic FeSi tensor in each grain, rotated with its crystal. Traction continuity and displacement compatibility exactly enforced in each reference field.',
       'experimental_data_used':False,'failure_parameters_changed':False,
       'matrix_adjoint_relative_error':float(adjerr),'maximum_reference_traction_error':max(traction_errors),
       'lsqr_stop':int(sol[1]),'lsqr_iterations':int(sol[2]),
       'residual_before_max':float(abs(r0).max()),'residual_after_max':float(abs(after).max()),
       'residual_before_rms':float(np.sqrt(np.mean(r0*r0))),'residual_after_rms':float(np.sqrt(np.mean(after*after))),
       'maximum_weight_before':float(abs(w0).max()),'maximum_weight_after':float(abs(w).max()),
       'minimum_weight_after':float(w.min()),'maximum_moment_error':moment_error,
       'seconds':time.monotonic()-clock,'fit_scope':'A|B interface interior only. Actual free-surface and steel-weld neighbourhoods are excluded from zero-body-force patch conditions. Corresponding carrier ties retain original affine-exact interpolation.'}
assert stats['residual_after_rms']<stats['residual_before_rms']
shutil.copyfile(base.with_suffix('.bin'),dest.with_suffix('.bin'))
with dest.with_suffix('.bin').open('r+b')as f:f.seek(weight_offset);new_sw.astype('<f8').tofile(f)
for suffix in ['.nodeT','.mass','_frames.txt']:shutil.copyfile(str(base)+suffix,str(dest)+suffix)
def outside_sha(path):
    sh=hashlib.sha256()
    with path.open('rb')as f:
        remain=weight_offset
        while remain:
            b=f.read(min(remain,1024*1024));assert b;sh.update(b);remain-=len(b)
        f.seek(weight_offset+8*ns)
        while True:
            b=f.read(1024*1024)
            if not b:break
            sh.update(b)
    return sh.hexdigest()
assert outside_sha(base.with_suffix('.bin'))==outside_sha(dest.with_suffix('.bin'))
meta.update(tag=dest.name,weight_regularization=stats,affine_weight_max_error=moment_error,weight_abs_max=float(abs(new_sw).max()))
dest.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n','utf8')
(O/(dest.name+'_weight_fit.json')).write_text(json.dumps(stats,indent=2)+'\n','utf8')
print(json.dumps(stats,indent=2))

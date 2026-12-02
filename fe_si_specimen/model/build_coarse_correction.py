"""Rigid-aggregate Galerkin correction for the solver, never the physical model.

Constructs only B*P and D*P, not the full fine stiffness. The native fine force
and its convergence criterion remain authoritative. No fracture observation is
read. A complete undamaged equilibrium checkpoint provides actual initial links
and crack-aware weights.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,sys,time
assert sys.flags.isolated
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import os
P=Path(os.environ.get('FESI_WORK','.')).resolve()
O=Path(os.environ.get('FESI_RECORDS',str(P/'records'))).resolve()
ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('checkpoint');ap.add_argument('--cell',type=float,default=6.);a=ap.parse_args()
base=P/'inputs'/a.input;stem=P/'checks'/(a.input+'_coarse'+str(a.cell).replace('.','p'))
stem.parent.mkdir(exist_ok=True);assert not stem.with_suffix('.precond').exists()
start=time.monotonic()
with base.with_suffix('.bin').open('rb')as f:
    h=np.fromfile(f,'<i8',8);cfg=np.fromfile(f,'<f8',16);N,nb,ns=map(int,h[:3])
    X=np.fromfile(f,'<f8',3*N).reshape(N,3);fix=np.fromfile(f,'u1',3*N).astype(bool);f.seek(24*N,1)
    owner=np.fromfile(f,'<i4',nb);shell=np.fromfile(f,'<i4',nb);f.seek(4*nb+nb,1)
    normal=np.fromfile(f,'<f8',3*nb).reshape(nb,3);f.seek(8*nb,1)
    kn=np.fromfile(f,'<f8',nb);f.seek(8*nb,1)
    ptr=np.fromfile(f,'<i8',nb+1);sid=np.fromfile(f,'<i4',ns)
T=np.fromfile(str(base)+'.nodeT','<f8')
checkpoint=P/'runs'/a.checkpoint
with checkpoint.open('rb')as f:
    hd=np.fromfile(f,'<i8',16);sc=np.fromfile(f,'<f8',16)
    assert tuple(hd[1:4])==(N,nb,ns) and hd[4]==0 and hd[6]==0 and hd[14]==0
    f.seek(48*N,1);alive=np.fromfile(f,'u1',nb);weight=np.fromfile(f,'<f8',ns)
free=np.flatnonzero(~fix)
helper=Path(__file__).resolve().parent/'gmg_coarse_nocache.py'
spec=importlib.util.spec_from_file_location('gmg_coarse_nocache',helper);gmg=importlib.util.module_from_spec(spec);sys.modules[spec.name]=gmg;spec.loader.exec_module(gmg)
ijk=np.floor((X-np.array([0.,cfg[7],0.]))/a.cell).astype(np.int64)
_,agg=np.unique(ijk,axis=0,return_inverse=True)
Bnull=gmg._rbm(X,3)[free]
rowagg=np.repeat(agg,3)[free]
rr,cc,vv,Bc,nc,cmap=gmg._tentative(rowagg,int(agg.max()+1),np.ascontiguousarray(Bnull),6,1e-8)
prolong=sp.csr_matrix((vv,(free[rr],cc)),shape=(3*N,nc));prolong.sort_indices()
del rr,cc,vv,Bnull,Bc,cmap,rowagg
print(f'Coarse correction: N={N}, free={len(free)}, coarse={nc}, nnzP={prolong.nnz}',flush=True)
sb=np.repeat(np.arange(nb,dtype=np.int32),np.diff(ptr))
rows=np.concatenate([np.repeat(np.arange(nb,dtype=np.int32),3),np.repeat(sb,3)])
cols=np.concatenate([(3*owner[:,None]+np.arange(3,dtype=np.int32)).ravel(),(3*sid[:,None]+np.arange(3,dtype=np.int32)).ravel()])
values=np.concatenate([(normal*alive[:,None]).ravel(),(-normal[sb]*(weight*alive[sb])[:,None]).ravel()])
bond=sp.csr_matrix((values,(rows,cols)),shape=(nb,3*N));bond.eliminate_zeros()
del rows,cols,values,weight,sid,ptr
Q=(bond@prolong).tocsr();del bond,sb
S=sp.csr_matrix((np.ones(nb),(2*owner+shell,np.arange(nb,dtype=np.int32))),shape=(2*N,nb))
D=(S@Q).tocsr();del S
print(f'Compressed extensions: nnzBP={Q.nnz}, nnzDP={D.nnz}',flush=True)
Kc=(Q.T@(sp.diags(kn)@Q)+D.T@(sp.diags(np.repeat(T,2))@D)).toarray()
del Q,D,normal,owner,shell,kn,T
Kc=.5*(Kc+Kc.T)
mean=float(np.mean(np.diag(Kc)));assert mean>0 and nc<15000
# This shift belongs only to the inverse used as a preconditioner. The actual
# native energy, forces, stiffness products and residual test are untouched.
shift=1e-12*mean
L=la.cholesky(Kc+shift*np.eye(nc),lower=True,check_finite=True)
cholerr=float(np.linalg.norm(L@L.T-Kc-shift*np.eye(nc))/np.linalg.norm(Kc))
assert cholerr<1e-12
target=stem.with_suffix('.precond')
with target.open('wb')as f:
    np.asarray([0x534634434f415253,N,nb,ns,nc,prolong.nnz,len(free),0],'<i8').tofile(f)
    np.asarray([shift,a.cell]+[0.]*14,'<f8').tofile(f)
    prolong.indptr.astype('<i8').tofile(f);prolong.indices.astype('<i4').tofile(f);prolong.data.astype('<f8').tofile(f)
    np.asarray(L,order='C').astype('<f8').tofile(f)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputfiles=[base.with_suffix('.bin'),Path(str(base)+'.nodeT'),Path(str(base)+'.mass'),Path(str(base)+'_frames.txt')]
stem.with_suffix('.inputsha256').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in inputfiles),'utf8')
report={'physical_operator_changed':False,'scope':'Additive rigid-aggregate coarse correction in PCG only. Actual full-volume energy/force and convergence tests are unchanged.',
 'N':N,'bonds':nb,'coarse_unknowns':nc,'nnz_P':prolong.nnz,'cell_global_h':a.cell,'preconditioner_only_shift':shift,'Cholesky_relative_error':cholerr,
 'seconds':time.monotonic()-start,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'precond_file':str(target),'precond_sha256':sha(target),
 'source_sha256':sha(Path(__file__)),'rigid_basis_source_sha256':sha(helper),'native_Galerkin_check_required':True}
stem.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
print(json.dumps(report,indent=2),flush=True)

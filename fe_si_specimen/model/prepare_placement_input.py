"""Full 3D carrier/bicrystal model; no prescribed post-breakthrough length."""
from pathlib import Path
import hashlib, json, sys, shutil, importlib.util, types, argparse
assert sys.flags.isolated
import numpy as np
from scipy.spatial import cKDTree
import os
P=Path(os.environ.get('FESI_WORK','.')).resolve()
O=Path(os.environ.get('FESI_RECORDS',str(P/'records'))).resolve()
for p in [P/'inputs',P/'runs',O]:p.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parent/'lattice'))
from pc_core import sites
from gb_core import R_A
from bc_core import BV,BSH,params
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sites(R,lo,hi,shift=None):
    # Exact BCC enumeration in crystal-coordinate bounding slabs. The generic
    # helper builds a cube using the longest specimen dimension in every axis,
    # which is prohibitively wasteful for a long, thin macroscopic carrier.
    import itertools
    lower=np.asarray(lo,float);upper=np.asarray(hi,float)
    sh=np.zeros(3) if shift is None else np.asarray(shift,float)
    cc=np.asarray(list(itertools.product(*zip(lower,upper))))@R
    bot=np.floor(cc.min(axis=0)-sh).astype(int)-2
    top=np.ceil(cc.max(axis=0)-sh).astype(int)+2
    gy=np.arange(bot[1],top[1]+1);gz=np.arange(bot[2],top[2]+1)
    yz=np.asarray(np.meshgrid(gy,gz,indexing='ij')).reshape(2,-1).T
    chunks=[]
    for off in [0.,.5]:
        for start in range(bot[0],top[0]+1,8):
            gx=np.arange(start,min(start+8,top[0]+1))
            v=np.empty((len(gx)*len(yz),3))
            v[:,0]=np.repeat(gx,len(yz));v[:,1:]=np.tile(yz,(len(gx),1))
            v=(v+off+sh)@R.T
            use=np.all(v>=lower-1e-7,axis=1)&np.all(v<upper-1e-7,axis=1)
            if np.any(use):chunks.append(v[use])
    return np.concatenate(chunks) if chunks else np.empty((0,3))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')

def orientation(beta):
    psi,phi=.157,.367
    n0=np.array([np.sin(psi),np.sqrt(1-np.sin(psi)**2-np.sin(phi)**2),np.sin(phi)])
    na=np.array([0.,1.,0.]);v=np.cross(na,n0)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    Q=np.eye(3)+K+K@K/(1+na@n0)
    b=np.radians(beta);C=np.array([[np.cos(b),0,-np.sin(b)],[0,1,0],[np.sin(b),0,np.cos(b)]])
    return [R_A,R_A,C@Q@R_A],np.array([np.cos(b),0,np.sin(b)])

def export(h_mm=1.,single=False,chevron=False,height_mm=None,gb_mm=None,end_mm=None,left_mm=None):
    assert abs(h_mm-.5)<1e-12,'This fixed refinement design uses steel0.5mm and FeSi0.25mm.'
    tag=f"{'single'if single else's04'}_h{str(h_mm).replace('.','p')}"+('_chevron'if chevron else'')
    tag+="_fine0p25"
    if height_mm is not None:tag+='_H'+str(height_mm).replace('.','p')
    if gb_mm is not None:tag+="_gb"+str(gb_mm).replace(".","p")
    if end_mm is not None:tag+="_end"+str(end_mm).replace(".","p")
    if left_mm is not None:tag+="_left"+str(left_mm).replace(".","p")
    path=P/'inputs'/tag
    if path.with_suffix('.bin').exists():
        print('EXISTS',tag);return
    h=h_mm/1000;L=.100;H=.02217820475002681 if height_mm is None else height_mm/1000;t=.004
    a1=.0554;xg=.06473307157556313 if gb_mm is None else gb_mm/1000;left=.0504 if left_mm is None else left_mm/1000;right=left+.040 if end_mm is None else end_mm/1000
    y0=-.125;thick=t/h;W=L/h;Hd=H/h
    frames,normal=orientation(25.)
    if single:frames[2]=R_A
    centre=np.array([xg/h,y0,thick/2])
    def region(X):
        physical_y=(X[:,1]-y0)*h
        ins=(X[:,0]*h>=left)&(X[:,0]*h<right)&(abs(physical_y)<.005)
        return np.where(ins,np.where((X-centre)@normal>=0,2,1),0).astype(int)
    def inside(X):
        # Two 60-degree side grooves reduce the crack-plane net width4->3mm.
        py=abs((X[:,1]-y0)*h)
        depth=np.maximum(.0005-py*np.sqrt(3),0.)
        return ((X[:,0]>=0)&(X[:,0]<W)&(X[:,1]>=y0-Hd/2)&(X[:,1]<y0+Hd/2)
                &(abs((X[:,2]-thick/2)*h)<t/2-depth-1e-12))
    Xs=[];gs=[]
    for g,F in enumerate(frames):
        scale=1. if g==0 else .5
        Xg=scale*sites(F,tuple(np.asarray((0,y0-Hd/2,0))/scale),tuple(np.asarray((W,y0+Hd/2,thick))/scale))
        use=(region(Xg)==g)&inside(Xg)
        Xs.append(Xg[use]);gs.append(np.full(use.sum(),g))
    X=np.round(np.vstack(Xs),10);gid=np.concatenate(gs);N=len(X)
    idx={g:np.flatnonzero(gid==g)for g in range(3)}
    trees={g:cKDTree(X[k])for g,k in idx.items()}
    owners=[];shells=[];normals=[];lengths=[];far=[];ghosts=[];ends=[];targets=[]
    for g,F in enumerate(frames):
        ix=idx[g]
        for k,bv0 in enumerate(BV):
            bv=(1. if g==0 else .5)*(F@bv0);S=X[ix]+bv;dist,nn=trees[g].query(S)
            real=dist<1e-7;keep=real|inside(S)
            owners.append(ix[keep]);shells.append(np.full(keep.sum(),BSH[k]));far.append(np.where(real[keep],idx[g][nn[keep]],-1))
            normals.append(np.tile(-bv/np.linalg.norm(bv),(keep.sum(),1)));lengths.append(np.full(keep.sum(),np.linalg.norm(bv)))
            ghosts.append(~real[keep]);ends.append(S[keep]);targets.append(region(S[keep]))
    owner=np.concatenate(owners).astype(np.int32);shell=np.concatenate(shells).astype(np.int32)
    nv=np.vstack(normals);d0=np.concatenate(lengths);nbr=np.concatenate(far).astype(np.int32)
    ghost=np.concatenate(ghosts);S=np.vstack(ends);sg=np.concatenate(targets);nb=len(owner)
    pair=np.arange(nb,dtype=np.int32);real=np.flatnonzero(~ghost)
    key=np.minimum(owner[real],nbr[real]).astype(np.int64)*N+np.maximum(owner[real],nbr[real])
    _,first,inv=np.unique(key,return_index=True,return_inverse=True);pair[real]=real[first][inv]
    ns=np.where(ghost,16,1);sptr=np.r_[0,np.cumsum(ns)].astype(np.int64)
    si=np.zeros(sptr[-1],np.int32);sw=np.zeros(sptr[-1])
    si[sptr[:-1][~ghost]]=nbr[~ghost];sw[sptr[:-1][~ghost]]=1.
    moment_error=0.;weight_max=0.
    for g in range(3):
        rows=np.flatnonzero(ghost&(sg==g))
        _,cand=trees[g].query(S[rows],k=16);cand=idx[g][cand]
        Y=X[cand]-S[rows,None,:]
        A=np.concatenate([np.ones((*Y.shape[:2],1)),Y],axis=2)
        hm=.9*(1. if g==0 else .5)
        w=np.exp(-np.sum(Y*Y,axis=2)/hm**2)+1e-6
        gram=np.einsum('nki,nk,nkj->nij',A,w,A)
        rhs=np.tile([1.,0,0,0],(len(rows),1))
        coef=np.linalg.solve(gram,rhs[...,None])[...,0]
        ww=w*np.einsum('nki,ni->nk',A,coef)
        error=np.max(abs(np.einsum('nki,nk->ni',A,ww)-rhs)) if len(rows) else 0
        moment_error=max(moment_error,float(error));weight_max=max(weight_max,float(abs(ww).max(initial=0)))
        at=sptr[rows,None]+np.arange(16)
        si[at]=cand;sw[at]=ww
    assert moment_error<1e-7
    ferr=params(222.3,135.5,123.,a=1.,mapping='paper')
    E,nu=200.,.3;mu=E/(2*(1+nu));la=E*nu/((1+nu)*(1-2*nu))
    steel=params(la+2*mu,la,mu,a=1.,mapping='paper')
    kn=np.where((gid[owner]==0),steel['Kn'][shell],ferr['Kn'][shell])*np.where(gid[owner]==0,1.,.5)
    Tnode=np.where(gid==0,steel['T'],ferr['T'])*np.where(gid==0,1.,.5)
    mass=np.where(gid==0,1.,7650/7850)*.5*np.where(gid==0,1.,.5)**3
    # Mouth opening is imposed on the end sections; longitudinal/side motion is free.
    fixed=np.zeros((N,3),bool);ubc=np.zeros((N,3))
    grip=X[:,0]<.75
    fixed[grip,1]=True;ubc[grip,1]=np.where(X[grip,1]>y0,.5,-.5)
    anchor=int(np.argmin((X[:,0]-W+1)**2+(X[:,1]-y0)**2+(X[:,2]-thick/2)**2))
    other=int(np.argmin(X[:,0]**2+(X[:,1]-y0-Hd/4)**2+(X[:,2]-thick/2)**2))
    fixed[anchor,[0,2]]=True;fixed[other,2]=True
    xfront=a1/h-np.abs((S[:,2]+X[owner,2])/2-thick/2)/np.tan(np.pi/8) if chevron else np.full(nb,a1/h)
    mid=.5*(S+X[owner]);cross=(S[:,1]-y0)*(X[owner,1]-y0)<0
    precut=cross&(mid[:,0]<xfront)
    dead=np.zeros(nb,bool);dead[pair[precut]]=True
    protected=(gid==0)|(X[:,0]<3)|(X[:,0]>W-3)
    flag=ghost.astype(np.uint8)|(dead[pair].astype(np.uint8)*4)
    flag|=((protected[owner]|np.where(nbr>=0,protected[np.maximum(nbr,0)],False)).astype(np.uint8)*2)
    hdr=np.zeros(16);hdr[:11]=[ferr['T'],.01,1e-9,0.,100000.,.03,.1,y0,Hd,W,a1/h]
    with path.with_suffix('.bin').open('wb')as f:
        np.array([N,nb,len(si),2,0,0,0,0],np.int64).tofile(f);hdr.tofile(f)
        for ar,dtype in [(X,'<f8'),(fixed,'u1'),(ubc,'<f8'),(owner,'<i4'),(shell,'<i4'),(pair,'<i4'),(flag,'u1'),
                         (nv,'<f8'),(d0,'<f8'),(kn,'<f8'),(np.ones(nb),'<f8'),(sptr,'<i8'),(si,'<i4'),(sw,'<f8'),
                         (np.zeros(nb),'u1'),(np.ones(nb),'<f8')]:np.asarray(ar,dtype=dtype).tofile(f)
    Tnode.astype('<f8').tofile(str(path)+'.nodeT');mass.astype('<f8').tofile(str(path)+'.mass')
    with open(str(path)+'_frames.txt','w')as f:
        f.write(f'3 {N} 3\n')
        for F in frames:f.write(' '.join(f'{v:.17g}'for v in F.ravel())+'\n')
        for g,pr in zip(gid,protected):f.write(f'{g} 1 {int(pr)}\n')
    meta={'FeSi_spacing_m':h*.5,'steel_spacing_m':h,'grain_spacing_factors':[1.,.5,.5],'pc7_patch_radius_global_h':.3,'no_prescribed_crack_path_refinement':True,'tag':tag,'N':N,'bonds':nb,'ghost_bonds':int(ghost.sum()),'h_m':h,'L_H_b_m':[L,H,t],
          'net_thickness_m':.003,'a1_m':a1,'grain_boundary_x_m':xg,
          'insert_x_m':[left,right],'insert_y_halfheight_m':.005,'boundary_trace_deg':25,
          'psi_phi_rad':[.157,.367],'frames':[v.tolist()for v in frames],
          'same_AB_material':True,'FeSi_C_GPa':[222.3,135.5,123.],
          'steel_E_GPa':200,'steel_nu':.3,'rho_steel_FeSi':[7850,7650],
          'mouth_particle_count':int(grip.sum()),'affine_weight_max_error':moment_error,'weight_abs_max':weight_max,
          'chevron':chevron,'single_orientation_control':single,'height_calibration_requested_mm':height_mm,
          'assumptions':'Full carrier dimensions/insert placement use source-average insert40x10x4mm and existing initial-compliance beam height; insert begins5mm before initial tip. Placement, full orientation and carrier length are not specimen-specific measured quantities. No B-arrest endpoint or P4 is used.',
          'force_observable':'Direct reactions of full 3D particle model at mouth, not converted local K.',
          'source_average_insert_m':[.04,.01,.004],'case_insert_length_m':right-left,'far_extent_inverse_auxiliary_study':end_mm is not None,'damage_extent':'Actual cut interactions; no imposed crack-length increments.'}
    if end_mm is not None:meta['assumptions']='Case-specific far-extent trial for inverse elastic identification using the experimental P4 arrested-point compliance. Average source slab40x10x4mm is not the measured case4 size. P4 is then a calibration observation, not an independent drop prediction. Common A/B laws and P3 are not fitted.'
    if left_mm is not None:meta['assumptions']='Nominal40mm slab length retained. Its carrier placement is an inverse-elastic geometry input using P4 arrested-point compliance; previous left50.4mm was unmeasured. P3 and material thresholds are not fitted. P4 is a calibration observation, not an independent drop prediction.'
    save(str(path)+'.json',meta)
    save(O/(tag+'_input.json'),meta)
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--h-mm',type=float,default=1.);ap.add_argument('--single',action='store_true');ap.add_argument('--chevron',action='store_true');ap.add_argument('--height-mm',type=float);ap.add_argument('--gb-mm',type=float);ap.add_argument('--end-mm',type=float);ap.add_argument('--left-mm',type=float);a=ap.parse_args()
    export(a.h_mm,a.single,a.chevron,a.height_mm,a.gb_mm,a.end_mm,a.left_mm)

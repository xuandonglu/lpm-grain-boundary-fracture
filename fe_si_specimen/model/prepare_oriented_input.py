"""Parameterize the frozen full-volume model without changing material laws.

Run through ana.sh with Python -I. This only prepares input; it never launches
a fracture solve. Measured tilt/twist stay fixed. The optional spin completes
the unreported in-plane crystal axes about the measured B cleavage normal.
No experimental crossing ratio enters generation or weight optimization.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re,sys
assert sys.flags.isolated
import numpy as np

import os
P=Path(os.environ.get('FESI_WORK','.')).resolve()
O=Path(os.environ.get('FESI_RECORDS',str(P/'records'))).resolve()
source=Path(__file__).resolve().parent/'prepare_placement_input.py'
BASE_SHA='497a9f6aee54d427d20d785b205be0302460e5f1066532ae15554a0b50ee150f'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(source)==BASE_SHA,'prepare_placement_input.py differs from the version this script parameterizes.'
ap=argparse.ArgumentParser()
ap.add_argument('--case',type=int,required=True)
ap.add_argument('--spin-deg',type=float,default=0.)
ap.add_argument('--beta-deg',type=float,default=25.)
ap.add_argument('--height-mm',type=float,required=True)
ap.add_argument('--gb-mm',type=float,required=True)
ap.add_argument('--left-mm',type=float,required=True)
ap.add_argument('--right-mm',type=float,required=True)
ap.add_argument('--length-mm',type=float,required=True)
ap.add_argument('--notch-mm',type=float,required=True)
ap.add_argument('--purpose',choices=['orientation_assumption_check','frozen_transfer','specimen_geometry_calibration'],required=True)
ap.add_argument('--label',default='')
a=ap.parse_args()
assert 1<=a.case<=17 and -45<=a.spin_deg<=45 and 20<=a.beta_deg<=30
assert 0<a.left_mm<a.notch_mm<a.gb_mm<a.right_mm<a.length_mm
assert a.height_mm>=10 and re.fullmatch(r'[A-Za-z0-9_-]*',a.label)
inventory=Path(os.environ.get('FESI_SPECIMENS',str(Path(__file__).resolve().parent/'specimens.csv')))
with inventory.open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
row=next(q for q in rows if int(q['sample'])==a.case)
psi=float(row['psi_rad_printed']);phi=float(row['phi_rad_printed'])
if row['a1_mm']:
    assert abs(a.notch_mm-float(row['a1_mm']))<1e-9,'Preserve the measured initial notch.'
def label(x):return str(float(x)).replace('-','m').replace('.','p')
extra=f'oriS{label(a.spin_deg)}B{label(a.beta_deg)}A{label(a.notch_mm)}L{label(a.length_mm)}'
if a.label:extra+='_'+a.label
prefix=f's{a.case:02d}'
tag=f'{prefix}_h0p5_fine0p25_H{label(a.height_mm)}_gb{label(a.gb_mm)}_end{label(a.right_mm)}_left{label(a.left_mm)}_{extra}'
base=P/'inputs'/tag
assert not any(Path(str(base)+e).exists()for e in ['.bin','.json','.nodeT','.mass','_frames.txt','.ready.json'])
lock=P/'inputs'/('.'+tag+'.building.lock');lock.mkdir()
text=source.read_text(encoding='utf-8-sig')
replacements={
    "else's04'":"else CASE_PREFIX",
    "    path=P/'inputs'/tag":"    tag+='_'+ORIENTATION_LABEL\n    path=P/'inputs'/tag",
    'L=.100;H=':'L=SPECIMEN_LENGTH_MM/1000;H=',
    'a1=.0554;xg=':'a1=INITIAL_NOTCH_MM/1000;xg=',
    'frames,normal=orientation(25.)':'frames,normal=orientation(BOUNDARY_BETA_DEG)',
}
for old,new in replacements.items():
    assert text.count(old)==1,(old,text.count(old));text=text.replace(old,new)
ns={'__file__':str(source),'__name__':'pinned_full_volume_factory',
    'CASE_PREFIX':prefix,'ORIENTATION_LABEL':extra,
    'SPECIMEN_LENGTH_MM':a.length_mm,'INITIAL_NOTCH_MM':a.notch_mm,'BOUNDARY_BETA_DEG':a.beta_deg}
exec(compile(text,str(source)+' [parameterized private input only]','exec'),ns)
def orientation(beta):
    ra=ns['R_A']
    n0=np.array([np.sin(psi),np.sqrt(1-np.sin(psi)**2-np.sin(phi)**2),np.sin(phi)])
    na=np.array([0.,1.,0.]);v=np.cross(na,n0)
    k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    q=np.eye(3)+k+k@k/(1+na@n0)
    b=np.radians(beta);c=np.array([[np.cos(b),0,-np.sin(b)],[0,1,0],[np.sin(b),0,np.cos(b)]])
    fb=c@q@ra
    # Follow the measured cleavage family, even if an unreported completion
    # makes another {100} plane closer to the incident normal in a large-angle
    # case. Choosing the closest B plane would silently change the experiment.
    axis=int(np.argmax(abs(ra.T@na)));assert abs(abs(ra[1,axis])-1)<1e-12
    measured=fb[:,axis].copy()
    if measured[1]<0:measured=-measured
    if a.spin_deg:
        nx,ny,nz=measured;cross=np.array([[0,-nz,ny],[nz,0,-nx],[-ny,nx,0]])
        t=np.radians(a.spin_deg)
        rot=np.cos(t)*np.eye(3)+(1-np.cos(t))*np.outer(measured,measured)+np.sin(t)*cross
        fb=rot@fb
    actual=fb[:,axis].copy()
    if actual[1]<0:actual=-actual
    assert np.max(abs(actual-measured))<1e-12
    local=c.T@actual
    assert abs(local[0]-np.sin(psi))<1e-12 and abs(local[2]-np.sin(phi))<1e-12
    assert np.max(abs(fb.T@fb-np.eye(3)))<1e-12 and abs(np.linalg.det(fb)-1)<1e-12
    return [ra,ra,fb],np.array([np.cos(b),0,np.sin(b)])
ns['orientation']=orientation
ns['export'](.5,False,False,a.height_mm,a.gb_mm,a.right_mm,a.left_mm)
assert base.with_suffix('.bin').exists(),tag
meta=json.loads(base.with_suffix('.json').read_text())
assert meta['tag']==tag and np.allclose(np.array(meta['frames'])[2],orientation(a.beta_deg)[0][2],rtol=0,atol=1e-14)
meta.update(source_experiment_case=a.case,psi_phi_rad=[psi,phi],boundary_trace_deg=a.beta_deg,
    reported_angles_preserved_in_declared_orthogonal_virtual_boundary_basis=True,
    chosen_B_plane_normal_preserved_by_spin=True,unreported_B_spin_deg=a.spin_deg,
    source_angle_convention='Direction-cosine tilt/twist convention, not sequential Euler rotations. Formal short-paperEq1 supplies the beta0 limit. Finite beta is completed using the stated orthogonal virtual-boundary normal/trace basis; the thesis printed Eq2-1 has both plus signs and is not silently treated as an unambiguous finite-beta inversion. See SOURCE_ANGLE_CONVENTION_AUDIT.txt.',
    input_purpose=a.purpose,common_A_B_material_unchanged=True,
    source_inventory_sha256=sha(inventory),pinned_generator_sha256=BASE_SHA,
    assumptions='Reported tilt/twist in the declared virtual-boundary basis and any documented notch length are fixed. Global dimensions, insert endpoints and boundary placement are stated effective geometry. B spin completes unreported in-plane crystal axes about the chosen reported-cleavage normal. No crossing ratio, force scaling, prescribed damage advance or lattice-phase fitting enters this generator.',
    geometry_mm={'length':a.length_mm,'height':a.height_mm,'initial_notch':a.notch_mm,'boundary_midpoint':a.gb_mm,'insert_left':a.left_mm,'insert_right':a.right_mm},
    primary_measurement_warning='Other experiments often report angles and a scalar ratio, not a complete load-opening curve or all specimen dimensions. Do not treat this completion as uniquely measured geometry.')
for path in [base.with_suffix('.json'),O/(tag+'_input.json')]:
    path.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n','utf8')
files=[Path(str(base)+e)for e in ['.bin','.nodeT','.mass','_frames.txt','.json']]
manifest={'tag':tag,'complete_input_prepared':True,'fracture_solve_launched':False,
          'measured_angles_rad':[psi,phi],'spin_completion_deg':a.spin_deg,
          'same_A_B_material':True,'runtime_fracture_parameters_must_come_from_frozen_selected_model':True,'generator_sha256':sha(__file__),
          'pins':[{'path':str(p),'sha256':sha(p)}for p in files]}
base.with_suffix('.ready.json').write_text(json.dumps(manifest,indent=2)+'\n','utf8')
lock.rmdir();print(json.dumps(manifest,indent=2))

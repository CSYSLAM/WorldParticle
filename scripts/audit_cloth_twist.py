"""Saved-state twist checks, including sampled nonadjacent surface crossings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def crossings(points,faces,*,witnesses=None):
    points = np.asarray(points, dtype=np.float64)
    tri=points[faces];center=tri.mean(1);radius=np.linalg.norm(tri-center[:,None],axis=-1).max(-1)
    pairs=cKDTree(center).query_pairs(2*radius.max()+1e-7,output_type='ndarray')
    if not len(pairs):return 0,0.
    a,b=pairs.T
    select=~(faces[a,:,None]==faces[b,None,:]).any((1,2))
    select&=(tri[a].max(1)>=tri[b].min(1)-1e-7).all(-1)&(tri[b].max(1)>=tri[a].min(1)-1e-7).all(-1)
    a,b=a[select],b[select];count=0;depth=0.
    for first,second in ((a,b),(b,a)):
        target=tri[second];e1=target[:,1]-target[:,0];e2=target[:,2]-target[:,0]
        normal=np.cross(e1,e2);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-20)
        for edge in range(3):
            origin=tri[first,edge];direction=tri[first,(edge+1)%3]-origin
            h=np.cross(direction,e2);det=(e1*h).sum(-1);valid=abs(det)>1e-12
            inverse=np.where(valid,1/np.where(valid,det,1.),0.)
            s=origin-target[:,0];u=(s*h).sum(-1)*inverse;q=np.cross(s,e1)
            v=(direction*q).sum(-1)*inverse;t=(e2*q).sum(-1)*inverse
            hit=valid&(u>1e-5)&(v>1e-5)&(u+v<1-1e-5)&(t>1e-5)&(t<1-1e-5)
            distances=np.minimum(abs((s*normal).sum(-1)),abs(((s+direction)*normal).sum(-1)))
            count+=int(hit.sum())
            if hit.any():
                depth=max(depth,float(distances[hit].max()))
                if witnesses is not None:
                    witnesses.extend((int(left),int(right),edge,float(distance))
                                     for left,right,distance in zip(first[hit],second[hit],distances[hit],strict=True))
    return count,depth


def main():
    p=argparse.ArgumentParser();p.add_argument('--recording',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--crossing-stride',type=int,default=30)
    p.add_argument('--reference',type=Path,help='Matched pure VBD trajectory; read only by this offline audit')
    a=p.parse_args()
    run=json.loads((a.recording/'run.json').read_text());params=run['parameters']
    if run['status']!='COMPLETE':raise ValueError('Complete recording required')
    from wp_vbd.cloth_twist_scene import phase
    with np.load(a.recording/'trajectory.npz') as z:
        x=z['particle_position'].astype(float);t=z['physical_time'];faces=z['faces'];pins=z['pins']
    ny=len(pins)//2;yy=np.tile(np.linspace(-params['width']/2,params['width']/2,ny),2);sign=np.r_[-np.ones(ny),np.ones(ny)]
    options={k:params[k] for k in ('angle','turn_time','hold_time','settle_time')}
    angle=np.array([phase(float(time),**options)[0] for time in t]);theta=angle[:,None]*sign/2
    expected=np.stack((np.broadcast_to(sign*params['span']/2,theta.shape),yy*np.cos(theta),.55+yy*np.sin(theta)),-1)
    pin_error=float(np.linalg.norm(x[:,pins]-expected,axis=-1).max())
    samples=[]
    for i in sorted(set([*range(0,len(t),a.crossing_stride),len(t)-1])):
        n,depth=crossings(x[i],faces)
        samples.append(dict(time=float(t[i]),edge_face_crossings=n,maximum_crossing_depth_m=depth))
    maximum=max(r['maximum_crossing_depth_m'] for r in samples)
    reasons=[]
    if t[-1]<run['authored_duration_s']-1e-8:reasons.append('incomplete twist/untwist/relaxation timeline')
    if pin_error>5e-6:reasons.append('prescribed edges do not follow the authored twist command')
    if not run['endpoint_audit']['valid']:reasons.append('invalid material state')
    if maximum>.002:reasons.append('large sampled nonadjacent cloth self-crossing')
    response=None
    if a.reference:
        ref_run=json.loads((a.reference/'run.json').read_text())
        if ref_run['mode']!='continuous_pure_vbd_teacher' or ref_run['status']!='COMPLETE' or ref_run['parameters']!=params:
            raise ValueError('A matched complete pure VBD reference is required')
        with np.load(a.reference/'trajectory.npz') as z:
            rx=z['particle_position'].astype(float);rt=z['physical_time']
            if rx.shape!=x.shape or not np.allclose(rt,t,atol=1e-8) or not np.array_equal(z['faces'],faces):
                raise ValueError('Reference topology/times must match without interpolation')
        from measure_cloth_continuity import hinges
        hold=(t>=params['settle_time']+params['turn_time']-1e-8)&(t<=params['settle_time']+params['turn_time']+params['hold_time']+1e-8)
        own_bend=float(np.sqrt((hinges(x[hold],faces)**2).mean()))
        ref_bend=float(np.sqrt((hinges(rx[hold],faces)**2).mean()))
        ratio=own_bend/max(ref_bend,1e-12)
        response=dict(matched_reference=str(a.reference.resolve()),peak_hold_hinge_rms_rad=own_bend,
            native_peak_hold_hinge_rms_rad=ref_bend,bend_response_ratio=ratio,
            full_trajectory_shape_rms_mm=float(np.sqrt(((x-rx)**2).sum(-1).mean())*1000),
            relative_bend_envelope=[.6,1.8],offline_reference_reads_only=True)
        if ref_bend>1e-5 and not .6<=ratio<=1.8:reasons.append('bending response differs substantially from the matched native cloth')
    r=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,mode=run['mode'],physical_seconds=float(t[-1]),
        requested_peak_twist_degrees=params['angle'],maximum_prescribed_pin_error_m=pin_error,
        maximum_sampled_self_crossing_depth_m=maximum,crossing_samples=samples,endpoint_audit=run['endpoint_audit'],
        matched_response=response,
        scope='Exact prescribed-edge coverage and discrete nonadjacent triangle edge/face crossing audit. Coplanar touching and unsampled intersections are not certified; no dynamics or geometry filtering.')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='crossing_samples'}))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()

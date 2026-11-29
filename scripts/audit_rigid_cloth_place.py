"""Independently check a saved free-box placement on the clamped cloth."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();run=json.loads((a.recording/'run.json').read_text())
    if run['scene']!='research.franka_vbd_rigid_cloth' or run['mode']!='shared_network_inference':
        raise ValueError('The independent rigid-on-cloth model task is required')
    if run['status']!='COMPLETE' or not run['full_authored_timeline_recorded']:
        raise ValueError('Complete authored recording required')
    if any(run['forbidden_solver_calls'].values()) or run['teacher_trajectory_reads']:
        raise ValueError('Native dynamics or teacher reads cannot validate model inference')
    with np.load(a.recording/'trajectory.npz') as tape:
        x=tape['particle_position'].astype(float);bodies=tape['body_pose'].astype(float)
        time=tape['physical_time'];faces=tape['faces'];rest=tape['particle_rest'].astype(float)
    payload=bodies[:,run['physical_parameters']['payload_body_id']]
    reference=rest[faces];edges=reference[:,1:]-reference[:,:1]
    current=x[:,faces];current=current[:,:,1:]-current[:,:,:1]
    f=np.linalg.solve(np.linalg.cholesky(edges@edges.swapaxes(-1,-2))[None],current)
    metric=f@f.swapaxes(-1,-2)
    area=np.sqrt(np.linalg.det(metric).clip(0));stretch=np.sqrt(np.linalg.eigvalsh(metric).clip(0))
    held=time>=time[-1]-.4-1e-8
    speed=np.linalg.norm(np.diff(payload[:,:3],axis=0),axis=-1)/np.diff(time)
    half=np.asarray(run['physical_parameters']['payload_size_m'])/2
    local=np.array([[sx*half[0],sy*half[1],-half[2]] for sx in (-1,1) for sy in (-1,1)]+[[0.,0.,-half[2]]])
    gaps=[];outside=0;nearest_support=[]
    # Vertical rays against the actual deformed triangles, not a fitted
    # cloth plane or the supporting frame. No physical stepping occurs.
    for i in np.flatnonzero(held):
        frame_gaps=[]
        points=Rotation.from_quat(payload[i,3:]).apply(local)+payload[i,:3]
        tri=x[i,faces];matrix=(tri[:,1:,:2]-tri[:,:1,:2]).transpose(0,2,1)
        valid=abs(np.linalg.det(matrix))>1e-12
        matrix=matrix[valid];origin=tri[valid,0];span=tri[valid,1:]-origin[:,None]
        for point in points:
            uv=np.linalg.solve(matrix,(point[:2]-origin[:,:2])[...,None])[...,0]
            hit=(uv>=-1e-7).all(-1)&(uv.sum(-1)<=1+1e-7)
            if not hit.any():outside+=1;continue
            height=origin[:,2]+(uv*span[:,:,2]).sum(-1)
            gap=float(point[2]-height[hit].max())
            gaps.append(gap);frame_gaps.append(gap)
        nearest_support.append(min(abs(np.asarray(frame_gaps))) if frame_gaps else float('inf'))
    lift=float(payload[:,2].max()-payload[0,2]);travel=float(payload[-1,0]-payload[0,0])
    finite=bool(np.isfinite(x).all() and np.isfinite(bodies).all())
    reasons=[]
    if not finite:reasons.append('nonfinite trajectory')
    if lift<.08 or travel<.22:reasons.append('payload did not complete pick and transfer')
    if np.linalg.norm(payload[-1,:2]-[.14,-.5])>.03:reasons.append('payload did not land over the cloth center')
    if area.min()<.25 or stretch.max()>1.6:reasons.append('excessive cloth collapse or stretch')
    if outside or not gaps:reasons.append('payload bottom is outside the actual cloth surface')
    if gaps and (min(gaps)<-.004 or max(nearest_support)>.005):
        reasons.append('large payload penetration or no nearby cloth support')
    if speed[held[1:]].max()>.02:reasons.append('payload is not settled during final hold')
    result=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,physical_seconds=float(time[-1]),
        saved_states_checked=len(time),payload_peak_lift_m=lift,payload_x_travel_m=travel,
        payload_final_position_m=payload[-1,:3].tolist(),minimum_triangle_area_ratio=float(area.min()),
        maximum_principal_stretch=float(stretch.max()),bottom_points_outside_cloth=outside,
        minimum_payload_bottom_cloth_gap_m=min(gaps) if gaps else None,
        maximum_payload_bottom_cloth_gap_m=max(gaps) if gaps else None,
        worst_frame_nearest_support_distance_m=max(nearest_support) if gaps else None,
        final_hold_maximum_payload_speed_m_s=float(speed[held[1:]].max()),
        native_dynamics_calls=0,teacher_reads=0,trajectory_sha256=hashlib.file_digest((a.recording/'trajectory.npz').open('rb'),'sha256').hexdigest(),
        scope='Saved-state task and vertical support geometry checks; no dynamics. This is not a continuous collision-free certificate.')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()

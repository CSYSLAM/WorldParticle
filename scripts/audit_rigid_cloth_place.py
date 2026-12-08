"""Independently check a saved free-box placement on the clamped cloth."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def grasp_motion(run, particles, poses, times):
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from wp_vbd.newton_source import activate_newton_source, newton_revision

    activate_newton_source()
    import newton
    import warp as wp
    from wp_vbd.franka_reference_data import recorded_rigid_cloth_builder
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.surface_joint_scene import export_model

    if run['newton_source']['revision'] != newton_revision():
        raise ValueError('Use the original Newton revision to measure the rigid grasp')
    torch.set_num_threads(1)
    wp.init()
    params = run['physical_parameters']
    build = recorded_rigid_cloth_builder(run, newton)
    example = build(wp, newton, device='cpu', initialize_controls=False, arm_drive_ke=params['arm_drive_ke'],
                    grasp_height=params['grasp_height'], place_height=params['place_height_m'],
                    grip_open=params['grip_open'], grip_closed=params['grip_closed'], friction=params.get('friction_override'))
    model = example.model
    labels = [name.rsplit('/', 1)[-1] for name in model.body_label]
    hand_label = 'fr3_hand' if 'fr3_hand' in labels else 'fr3_link7'
    hand = labels.index(hand_label)
    jaws = [labels.index(label) for label in ('fr3_leftfinger', 'fr3_rightfinger')]
    payload = params['payload_body_id']
    if payload != example.payload_id or poses.shape[1] != model.body_count or particles.shape[1] != model.particle_count:
        raise ValueError('The recorded payload and jaw layout must match the rebuilt scene')
    first, last = 1.7, 4.3
    carried = np.flatnonzero((times >= first - 1e-9) & (times <= last + 1e-9))
    if len(carried) < 2 or times[carried[0]] > first + 1e-8 or times[carried[-1]] < last - 1e-8:
        return None

    hand_frames = Rotation.from_quat(poses[carried, hand, 3:]).inv()
    relative = hand_frames.apply(poses[carried, payload, :3] - poses[carried, hand, :3])
    relative_rotation = hand_frames * Rotation.from_quat(poses[carried, payload, 3:])
    axis = hand_frames[0].apply(poses[carried[0], jaws[1], :3] - poses[carried[0], jaws[0], :3])
    axis /= np.linalg.norm(axis)
    shift = relative - relative[0]
    normal = shift @ axis
    tangent = shift - normal[:, None] * axis
    rotation = (relative_rotation[0].inv() * relative_rotation).magnitude()

    scene = export_model(model, run['solver_configuration'], run['scene'], newton, run['physical_dt'], 'cpu')
    oracle = SurfaceJointCollisionOracle(model, scene, wp, newton, motion_budget=run.get('detection_motion_budget') or .012)
    bilateral = 0
    maximum_overlap = 0.
    count = model.particle_count
    with torch.no_grad():
        for index in carried:
            example.state_0.particle_q.assign(particles[index].astype(np.float32))
            example.state_0.body_q.assign(poses[index].astype(np.float32))
            state, _, _ = native_state(model, example.state_0, wp)
            rigid = oracle.query(state).rigid
            depth = rigid.geometry(scene, state)[-1][0] - rigid.physical_margin
            loaded = ((rigid.owners == payload + count).any(-1) & (rigid.material > 0.) & (depth > 0.))
            sides = [loaded & (rigid.owners == jaw + count).any(-1) for jaw in jaws]
            bilateral += int(all(bool(side.any()) for side in sides))
            maximum_overlap = max(maximum_overlap, float(depth.masked_fill(~(sides[0] | sides[1]), 0.).amax())
                                  if depth.numel() else 0.)
    return dict(window_s=[first, last], samples=len(carried), bilateral_contact_samples=bilateral,
                tangential_slip_m=float(np.linalg.norm(tangent, axis=-1).max()),
                normal_motion_m=float(np.abs(normal).max()), relative_rotation_deg=float(np.degrees(rotation.max())),
                maximum_jaw_payload_overlap_m=maximum_overlap,
                scope='Recorded payload motion relative to the moving hand and sampled jaw geometry.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    reference = p.add_mutually_exclusive_group()
    reference.add_argument('--native-reference',action='store_true',help='Audit an explicit offline VBD reference')
    reference.add_argument('--native-recovery',action='store_true',help='Audit an offline continuation from a model state')
    p.add_argument('--allow-incomplete',action='store_true',
                   help='Measure an incomplete recording while keeping task acceptance failed')
    p.add_argument('--check-grasp-geometry', action='store_true',
                   help='Measure carried slip and sampled bilateral jaw contact on the authored motion')
    a=p.parse_args();run=json.loads((a.recording/'run.json').read_text())
    mode = ('continuous_pure_vbd_continuation' if a.native_recovery else
            'offline_vbd_reference' if a.native_reference else 'shared_network_inference')
    if run['scene']!='research.franka_vbd_rigid_cloth' or run['mode']!=mode:
        raise ValueError(f'A rigid-on-cloth recording in {mode} mode is required')
    if a.native_recovery:
        complete = (run['status']=='COMPLETE' and run['source_start_frame'] > 0
                    and run['endpoint_audit']['valid'] and not run['nn_backbone_calls']
                    and run['source_start_time_s'] + run['physical_seconds'] >= 6.4 - 1e-9)
    else:
        complete = run['status']=='COMPLETE' and run['full_authored_timeline_recorded']
    if not complete and (a.native_reference or a.native_recovery or not a.allow_incomplete):
        raise ValueError('Complete authored recording required')
    native_steps=run.get('native_dynamics_calls',0) if a.native_recovery else run.get('reference_vbd_steps',0)
    if (any(run.get('forbidden_solver_calls',{}).values()) or run['teacher_trajectory_reads']
            or (a.native_reference or a.native_recovery)!=(native_steps>0)):
        raise ValueError('Recording dynamics do not match the declared audit mode')
    with np.load(a.recording/'trajectory.npz') as tape:
        x=tape['particle_position'].astype(float);bodies=tape['body_pose'].astype(float)
        time=tape['physical_time'];faces=tape['faces']
        rest=tape['particle_material_rest' if a.native_recovery else 'particle_rest'].astype(float)
    if a.native_recovery:
        time = time + run['source_start_time_s']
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
    if not complete:reasons.append('incomplete authored trajectory')
    if not finite:reasons.append('nonfinite trajectory')
    if not a.native_recovery and (lift<.08 or travel<.22):
        reasons.append('payload did not complete pick and transfer')
    if np.linalg.norm(payload[-1,:2]-[.14,-.5])>.03:reasons.append('payload did not land over the cloth center')
    if area.min()<.25 or stretch.max()>1.6:reasons.append('excessive cloth collapse or stretch')
    if outside or not gaps:reasons.append('payload bottom is outside the actual cloth surface')
    if gaps and (min(gaps)<-.004 or max(nearest_support)>.005):
        reasons.append('large payload penetration or no nearby cloth support')
    terminal_speed=float(speed[held[1:]].max(initial=0.))
    if terminal_speed>.02:reasons.append('payload is not settled during final hold')
    result=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,
        recording=str(a.recording.resolve()),physical_seconds=float(time[-1]),
        saved_states_checked=len(time),payload_peak_lift_m=lift,payload_x_travel_m=travel,
        payload_final_position_m=payload[-1,:3].tolist(),minimum_triangle_area_ratio=float(area.min()),
        maximum_principal_stretch=float(stretch.max()),bottom_points_outside_cloth=outside,
        minimum_payload_bottom_cloth_gap_m=min(gaps) if gaps else None,
        maximum_payload_bottom_cloth_gap_m=max(gaps) if gaps else None,
        worst_frame_nearest_support_distance_m=max(nearest_support) if gaps else None,
        final_hold_maximum_payload_speed_m_s=terminal_speed,
        recovery_only=a.native_recovery,
        mode=mode,native_dynamics_calls=native_steps,teacher_reads=0,
        run_sha256=hashlib.sha256((a.recording/'run.json').read_bytes()).hexdigest(),
        trajectory_sha256=hashlib.file_digest((a.recording/'trajectory.npz').open('rb'),'sha256').hexdigest(),
        scope='Saved-state task and vertical support geometry checks; no dynamics. This is not a continuous collision-free certificate.')
    if a.check_grasp_geometry:
        result['carried_grasp'] = grasp_motion(run, x, bodies, time)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()

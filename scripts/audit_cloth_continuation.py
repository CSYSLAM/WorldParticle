"""Audit a held-cloth native continuation and its source/split lineage."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def contact_geometry(run,arrays,phase,soft_contact_max=None):
    """Inspect every saved state using the same geometry as the final task gate."""
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.soft_surface_ports import SoftContactCapacityError, native_state
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):raise AssertionError('Continuation audit executes no dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbid;cls.step=forbid
    e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
    scene=export_model(e.model,run['solver_configuration'],run['scene'],newton,run['physical_dt'],'cpu',
        motion_budget=.012,full_surface=True,allow_mimic=True,broad_phase='kdtree')
    oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton,soft_contact_max=soft_contact_max)
    fingers=[i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1] in ('fr3_leftfinger','fr3_rightfinger')]
    if len(fingers)!=2:raise ValueError('Exactly two physical finger bodies required')
    patch=torch.tensor(e.patch_ids);overlap_max=0.;bilateral=[];times=arrays['physical_time']
    capacity_expansions = 0
    for index,(points,body) in enumerate(zip(arrays['particle_position'],arrays['body_pose'])):
        e.state_0.particle_q.assign(points);e.state_0.body_q.assign(body)
        state,com,_=native_state(e.model,e.state_0,wp)
        try:
            soft = oracle.query(state).soft
        except SoftContactCapacityError as overflow:
            # Keep every geometrically generated witness at this saved pose.
            # The larger allocation is reused for all later samples.
            capacity = max(2 * overflow.capacity, overflow.required)
            oracle = SurfaceJointCollisionOracle(e.model, scene, wp, newton, soft_contact_max=capacity)
            capacity_expansions += 1
            soft = oracle.query(state).soft
        depth=soft.geometry(state,com)[-1][0]
        eligible=soft.mesh_force_filter(state,com)[0] if soft.mesh_force_filter is not None else torch.ones_like(depth,dtype=torch.bool)
        owners=soft.ports.owners[:,0]-e.model.particle_count
        dynamic=eligible&(owners>=0)&(owners<e.model.body_count)
        if bool(dynamic.any()):overlap_max=max(overlap_max,float((depth-soft.shape_margin)[dynamic].max()))
        if phase=='held' or times[index]>=times[-1]-.4:
            active=eligible&(depth>0)&torch.isin(soft.corners,patch).any(-1)
            bilateral.append(all(bool((active&(owners==finger)).any()) for finger in fingers))
    return dict(maximum_robot_cloth_overlap_m=max(0.,overlap_max),held_bilateral_fraction=float(np.mean(bilateral)),
                soft_contact_capacity=len(oracle.contacts.soft_contact_particle),
                soft_contact_capacity_expansions=capacity_expansions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--source-id',required=True)
    p.add_argument('--split',choices=('training','validation'),required=True)
    p.add_argument('--phase',choices=('held','acquisition','lifting'),default='held',
                   help='Acquisition may start on the table, but must finish in a stable lifted grasp')
    p.add_argument('--geometry-soft-contact-capacity', type=int,
                   help='Reserve capacity for all detected contacts in densely folded verification geometry')
    a=p.parse_args()
    if a.geometry_soft_contact_capacity is not None and a.geometry_soft_contact_capacity < 1:
        p.error('Use a positive native soft contact capacity')
    from audit_cloth_twist import crossings
    from wp_vbd.cloth_drape_metrics import drape_metrics
    run=json.loads((a.recording/'run.json').read_text())
    source=Path(run['source_motor_schedule']);original=json.loads((source/'run.json').read_text())
    item=next(r for r in json.loads(a.manifest.read_text())['items'] if r['id']==a.source_id)
    reasons=[]
    def require(ok,message):
        if not ok:reasons.append(message)
    require(item['split']==a.split,'Declared material belongs to another split')
    for key,value in item['parameters'].items():
        require(np.isclose(original['physical_parameters'].get(key,np.nan),value),'Source material mismatch: '+key)
        require(np.isclose(run['physical_parameters'].get(key,np.nan),value),'Native material mismatch: '+key)
    require(run['mode']=='continuous_pure_vbd_continuation' and run['status']=='COMPLETE','Complete native continuation required')
    require(run.get('nn_backbone_calls',0)==0 and run['optimizer_updates']==0,'Native continuation used a network or optimizer')
    require(run['reference_pose_contract']=='immutable_fk_matching_model_joint_q','Immutable original FK contract required')
    if a.split=='training':require(run.get('reference_immutable_after_dynamics') is True,'Immutable model reference was not checked after native dynamics')
    require(original['mode']=='shared_network_inference' and not any(original['forbidden_solver_calls'].values()),'Source is not independent model inference')
    require(original.get('teacher_trajectory_reads',0)==0,'Source read future native states')
    with np.load(a.recording/'trajectory.npz') as z:arrays={k:z[k].copy() for k in z.files}
    observations = run.get('observation_hz', 180)
    control_hz = run.get('control_hz', 60)
    stride, remainder = divmod(observations, control_hz)
    if stride < 1 or remainder or (len(arrays['physical_time']) - 1) % stride:
        raise ValueError('Recovery tape must contain whole control intervals at a uniform observation cadence')
    start=run['source_start_frame'];count=(len(arrays['physical_time'])-1)//stride
    with np.load(source/'trajectory.npz') as z:
        rest=z['particle_position'][0].copy()
        source_start=float(z['physical_time'][start])
        require(np.isclose(source_start,run['source_start_time_s'],rtol=0.,atol=1e-9),
                'Native start time differs from actual source clock')
        for key in ('particle_position','particle_velocity','body_pose','body_velocity'):
            require(np.array_equal(arrays[key][0],z[key][start]),'Native start differs from actual own state: '+key)
        require(np.array_equal(arrays['particle_material_rest'],z['particle_material_rest']),'Material rest reference changed')
        control=z['motor_target'][start:start+count+1]
        expected=np.concatenate((control[:1],np.repeat(control[1:],stride,axis=0)))
        require(np.array_equal(arrays['motor_target'],expected),'Authored motor schedule changed')
    x=arrays['particle_position'].astype(float);faces=arrays['faces'];t=arrays['physical_time']
    require(all(np.isfinite(arrays[key]).all() for key in ('particle_position','particle_velocity','body_pose','body_velocity')),'Nonfinite native state')
    require(np.allclose(np.diff(t),1/observations,atol=1e-10,rtol=0),'Unexpected native observation clock')
    corner=run['corner_id'];corner_excursion=float(np.linalg.norm(x[:,corner]-x[0,corner],axis=-1).max())
    clearance=float(x[:,:,2].min()-.2-.0015)
    if a.phase=='held':
        require(corner_excursion<.04,'Held corner left its stationary grasp region')
        require(clearance>.005,'Cloth dropped back onto the table')
    else:
        if a.phase == 'lifting':
            require(.8 <= source_start < 2. and source_start + float(t[-1]) >= 2.4 - 1e-9,
                    'Lifting continuation must start during the lift and include 0.4 s of hold')
        else:
            require(source_start<.8 and source_start+float(t[-1])>=2.-1e-9,
                    'Acquisition must cover approach through the held phase')
        late=t>=t[-1]-.4
        clearance=float(x[late,:,2].min()-.2-.0015)
        require(clearance>.005,'Cloth did not finish with the whole surface off the table')
        initial_z = rest[corner, 2] if a.phase == 'lifting' else x[0, corner, 2]
        require(float(x[-1,corner,2]-initial_z)>.20,'Continuation did not lift the corner')
    held_gap=None
    if 'cloth_tool_body_index' in run:
        from scipy.spatial.transform import Rotation
        from wp_vbd.franka_cloth_corner_scene import TOOL_OFFSET
        pose=arrays['body_pose'][:,run['cloth_tool_body_index']]
        tool=pose[:,:3]+Rotation.from_quat(pose[:,3:]).apply(np.tile(TOOL_OFFSET,(len(pose),1)))
        held=t>=t[-1]-.4 if a.phase!='held' else np.ones(len(t),dtype=bool)
        held_gap=float(np.linalg.norm(x[held,corner]-tool[held],axis=-1).max())
        require(held_gap<.05,'Native corner separated from the actual gripper')
    speed=float(np.linalg.norm(arrays['particle_velocity'],axis=-1).max())
    require(speed<5.,'Excessive native material speed')
    ref=arrays['particle_material_rest'][faces].astype(float);edge0=ref[:,1:]-ref[:,:1]
    tri=x[:,faces];edge=tri[:,:,1:]-tri[:,:,:1]
    normalized=np.linalg.solve(np.linalg.cholesky(edge0@edge0.swapaxes(-1,-2))[None],edge)
    stretch=np.sqrt(np.linalg.eigvalsh(normalized@normalized.swapaxes(-1,-2)).clip(0))
    area=np.linalg.norm(np.cross(edge[:,:,0],edge[:,:,1]),axis=-1)/np.linalg.norm(np.cross(edge0[:,0],edge0[:,1]),axis=-1)[None]
    require(float(stretch.max())<1.6 and float(area.min())>.25,'Excessive native cloth distortion')
    indices=sorted(set(range(0,len(x),30))|{len(x)-1})
    crossing=max(crossings(x[i],faces)[1] for i in indices)
    require(crossing<=.002,'Excessive sampled nonadjacent self crossing')
    contact=contact_geometry(run,arrays,a.phase,a.geometry_soft_contact_capacity)
    require(contact['maximum_robot_cloth_overlap_m']<=.004,'Large robot-cloth overlap')
    require(contact['held_bilateral_fraction']>=.9,'Native corner is not held by both fingers')
    first=drape_metrics(rest,x[0],faces,corner);last=drape_metrics(rest,x[-1],faces,corner)
    if a.phase == 'lifting':
        require(last['panel_width_ratio'] >= .55 and last['panel_normal_coherence'] >= .60,
                'Lifting continuation did not retain the held drape shape')
    else:
        require(last['panel_width_ratio']<.8*first['panel_width_ratio'],'Continuation does not demonstrate substantial draping')
    report=dict(status='FAIL' if reasons else 'PASS',reasons=reasons,split=a.split,source_material_id=a.source_id,
        source_model_trajectory=str(source),recording=str(a.recording),physical_seconds=float(t[-1]),
        source_time_range_s=[source_start,source_start+float(t[-1])],
        phase=a.phase,held_corner_tool_gap_m=held_gap,
        contact_geometry=contact,
        exact_own_initial_state_and_control=True if not any('differs' in r or 'schedule' in r for r in reasons) else False,
        original_rest_reference_unchanged=not any('reference' in r for r in reasons),
        run_sha256=hashlib.sha256((a.recording/'run.json').read_bytes()).hexdigest(),
        trajectory_sha256=hashlib.sha256((a.recording/'trajectory.npz').read_bytes()).hexdigest(),
        maximum_corner_excursion_m=corner_excursion,minimum_cloth_table_clearance_m=clearance,
        maximum_material_speed_m_s=speed,maximum_principal_stretch=float(stretch.max()),minimum_triangle_area_ratio=float(area.min()),
        maximum_sampled_self_crossing_depth_m=float(crossing),initial_drape=first,final_drape=last,
        scope='Saved native recovery: exact own start/control and original rest; phase-specific lift/hold, every-state robot contact geometry, distortion and sampled self crossing. No dynamics or interpolation; not an independent initial-asset trajectory or continuous intersection certificate.')
    (a.recording/'continuation_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()

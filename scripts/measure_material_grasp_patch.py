"""Track the same captured material points in their actual finger frames."""
import argparse
import functools
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--case',choices=('franka','piper'),required=True)
    p.add_argument('--capture-time',type=float,required=True)
    p.add_argument('--end-time',type=float,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run=json.loads((a.recording/'run.json').read_text())
    assert run['status']=='COMPLETE'
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    assert run['newton_source']['revision']==newton_revision()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from scipy.spatial.transform import Rotation
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.soft_surface_ports import native_state
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def forbid(*unused,**kwargs):raise AssertionError('Saved-contact measurement executes no dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=functools.wraps(cls.__init__)(forbid);cls.step=forbid
    params=run['physical_parameters'];a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.case=='piper':
        from wp_vbd.piper_soft_place_scene import build
        e=build(wp,newton,asset=run['asset'],output=a.output.parent/'piper_audit_asset',device='cpu',
                initialize_controls=False,friction=params['friction'])
        labels={'link7','link8'}
    else:
        from wp_vbd.franka_vbd_scene import build
        e=build(wp,newton,device='cpu',initialize_controls=False,substeps=3,
            material_mu=params['tet_material'][0],material_lambda=params['tet_material'][1],
            grasp_x=params['grasp_x'],grasp_yaw=params['grasp_yaw'],grasp_height=params['grasp_height'],
            grip_open=params['grip_open'],grip_closed=params['grip_closed'],arm_drive_ke=params['arm_drive_ke'])
        labels={'fr3_leftfinger','fr3_rightfinger'}
    fingers=[i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1] in labels]
    if len(fingers)!=2:raise ValueError('Two actual fingers required: '+repr(e.model.body_label))
    scene=export_model(e.model,run['solver_configuration'],run['scene'],newton,run['physical_dt'],'cpu')
    scene.metadata['detection_motion_budget']=.012
    oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    with np.load(a.recording/'trajectory.npz') as z:
        x=z['particle_position'].astype(float);bodies=z['body_pose'].astype(float);times=z['physical_time']
    index=int(np.argmin(abs(times-a.capture_time)));end=int(np.argmin(abs(times-a.end_time)))
    assert end>index
    e.state_0.particle_q.assign(x[index].astype(np.float32));e.state_0.body_q.assign(bodies[index].astype(np.float32))
    state,com,_=native_state(e.model,e.state_0,wp);contacts=oracle.query(state);soft=contacts.soft
    depth=soft.geometry(state,com,jacobian=False)[-1][0]
    eligible=soft.mesh_force_filter(state,com)[0] if soft.mesh_force_filter is not None else torch.ones_like(depth,dtype=torch.bool)
    owner=soft.ports.owners[:,0]-e.model.particle_count
    selected=eligible&(depth>1e-6)&torch.isin(owner,torch.tensor(fingers))
    if not bool(selected.any()):raise ValueError('No active side-of-finger material contacts at capture time')
    ids=soft.ports.ids[selected].numpy();weights=soft.ports.weights[selected,1].numpy()
    assert not ((ids>=len(x[0]))&(weights>0)).any()
    points=(x[:,np.minimum(ids,len(x[0])-1)]*weights[None,:,:,None]).sum(2)
    body_ids=owner[selected].numpy();poses=bodies[:,body_ids]
    local=Rotation.from_quat(poses[:,:,3:].reshape(-1,4)).inv().apply(
        (points-poses[:,:,:3]).reshape(-1,3)).reshape(len(times),len(body_ids),3)
    change=local[index+1:end+1]-local[index:end]
    displacement=Rotation.from_quat(poses[index+1:end+1,:,3:].reshape(-1,4)).apply(change.reshape(-1,3)).reshape(change.shape)
    downward=-displacement[...,2].sum(0)*1000
    captured_normal=soft.normal[selected].numpy()
    capture_points=soft.geometry(state,com,jacobian=False)[0][0,selected].numpy()
    separation=capture_points[:,1]-capture_points[:,0]
    tangent_offset=separation-(separation*captured_normal).sum(-1,keepdims=True)*captured_normal
    local_normal=Rotation.from_quat(poses[index,:,3:]).inv().apply(captured_normal)
    normals=Rotation.from_quat(poses[index+1:end+1,:,3:].reshape(-1,4)).apply(
        np.broadcast_to(local_normal,change.shape).reshape(-1,3)).reshape(change.shape)
    tangent=displacement-(displacement*normals).sum(-1,keepdims=True)*normals
    tangent_downward=-tangent[...,2].sum(0)*1000
    result=dict(case=a.case,recording=str(a.recording.resolve()),capture_time=float(times[index]),end_time=float(times[end]),
        captured_rows=int(selected.sum()),finger_body_ids=fingers,
        mean_material_contact_downward_mm=float(downward.mean()),median_material_contact_downward_mm=float(np.median(downward)),
        p90_material_contact_downward_mm=float(np.quantile(downward,.9)),
        mean_tangential_contact_downward_mm=float(tangent_downward.mean()),
        median_tangential_contact_downward_mm=float(np.median(tangent_downward)),
        captured_normal_z_abs_mean=float(np.abs(captured_normal[:,2]).mean()),
        captured_initial_tangent_offset_mean_mm=(tangent_offset.mean(0)*1000).tolist(),
        captured_initial_tangent_offset_max_mm=float(np.linalg.norm(tangent_offset,axis=-1).max()*1000),
        by_finger={str(i):dict(rows=int((body_ids==i).sum()),mean_downward_mm=float(downward[body_ids==i].mean())) for i in fingers},
        native_dynamics_calls=0,optimizer_updates=0,
        scope='Same barycentric material points selected by active native geometry at capture, tracked in actual finger frames. Measures interface patch movement, distinct from free material centroid sag; not a continuous no-slip certificate.')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

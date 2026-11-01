"""Explicit offline VBD teacher capture for a complete authored screw cycle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pitch',type=float);p.add_argument('--frames',type=int,default=360);p.add_argument('--iterations',type=int);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    if args.output.exists() or args.report.exists():raise FileExistsError('Do not overwrite a frozen reference')
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd import math3d as so3
    from wp_vbd.official import make_example
    from wp_vbd.general_joint_scene import export_model
    from wp_vbd.general_joint_export import read_controls
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()
    assert source_sha=='25298aea1691e060c86f95e8d2b773c898c006d3'
    identifier='basic.example_basic_mimic_joint';arguments=('--pitch',str(args.pitch)) if args.pitch is not None else ()
    example,solvers,_=make_example(identifier,reference=True,preserve_defaults=True,arguments=arguments,iterations=args.iterations)
    source,configuration=solvers[0];configuration['iterations']=source.iterations
    scene=export_model(example.model,configuration,identifier,newton,example.sim_dt,'cpu');spec=scene.joint_spec
    source_fields={}
    for name in ('body_mass','body_inv_mass','body_inertia','body_inv_inertia','body_com','body_q','shape_type','shape_body','shape_transform','shape_scale','shape_flags','shape_margin','shape_collision_radius','shape_material_ke','shape_material_kd','shape_material_mu','joint_type','joint_parent','joint_child','joint_X_p','joint_X_c','joint_axis','joint_dof_dim','joint_q_start','joint_qd_start','joint_target_q_start','joint_q','joint_enabled','joint_target_ke','joint_target_kd','joint_limit_lower','joint_limit_upper','joint_limit_ke','joint_limit_kd','joint_mimic_joint','joint_mimic_coeffs'):
        source_fields['source__'+name]=getattr(example.model,name).numpy().copy()
    trajectory=[];histories=[];forces=[];targets=[];rates=[];efforts=[];native=[];previous=None
    def state(value):
        pose=torch.as_tensor(value.body_q.numpy()).double();q=pose[:,3:];velocity=value.body_qd.numpy().astype(np.float64)
        return {'x':(pose[:,:3]+so3.rotate(q,scene.body_com[:-1])).numpy(),'q':q.numpy(),'v':velocity[:,:3],'omega':velocity[:,3:]}
    def history():
        winding=source.joint_angle_prev.numpy();result=np.zeros(len(spec.owners),np.float64);single=spec.angular_mode.numpy()==1
        result[single]=winding[spec.dof_index.numpy()[single,3]];return result
    original=source.step
    def capture(state_in,state_out,control,contacts,dt,**kwargs):
        nonlocal previous
        pose=state_in.body_q.numpy();velocity=state_in.body_qd.numpy()
        if previous is None:trajectory.append(state(state_in));histories.append(history());native.append(pose.copy())
        else:assert np.array_equal(pose,previous[0]) and np.array_equal(velocity,previous[1])
        controls=read_controls(spec,control);targets.append(controls[0][0].numpy());rates.append(controls[1][0].numpy());efforts.append(controls[2][0].numpy());forces.append(state_in.body_f.numpy().copy())
        original(state_in,state_out,control,contacts,dt,**kwargs)
        previous=(state_out.body_q.numpy().copy(),state_out.body_qd.numpy().copy())
        trajectory.append(state(state_out));histories.append(history());native.append(previous[0])
    source.step=capture
    for frame in range(args.frames):example.step()
    example.test_final()
    arrays={key:np.stack([s[key] for s in trajectory]) for key in trajectory[0]}
    arrays.update(history__joint_angle_prev=np.asarray(histories),force=np.asarray(forces),input_joint_target=np.asarray(targets),input_joint_target_rate=np.asarray(rates),input_joint_effort=np.asarray(efforts),native_body_pose=np.asarray(native))
    assert all(np.isfinite(value).all() for value in arrays.values())
    metadata={**scene.metadata,'teacher_iterations':source.iterations,'teacher_frames':args.frames,'teacher_substeps':len(forces),'native_preserve_defaults':True,'authored_arguments':list(arguments),'reference_final_check':'PASS','newton_sha':source_sha,'teacher_target':'Explicit offline authored VBD finite-budget reference. No converged-trajectory identity claim.','complete_control_cycle':args.frames>=360}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**{key:value.numpy() for key,value in scene.values.items()},**{'joint__'+key:value.numpy() for key,value in vars(spec).items()},**{'mimic__'+key:value.numpy() for key,value in vars(scene.mimic_spec).items()},**source_fields,**arrays,metadata=json.dumps(metadata))
    result={'status':'OFFLINE_FULL_CYCLE_REFERENCE_READY','path':str(args.output),'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),'demo':identifier,'pitch':example.pitch,'frames':args.frames,'physical_substeps':len(forces),'iterations':source.iterations,'full_vbd_teacher_calls':len(forces),'new_shared_optimizer_updates':0,'original_test_final':'PASS','max_abs_screw_angle':example.max_abs_screw_angle,'max_abs_coupling_error':example.max_abs_coupling_error,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Offline teacher data only. Does not count as training or learned inference.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

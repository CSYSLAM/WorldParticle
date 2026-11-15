"""Isolate native VBD rest, gravity, contact and finger-mimic behavior.

This is an offline diagnostic, never a model-inference or training entry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda:0'), default='cuda:0')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--mimic-relaxation', type=float, default=1.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.iterations < 1: parser.error('Positive budgets required')
    if args.output.exists(): raise FileExistsError(args.output)
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(args.device, ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    sys.path.append('/home/oem/code/engine/newton/.venv/lib/python3.12/site-packages')
    from wp_vbd.franka_vbd_scene import build
    from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation
    adaptation = ReferenceMimicRelaxation(args.mimic_relaxation).install()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbidden(*unused, **kwargs): raise AssertionError('No Featherstone in the pure-VBD reference audit')
    newton.solvers.SolverFeatherstone.__init__ = forbidden
    newton.solvers.SolverFeatherstone.step = forbidden
    args.output.mkdir(parents=True)
    cases = []
    for gravity, contact, mimic in [(False,False,True),(False,False,False),
                                     (True,False,True),(True,False,False),
                                     (True,True,True),(True,True,False)]:
        name = f'gravity{int(gravity)}_contact{int(contact)}_mimic{int(mimic)}'
        e = build(wp,newton,device=args.device,start_time=1.3,substeps=10,
                  material_mu=5000.,material_lambda=5000.,arm_drive_ke=20000.,
                  grasp_x=0.,grasp_yaw=-np.pi/4,grip_closed=.024)
        if not gravity: wp.to_torch(e.model.gravity).zero_()
        if not mimic: e.model.joint_mimic_joint.fill_(-1)
        if not contact:
            flags=e.model.shape_flags.numpy()
            e.model.shape_flags.assign(flags & ~int(newton.ShapeFlags.COLLIDE_PARTICLES|newton.ShapeFlags.COLLIDE_SHAPES))
        pipeline = newton.CollisionPipeline(e.model,deterministic=True,enable_rigid_soft_full_surface_contact=True)
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverVBD(e.model,iterations=args.iterations,
            integrate_with_external_rigid_solver=False,particle_enable_self_contact=False,
            rigid_body_contact_buffer_size=512,rigid_body_particle_contact_buffer_size=1024,
            rigid_joint_linear_ke=1e5,rigid_joint_angular_ke=1e5,
            rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
        body0=e.state_0.body_q.numpy().copy();particle0=e.state_0.particle_q.numpy().copy()
        qout=wp.empty_like(e.model.joint_q);qdout=wp.empty_like(e.model.joint_qd)
        points=[];bodies=[];angles=[];start=time.perf_counter()
        for step in range(args.steps):
            e.state_0.clear_forces();e.state_1.clear_forces()
            pipeline.collide(e.state_0,contacts)
            solver.step(e.state_0,e.state_1,e.control,contacts,e.sim_dt)
            e.state_0,e.state_1=e.state_1,e.state_0
            newton.eval_ik(e.model,e.state_0,qout,qdout)
            points.append(e.state_0.particle_q.numpy().copy());bodies.append(e.state_0.body_q.numpy().copy());angles.append(qout.numpy().copy())
        p=np.asarray(points).astype(float);body=np.asarray(bodies).astype(float)
        tet=e.model.tet_indices.numpy();v=p[:,tet];v0=particle0[tet].astype(float)
        ratio=np.linalg.det(v[:,:,1:]-v[:,:,:1])/np.linalg.det(v0[:,1:]-v0[:,:1])
        rows={'case':name,'gravity':gravity,'contact':contact,'mimic':mimic,'steps':args.steps,
              'seconds':args.steps*e.sim_dt,'wall_seconds':time.perf_counter()-start,
              'finite':bool(np.isfinite(p).all() and np.isfinite(body).all()),
              'max_body_origin_motion_m':float(np.linalg.norm(body[:,:,:3]-body0[None,:,:3],axis=-1).max()),
              'max_particle_motion_m':float(np.linalg.norm(p-particle0[None],axis=-1).max()),
              'particle_center_vertical_change_m':float((p[-1]-particle0).mean(0)[2]),
              'min_tet_volume_ratio':float(ratio.min()),'max_tet_volume_ratio':float(ratio.max()),
              'initial_joint_q':e.model.joint_q.numpy().tolist(),'final_joint_q':angles[-1].tolist(),
              'body_color_sizes':[len(group) for group in e.model.body_color_groups]}
        cases.append(rows)
        np.savez_compressed(args.output/(name+'.npz'),particle_position=np.asarray(points),body_pose=np.asarray(bodies),joint_position=np.asarray(angles))
        print(json.dumps(rows),flush=True)
    adaptation.restore()
    files=[Path(__file__),ROOT/'src/wp_vbd/franka_vbd_scene.py',ROOT/'src/wp_vbd/reference_mimic_relaxation.py']
    result={'status':'OFFLINE_NATIVE_VBD_DIAGNOSTIC_COMPLETE','device':args.device,'iterations':args.iterations,
            'control':'Constant initial targets; IK is not run after initialization.',
            'cases':cases,'mimic_relaxation':args.mimic_relaxation,'adapted_mimic_projection_calls':adaptation.calls,
            'new_optimizer_updates':0,'training_admitted':False,'featherstone_calls':0,
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (args.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__': main()

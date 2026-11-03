"""Record independent shared-model cloth_twist states without rendering each substep."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v220/shared_strict.pt')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--frames',type=int,default=360)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--physics-device',choices=('cpu',),help='Optional CPU physical operators with CUDA neural blocks')
    parser.add_argument('--resolution',type=int,help='Explicit lower resolution cloth grid preview')
    parser.add_argument('--state-interval',type=int,default=0,help='Save exact native/accepted-history states every N video frames')
    parser.add_argument('--neural-graphs',action='store_true');parser.add_argument('--profile',action='store_true')
    parser.add_argument('--neural-precision',choices=('fp32','bf16'),default='fp32')
    parser.add_argument('--simulation-substeps',type=int,help='Explicit numerical preview; changes h while retaining original60Hz controls')
    parser.add_argument('--self-motion-budget',type=float,default=.005)
    parser.add_argument('--duty-cycle',type=float,default=.25);args=parser.parse_args()
    if args.frames<1 or not 0<args.duty_cycle<=1:parser.error('Positive frames and duty in(0,1] required')
    if args.simulation_substeps is not None and args.simulation_substeps<1:parser.error('Positive simulation substeps required')
    if args.state_interval<0:parser.error('Nonnegative saved-state interval required')
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(args.device,ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model,authored_full_surface
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.neural_cuda_graph import enable_attention_replay,attention_replay_report
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    physical_device=args.physics_device or args.device
    if args.physics_device and not args.device.startswith('cuda'):parser.error('CPU physics routing requires a CUDA neural device')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(physical_device)
    if physical_device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config={**stored['config']['model'],'particle_self_contact_v58':True}
    network=MixedSolver(config).to(physical_device).eval();network.load_state_dict(stored['model'])
    if args.neural_graphs:enable_attention_replay(network)
    from wp_vbd.neural_precision import NeuralPrecision
    precision=NeuralPrecision(network.protected_response,args.neural_precision,args.device)
    bridge=None
    if args.physics_device:
        from wp_vbd.neural_device_bridge import NeuralDeviceBridge
        bridge=NeuralDeviceBridge(network.protected_response,args.device)
    viewer=newton.viewer.ViewerNull(num_frames=args.frames)
    example,configurations,_=make_example('cloth.example_cloth_twist',reference=False,viewer=viewer,preserve_defaults=True)
    assert len(configurations)==1
    preview_asset=None
    if args.resolution is not None:
        from wp_vbd.cloth_twist_preview import resize_example
        preview_asset=resize_example(example,args.resolution,wp,newton)
    original_dt=example.sim_dt
    if args.simulation_substeps is not None:
        example.sim_substeps=args.simulation_substeps;example.sim_dt=example.frame_dt/example.sim_substeps
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No full VBD during model recording')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No full VBD step during recording')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    scene=export_model(example.model,configurations[0][1],'cloth.example_cloth_twist',newton,example.sim_dt,physical_device,
        motion_budget=args.self_motion_budget,full_surface=authored_full_surface(example),broad_phase='kdtree',max_rows=1000000)
    solver=SelfContactExampleSolver(network,scene,example.sim_dt,wp,newton,example.model,example.state_0,learned=True)
    original_step=solver.step
    @functools.wraps(original_step)
    def physical_step(*a,**kw):
        precision.verify_physical_boundary();value=original_step(*a,**kw);precision.verify_physical_boundary();return value
    solver.step=physical_step
    example.solver=solver;neural={'calls':0,'seconds':0.};query={'calls':0,'seconds':0.};neural_begin=[]
    def sync():
        if args.device.startswith('cuda'):torch.cuda.synchronize()
    def before(*unused):
        if args.profile:sync();neural_begin.append(time.perf_counter())
    def after(*unused):
        neural['calls']+=1
        if args.profile:sync();neural['seconds']+=time.perf_counter()-neural_begin.pop()
    network.protected_response.register_forward_pre_hook(before);network.protected_response.register_forward_hook(after)
    original_query=solver.oracle.query
    def measured_query(*a,**kw):
        began_query=time.perf_counter();result=original_query(*a,**kw);query['calls']+=1
        if args.profile:sync()
        query['seconds']+=time.perf_counter()-began_query;return result
    solver.oracle.query=measured_query
    positions=np.lib.format.open_memmap(args.output/'particle_position.npy',mode='w+',dtype=np.float32,
        shape=(args.frames+1,example.model.particle_count,3))
    positions[0]=example.state_0.particle_q.numpy();positions.flush()
    np.savez_compressed(args.output/'static.npz',rest=example.model.particle_q.numpy(),faces=example.faces,
        pinned=scene.fixed_particle_ids.cpu().numpy())
    began=time.perf_counter();frames=0;failure=None;timings=[]
    result={'status':'RECORDING_INDEPENDENT_MODEL_STATES','demo':'cloth.example_cloth_twist','requested_frames':args.frames,
        'frames':0,'physical_seconds':0.,'physical_dt':example.sim_dt,'physical_substeps_per_frame':example.sim_substeps,
        'frame_dt':example.frame_dt,'source_fps':example.fps,'device':args.device,'physical_device':physical_device,'checkpoint_step':stored['step'],
        'original_physical_dt':original_dt,'explicit_numerical_preview':original_dt!=example.sim_dt,
        'preview_asset':preview_asset,'explicit_geometry_preview':preview_asset is not None,
        'rotation_angular_velocity_rad_s':example.rot_angular_velocity,'rotation_end_seconds':example.rot_end_time,
        'self_motion_budget_m':args.self_motion_budget,
        'checkpoint_sha256':digest(args.checkpoint),'effective_model_configuration':config,'failure':None,
        'teacher_trajectory_reads':0,'new_optimizer_updates':0,'duty_cycle':args.duty_cycle,
        'source_git_commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual independent shared-model dynamics; original asset, controls and four-round physical budget. Original/actual h and any explicit numerical preview are recorded separately. No rendering during simulation. Later recorded-state video is offline visualization, not realtime inference or a default-h quality certificate.'}
    def persist():
        result.update(frames=frames,physical_substeps=solver.steps,physical_seconds=frames*example.frame_dt,
            accepted_physical_seconds=solver.steps*example.sim_dt,
            wall_seconds=time.perf_counter()-began,neural_response=neural,geometry_query=query,
            collision_queries=solver.oracle.queries,full_vbd_prediction_calls=calls,
            gpu_resource_budget=budget.report(),neural_graph_replay=attention_replay_report(network),neural_precision=precision.report())
        if bridge is not None:result['neural_device_bridge']=bridge.report()
        temporary=args.output/'recording.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(args.output/'recording.json')
    def save_state():
        source={}
        for index,native in enumerate((example.state_0,example.state_1)):
            for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                value=getattr(native,name,None)
                if value is not None:source[f'{index}_{name}']=wp.to_torch(value).detach().cpu().clone()
        saved={'frames':frames,'physical_substeps':solver.steps,'frame_dt':example.frame_dt,'physical_dt':example.sim_dt,
            'sim_time':example.sim_time,'controller_time':wp.to_torch(example.t).detach().cpu().clone(),'native':source,
            'history':{k:v.detach().cpu().clone() for k,v in solver.history.items()},
            'checkpoint_sha256':result['checkpoint_sha256'],'script_sha256':result['script_sha256'],
            'module_sha256':result['module_sha256'],'effective_model_configuration':config,'preview_asset':preview_asset,
            'self_motion_budget_m':args.self_motion_budget,'static_sha256':digest(args.output/'static.npz'),
            'scope':'Own independent model accepted state at a complete video-frame boundary, including both native buffers and causal history. No teacher state or model weights included.'}
        target=args.output/f'state_frame_{frames:06d}.pt';temporary=target.with_suffix('.tmp')
        torch.save(saved,temporary);temporary.replace(target)
    persist()
    try:
        while frames<args.frames:
            start=time.perf_counter();example.step();sync();timings.append(time.perf_counter()-start)
            frames+=1;positions[frames]=example.state_0.particle_q.numpy();positions.flush();budget.observe()
            persist();print(json.dumps({'frames':frames,'physical_seconds':result['physical_seconds'],'frame_compute_seconds':timings[-1],'wall_seconds':result['wall_seconds']}),flush=True)
            if args.state_interval and frames%args.state_interval==0:save_state()
            if args.device.startswith('cuda'):
                remaining=(time.perf_counter()-start)*(1/args.duty_cycle-1)
                while remaining>0:delay=min(.25,remaining);time.sleep(delay);remaining-=delay
    except (RuntimeError,ValueError,AssertionError) as error:failure=repr(error)
    finally:
        viewer.close();precision.close()
        if bridge is not None:bridge.close()
    unchanged=all(torch.equal(v,network.state_dict()[k].detach().cpu()) for k,v in stored['model'].items())
    assert unchanged and calls=={'construct':0,'step':0}
    result.update(status='MODEL_RECORDING_COMPLETE' if frames==args.frames and failure is None else 'MODEL_RECORDING_INCOMPLETE',
        failure=failure,all_model_tensor_values_unchanged=unchanged,frame_compute_seconds=timings,
        static_sha256=digest(args.output/'static.npz'))
    if failure and solver.last_diagnostic is not None:
        def serial(value):
            if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
            if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [serial(v) for v in value]
            return value
        diagnostic_path=args.output/'terminal_solver_diagnostic.json'
        diagnostic_path.write_text(json.dumps(serial(solver.last_diagnostic),indent=2)+'\n')
        result['terminal_solver_diagnostic']=str(diagnostic_path)
    persist();print(json.dumps({k:result[k] for k in ['status','frames','physical_seconds','failure','wall_seconds']},indent=2),flush=True)
    if failure or frames!=args.frames:raise SystemExit(1)


if __name__=='__main__':main()

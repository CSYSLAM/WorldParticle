"""Replay own accepted cloth state and inspect a rejected boundary path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def certify(reference,candidate,kind,depth):
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge,path_feasible
    compute=vertex_face if kind==9 else edge_edge
    geometry=compute(reference);good=path_feasible(geometry,candidate)
    pending=__import__('torch').where(~good)[0]
    if not depth or not len(pending):return good
    a=reference[pending];b=candidate[pending];middle=(a+b)/2
    # Reject an uncertified endpoint or midpoint; subdivision never accepts
    # an interval unless the existing whole-feature certificate proves it.
    valid=(compute(b).separation_lower_bound>0)&(compute(middle).separation_lower_bound>0)
    selected=__import__('torch').where(valid)[0]
    if not len(selected):return good
    a=a[selected];b=b[selected];middle=middle[selected]
    left=certify(a,middle,kind,depth-1)
    indices=__import__('torch').where(left)[0]
    if len(indices):
        right=certify(middle[indices],b[indices],kind,depth-1)
        good[pending[selected[indices]]]=right
    return good


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--recording',type=Path,required=True);p.add_argument('--worker',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    sys.path[:0]=[str(args.worker/'src'),'/home/oem/code/engine/newton']
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cloth_twist_preview import resize_example
    from wp_vbd.self_contact_scene import export_model,authored_full_surface
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.self_contact_geometry import path_feasible,vertex_face,edge_edge
    from wp_vbd.neural_precision import NeuralPrecision
    from wp_vbd.neural_cuda_graph import enable_attention_replay
    ownership=claim_cuda('cuda:0',ROOT);budget=GpuBudget('cuda:0',12)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    state=torch.load(args.state,weights_only=True,map_location='cpu')
    checkpoint=ROOT/'checkpoints/shared_normal_648_v220/shared_strict.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==state['checkpoint_sha256']
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver(state['effective_model_configuration']).cuda().eval();network.load_state_dict(stored['model'])
    enable_attention_replay(network);precision=NeuralPrecision(network.protected_response,'bf16','cuda:0')
    viewer=newton.viewer.ViewerNull(num_frames=660)
    example,configurations,_=make_example('cloth.example_cloth_twist',reference=False,viewer=viewer,preserve_defaults=True)
    assert resize_example(example,state['preview_asset']['resolution'],wp,newton)==state['preview_asset']
    example.sim_dt=state['physical_dt'];example.sim_substeps=round(example.frame_dt/example.sim_dt)
    def forbidden(*unused,**kwargs):raise AssertionError('No full VBD in own-state replay')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    parent_report=json.loads((args.recording/'recording.json').read_text())
    scene=export_model(example.model,configurations[0][1],'cloth.example_cloth_twist',newton,example.sim_dt,'cuda:0',
        motion_budget=state['self_motion_budget_m'],full_surface=authored_full_surface(example),broad_phase='kdtree',max_rows=1000000,
        path_subdivision_depth=parent_report.get('self_path_subdivision_depth',0))
    solver=SelfContactExampleSolver(network,scene,example.sim_dt,wp,newton,example.model,example.state_0,learned=True)
    example.solver=solver
    for i,native in enumerate((example.state_0,example.state_1)):
        for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
            if f'{i}_{name}' in state['native']:wp.to_torch(getattr(native,name)).copy_(state['native'][f'{i}_{name}'])
    solver.history={k:v.cuda() for k,v in state['history'].items()};solver.steps=state['physical_substeps']
    example.sim_time=state['sim_time'];wp.to_torch(example.t).copy_(state['controller_time'])
    original=solver.oracle.snapshot;captured={};features=[]
    def inspect_path(current):
        try:return original(current)
        except ValueError as error:
            reference=solver.oracle.material_reference(current);snapshot=solver.oracle.self_query.snapshot(reference)
            end=current.x[0,:len(reference)]
            captured.update(error=repr(error),maximum_imposed_particle_travel=float((end-reference).norm(dim=-1).max()),
                motion_budget=solver.oracle.motion_budget,per_kind=[])
            for kind,ids,geometry in zip((9,10),snapshot.owners,snapshot.geometry):
                bad=~path_feasible(geometry,end[ids]);selected=ids[bad]
                a=reference[selected].cpu();b=end[selected].cpu()
                row={'kind':kind,'failed_fixed_plane_rows':len(selected),'certified_by_subdivision_depth8':int(certify(a,b,kind,8).sum()),
                    'certified_by_subdivision_depth16':int(certify(a,b,kind,16).sum())}
                captured['per_kind'].append(row);features.append({'kind':kind,'owners':selected.cpu(),'reference':a,'candidate':b})
            raise
    solver.oracle.snapshot=inspect_path
    old=np.load(args.recording/'particle_position.npy',mmap_mode='r');old_report=json.loads((args.recording/'recording.json').read_text())
    comparisons=[];failure=None
    try:
        for frame in range(state['frames']+1,661):
            example.step();torch.cuda.synchronize();budget.observe()
            if frame<=old_report['frames']:
                delta=float(np.abs(example.state_0.particle_q.numpy()-old[frame]).max());comparisons.append({'frame':frame,'maximum_position_difference_m':delta})
            print('replayed_frame',frame,flush=True)
    except (ValueError,RuntimeError,AssertionError) as error:failure=repr(error)
    finally:viewer.close();precision.close()
    unchanged=all(torch.equal(v,network.state_dict()[k].cpu()) for k,v in stored['model'].items())
    assert unchanged
    torch.save(features,args.report.with_suffix('.pt'))
    result={'status':'OWN_ACCEPTED_STATE_BOUNDARY_REJECTION_DIAGNOSED','source_state':str(args.state),
        'starting_frame':state['frames'],'last_accepted_substep':solver.steps,'failure':failure,'boundary_path':captured,
        'replayed_prefix_comparisons':comparisons,'all_model_weights_unchanged':unchanged,'gpu_resource_budget':budget.report(),
        'full_vbd_calls':0,'teacher_state_reads':0,'scope':'Replay starts from this model own saved accepted state, not a teacher. Subdivision uses only the existing sufficient separating-plane/path bound on every subinterval; diagnosis does not advance or certify an unaccepted pose.'}
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Compare validation's native stepper with an immutable real demo prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['WP_VBD_NEWTON_ROOT']=str(ROOT/'.local/newton_pinned_25298')
os.environ['WP_VBD_STATE_RESIDENCY']='native'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','reference','recording','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--deterministic-algorithms',action=argparse.BooleanOptionalAction,default=None)
    a=p.parse_args()
    if a.steps<3 or a.steps%3:p.error('Use a positive whole display-frame prefix')
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    recorded=json.loads((a.recording/'run.json').read_text())
    if a.deterministic_algorithms is not None:
        deterministic=a.deterministic_algorithms
        arithmetic_provenance='CLI override'
    elif 'deterministic_algorithms' in recorded:
        deterministic=recorded['deterministic_algorithms']
        arithmetic_provenance='recorded setting'
    else:
        snapshot=a.recording/'implementation_snapshot/scripts/run_franka_cloth_corner.py'
        if not snapshot.exists() or 'torch.use_deterministic_algorithms(True)' not in snapshot.read_text():
            raise ValueError('Missing arithmetic contract; pass an explicit algorithm flag')
        deterministic=True
        arithmetic_provenance='explicit True in snapshotted legacy runner'
    torch.use_deterministic_algorithms(deterministic)
    with a.checkpoint.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    if sha!=recorded['checkpoint_sha256']:raise ValueError('Compare the exact immutable demo checkpoint')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(configure(saved['model_config'],'assembly')).to(a.device).eval()
    model.load_state_dict(saved['model'],strict=True)
    model.requires_grad_(False)
    forbidden=dict(vbd=0,featherstone=0)
    for cls,name in ((newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')):
        def forbid(*args,_name=name,**kwargs):
            forbidden[_name]+=1
            raise AssertionError('Native dynamics forbidden')
        cls.__init__=forbid
        cls.step=forbid
    environment=ClothReferenceWindow(a.reference,model,wp,newton,a.device,
        persistent_self_sides=recorded['persistent_self_contact_sides'])
    with np.load(a.recording/'trajectory.npz') as tape:
        expected={k:tape[k].copy() for k in ('particle_position','particle_velocity','body_pose','body_velocity','motor_target')}
    calls=[0]
    hook=model.protected_response.hierarchy.register_forward_hook(lambda *args:calls.__setitem__(0,calls[0]+1))
    rows=[]
    maxima=dict(particle_position=0.,particle_velocity=0.,body_pose=0.,body_velocity=0.)
    try:
        environment.reset(0)
        assert np.array_equal(environment.arrays['particle_position'][0],expected['particle_position'][0])
        for i in range(a.steps):
            environment.inference_step()
            if (i+1)%3==0:
                frame=(i+1)//3
                assert np.array_equal(environment.arrays['motor_target'][i+1],expected['motor_target'][frame])
                row=dict(step=i+1,frame=frame)
                for key,attr in (('particle_position','particle_q'),('particle_velocity','particle_qd'),
                                 ('body_pose','body_q'),('body_velocity','body_qd')):
                    current=wp.to_torch(getattr(environment.e.state_0,attr)).cpu().numpy()
                    delta=float(abs(current.astype(np.float64)-expected[key][frame]).max())
                    maxima[key]=max(maxima[key],delta)
                    row[key]=delta
                rows.append(row)
            if (i+1)%90==0:print('PARITY',i+1,maxima,flush=True)
        environment.assert_reference_unchanged()
    finally:hook.remove()
    # Engineering tolerance for independent geometry/FP32 paths, not a
    # licence to refit a failing test or claim full-trajectory equivalence.
    passed=(maxima['particle_position']<=3e-6 and maxima['particle_velocity']<=1e-3
            and maxima['body_pose']<=3e-6 and maxima['body_velocity']<=1e-3)
    report=dict(status='PASS' if passed else 'FAIL',checkpoint_sha256=sha,
        deterministic_algorithms=deterministic,
        arithmetic_provenance=arithmetic_provenance,
        requested_intervals=a.steps,accepted_substeps=environment.runtime.steps,
        encoder_calls=calls[0],native_calls=forbidden,maximum_differences=maxima,samples=rows,
        scope='Exact saved demo prefix versus validation with authored controls; no training or teacher state replacement. Not full-task qualification.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()

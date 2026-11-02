"""Replay one autonomous failure with activation or remaining-motion scaling."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--provenance',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--motion-ray-step',action='store_true',help='Compare remaining-motion scaling on the recorded activation-policy failure')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    provenance=json.loads(args.provenance.read_text())
    assert provenance['snapshot_sha256']==sha(args.snapshot) and provenance['checkpoint_sha256']==sha(args.checkpoint)
    assert provenance['replayed_failure_string_exact'] and provenance['accepted_steps']>0
    if not args.motion_ray_step:assert provenance['accepted_steps']==1457
    count=provenance['accepted_steps']
    baseline=json.loads(Path(provenance['baseline']).read_text())
    assert sha(Path(provenance['baseline']))==provenance['baseline_sha256']
    assert baseline['demo']=='cable.example_cable_cross_slide_table'
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rod_joint_runtime import RodJointExampleSolver
    from wp_vbd.rigid_contact_memory import authored_policy
    from wp_vbd import rigid_contact_solver as stepper
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__;vbd_calls={'construct':0,'step':0}
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):vbd_calls['construct']+=1;raise AssertionError('Full VBD forbidden')
    def forbidden_step(*unused,**kwargs):vbd_calls['step']+=1;raise AssertionError('Full VBD forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    with np.load(args.snapshot,allow_pickle=False) as saved:values={name:saved[name].copy() for name in saved.files}
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    cases=[];warm=[];choose_original=stepper.choose
    for enabled in (False,True):
        example,solvers,_=make_example('cable.example_cable_cross_slide_table',reference=False,preserve_defaults=True)
        asset=example.model;dt=example.sim_dt
        scene=export_model(asset,solvers[0][1],'cable.example_cable_cross_slide_table',newton,dt,'cpu',contact_policy=authored_policy(example))
        config={**stored['config']['model'],**baseline['runtime_model_config_overrides']}
        config['contact_motion_ray_step' if args.motion_ray_step else 'contact_activation_ray_step']=enabled
        network=MixedSolver(config).eval();network.load_state_dict(stored['model'])
        for name,key in [('body_q','native_body_pose'),('body_qd','native_body_velocity'),('body_f','native_body_force')]:
            getattr(example.state_0,name).assign(values[key])
        control=asset.control(clone_variables=True)
        for name in ('joint_target_q','joint_target_qd','joint_f'):getattr(control,name).assign(values['control__'+name])
        solver=RodJointExampleSolver(network,scene,example.state_0,dt,wp,newton,asset)
        history={name.removeprefix('history__'):torch.as_tensor(value.copy()) for name,value in values.items() if name.startswith('history__')}
        solver.history={**history,'rod_native_v':torch.as_tensor(values['v'].copy()),'rod_native_omega':torch.as_tensor(values['omega'].copy())}
        solver.steps=count;solver.refresh(control)
        assert solver.oracle.motion_budget==baseline['surface_motion_budget_m']
        current=solver.read(example.state_0)
        assert all(np.array_equal(getattr(current,name).numpy(),values[name]) for name in ('x','q','v','omega')),'Restored physical input differs'
        before={k:v.clone() for k,v in solver.history.items()};out_before=example.state_1.body_q.numpy().copy()
        calls=[]
        def observe(*positional,**keywords):
            result=choose_original(*positional,**keywords)
            calls.append({'x':result[0].x.detach().clone(),'q':result[0].q.detach().clone(),
                          'selected':result[1].detach().clone(),'used':result[2].detach().clone()})
            return result
        stepper.choose=observe;failure=None
        try:solver.step(example.state_0,example.state_1,control,example.contacts,dt)
        except (ValueError,RuntimeError) as error:failure=str(error)
        finally:stepper.choose=choose_original
        warm.append(calls[0] if calls else None)
        accepted=failure is None
        record={'activation_policy_enabled':bool(config.get('contact_activation_ray_step',False)),
            'motion_policy_enabled':bool(config.get('contact_motion_ray_step',False)),
            'accepted':accepted,'failure':failure,'choose_calls':len(calls),
            'physical_steps_after':solver.steps,'collision_queries':solver.oracle.queries,
            'iteration_count':len(solver.last_diagnostic['iterations']) if solver.last_diagnostic else None,
            'contact_activation_ray_scales':solver.last_diagnostic.get('contact_activation_ray_scales') if solver.last_diagnostic else None,
            'contact_motion_ray_scales':solver.last_diagnostic.get('contact_motion_ray_scales') if solver.last_diagnostic else None}
        if accepted:
            assert solver.steps==count+1 and solver.oracle.queries==1
            assert len(calls)==5 and len(solver.last_diagnostic['iterations'])==config['unroll']==4
            assert config['line_search']==stored['config']['model']['line_search']
            assert torch.equal(solver.history['contact_query_generation'],before['contact_query_generation']+1)
            pins=scene.prescribed_ids.numpy();assert np.array_equal(example.state_1.body_q.numpy()[pins],values['native_body_pose'][pins])
            record['history_committed_once']=True;record['prescribed_pose_output_bitexact']=True
        else:
            assert solver.steps==count and all(torch.equal(v,solver.history[k]) for k,v in before.items())
            assert np.array_equal(example.state_1.body_q.numpy(),out_before)
            record['rejected_history_and_output_unchanged']=True
        cases.append(record)
    assert cases[0]['failure']==provenance['failure'],'Disabled policy must reproduce the original failure exactly'
    warm_exact=warm[0] is not None and warm[1] is not None and all(torch.equal(warm[0][k],warm[1][k]) for k in ('x','q','selected','used'))
    passed=not cases[0]['accepted'] and cases[1]['accepted'] and warm_exact and vbd_calls=={'construct':0,'step':0}
    status=('SLIDE_FAILED_NATIVE_STEP_MOTION_POLICY_PASS' if args.motion_ray_step else 'SLIDE_FAILED_NATIVE_STEP_ACTIVATION_POLICY_PASS') if passed else 'SLIDE_ACTIVATION_OR_MOTION_INTEGRATION_FAILED'
    report={'status':status,'tested_physical_substep':count,'remaining_motion_policy_comparison':args.motion_ray_step,
        'cases':cases,'warm_predictor_state_selection_and_feedback_bitexact':warm_exact,
        'snapshot_sha256':sha(args.snapshot),'provenance_sha256':sha(args.provenance),'checkpoint_sha256':sha(args.checkpoint),
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_calls':vbd_calls,'teacher_trajectory_reads':0,
        'script_sha256':sha(Path(__file__)),'module_sha256':{p.name:sha(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':f'One reconstructed autonomous{count} failure input on the current implementation, unchanged648 checkpoint and original4 correction rounds/5 alphas/guards. Full native duration, backward/lifecycle, CUDA and development regressions remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','module_sha256')},indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()

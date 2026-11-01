"""Replay the actual autonomous bundle stall with an explicit retention policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cuda:0')
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import rigid_contact_solver as solver_module,joint_history as memory,math3d as so3
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    path=ROOT/'reports/shared_rod_memory_v54/bundle_360_cuda.json';failed=json.loads(path.read_text())
    assert failed['status']=='MODEL_FAILED' and failed['physical_substeps']==602
    checkpoint=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==failed['checkpoint_sha256']
    with np.load(path.with_suffix('.npz')) as data:
        saved={'body_q':data['body_pose'][-1].copy(),'body_qd':data['body_velocity'][-1].copy()}
        history={key.removeprefix('final_history__'):torch.as_tensor(data[key].copy(),device=a.device) for key in data.files if key.startswith('final_history__')}
    example,configs,_=make_example('cable.example_cable_bundle_hysteresis',reference=False,preserve_defaults=True);asset=example.model
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden during native stall replay')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    stored=torch.load(checkpoint,weights_only=True,map_location=a.device)
    configuration={**stored['config']['model'],'native_contact_motion_budget':.02}
    model=MixedSolver(configuration).to(a.device).eval();model.load_state_dict(stored['model'])
    for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    def native():
        value=asset.state()
        for key,array in saved.items():getattr(value,key).assign(array)
        value.clear_forces();return value
    def snapshot(value):return {key:getattr(value,key).numpy().copy() for key in ('body_q','body_qd','body_f')}
    def runtime(current,retain):
        model.config['rod_retain_accepted_primal_iterate']=retain
        scene=export_model(asset,configs[0][1],'cable.example_cable_bundle_hysteresis',newton,example.sim_dt,a.device)
        result=RodContactExampleSolver(model,scene,current,example.sim_dt,wp,newton,asset)
        result.history={key:value.clone() for key,value in history.items()};result.steps=602;return result
    records=[];first_regular=[];commits=0;original_choose=solver_module.choose;original_commit=memory.commit_dahl
    def trace(*args,**kwargs):
        result=original_choose(*args,**kwargs)
        if len(records)==1:first_regular.append((result[0].x.clone(),result[0].q.clone()))
        records.append(int(result[1].sum()));return result
    def commit(*args,**kwargs):
        nonlocal commits
        commits+=1;return original_commit(*args,**kwargs)
    memory.commit_dahl=commit;solver_module.choose=trace
    try:
        incoming=native();output=asset.state();strict=runtime(incoming,False);before=snapshot(output)
        try:strict.step(incoming,output,example.control,None,example.sim_dt)
        except RuntimeError:pass
        else:raise AssertionError('The recorded strict bundle rejection was not reproduced on '+a.device)
        assert records[1:]==[285,5,5,5] and commits==0
        assert all(np.array_equal(value,snapshot(output)[key]) for key,value in before.items())
        assert all(torch.equal(value,strict.history[key]) for key,value in history.items()) and strict.steps==602
        strict_counts=records.copy();records.clear();first_regular.clear()
        retained=runtime(incoming,True);retained.step(incoming,output,example.control,None,example.sim_dt)
        assert commits==1 and retained.steps==603 and records[1:]==[285,5,5,5]
        accepted=retained.read(output)
        assert torch.equal(accepted.x,first_regular[0][0]) and torch.equal(accepted.q,first_regular[0][1])
        retained_count=int(retained.last_diagnostic['retained_accepted_iterate_entities'].sum());assert retained_count==280
        result_snapshot=snapshot(output);result_history={key:value.clone() for key,value in retained.history.items()}
        assert float(result_history['rod_stress'].abs().max())>0
        records.clear();first_regular.clear();again=runtime(native(),True);other=asset.state();again.step(native(),other,example.control,None,example.sim_dt)
        assert all(np.array_equal(value,snapshot(other)[key]) for key,value in result_snapshot.items())
        assert all(torch.equal(value,again.history[key]) for key,value in result_history.items())
        for mode in ('all_regular_iterates_stalled','invalid_predictor_motion'):
            current=native();bad=runtime(current,True);out=asset.state()
            if mode=='all_regular_iterates_stalled':
                def stalled(scene,current,*args,**kwargs):return current,(~scene.movable)[None],torch.zeros_like(current.x[...,0])
                solver_module.choose=stalled
            else:solver_module.choose=trace;wp.to_torch(current.body_f)[0,0]=1e12
            before_in=snapshot(current);before_out=snapshot(out);before_commits=commits
            try:bad.step(current,out,example.control,None,example.sim_dt)
            except (ValueError,RuntimeError):pass
            else:raise AssertionError('Invalid rod retention accepted: '+mode)
            assert commits==before_commits and bad.steps==602 and not bad.geometry_removal_event_steps
            assert all(torch.equal(value,bad.history[key]) for key,value in history.items())
            assert all(np.array_equal(value,snapshot(current)[key]) for key,value in before_in.items())
            assert all(np.array_equal(value,snapshot(out)[key]) for key,value in before_out.items())
        solver_module.choose=trace;records.clear();first_regular.clear()
        functional=runtime(native(),True);current=functional.read(native());scene=functional.scene
        scene.geometry_oracle=functional.oracle;scene.candidates=functional.oracle.query(current)
        predicted,diagnostic=model(scene,current,example.sim_dt)
        assert bool(diagnostic['accepted'].all())
        angle=so3.log(so3.multiply(predicted.q,so3.conjugate(current.q)))
        objective=(predicted.x-current.x).square().sum()+scene.length**2*angle.square().sum()
        objective.backward();gradient=torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None])
        assert bool(torch.isfinite(gradient).all()) and float(gradient.norm())>0
    finally:solver_module.choose=original_choose;memory.commit_dahl=original_commit
    report={'status':'PASS','device':a.device,'checkpoint_sha256':failed['checkpoint_sha256'],'replayed_accepted_input_step':602,
            'strict_regular_selection_counts':strict_counts[1:],'retained_entities':retained_count,'accepted_native_step':603,
            'retained_pose_equals_first_accepted_regular_iterate_bitexact':True,'repeated_same_state_and_history_bitexact':True,
            'Dahl_commit_once_per_accepted_native_step':True,'maximum_committed_Dahl_stress':float(result_history['rod_stress'].abs().max()),
            'wholly_stalled_and_invalid_motion_preserve_input_output_history_clock_and_event_log':True,
            'functional_backward_shared_head_gradient_norm':float(gradient.norm()),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Exact saved autonomous GPU step reproduction and explicit rod late-stall retention within the same four regular rounds/five scales. All finite/H/geometry/motion guards remain. No complete bundle behavior, release restart or realtime claim.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

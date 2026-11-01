"""Verify bounded-budget retention without accepting an entirely stalled step."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu');p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_contact_data import load_reference,apply_pin_input,query
    from wp_vbd import rigid_contact_solver as solver,mixed_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    data=ROOT/'.local/mixed_bag_v36/soft_rigid_mix_authored.npz'
    episodes=[load_reference(data,wp,newton,a.device) for _ in range(3)]
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in iterate-retention verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=ROOT/'checkpoints/shared_rod_branch_v43/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location=a.device)
    configuration={**stored['config']['model'],'retain_accepted_primal_iterate':True}
    model=MixedSolver(configuration).to(a.device).train();model.load_state_dict(stored['model'])
    for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    original_choose=solver.choose;trace=[]
    def observe(*args,**kwargs):
        result=original_choose(*args,**kwargs)
        trace.append((result[0].x.detach().clone(),result[0].q.detach().clone(),result[1].detach().clone()))
        return result
    scene,states=episodes[0];current=select(states,slice(155,156));objective=current.x.new_zeros(());steps=[]
    solver.choose=observe
    try:
        for index in (155,156):
            current=apply_pin_input(scene,current,states,index);query(scene,current,wp);trace.clear();start=current
            current,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
            assert bool(d['accepted'].all()) and len(trace)==1+configuration['unroll']
            assert bool(physics.valid_state(scene,current).all()) and bool(scene.geometry_oracle.motion(start,current)[0].all())
            retained=d['retained_accepted_iterate_entities'][0]
            if bool(retained.any()):
                assert bool(trace[-2][2][:,retained].all())
                assert torch.equal(current.x[:,retained],trace[-2][0][:,retained])
                assert torch.equal(current.q[:,retained],trace[-2][1][:,retained])
            steps.append({'index':index,'retained_entities':int(retained.sum()),'maximum_displacement_m':float((current.x-start.x).norm(dim=-1).max()),
                          'regular_iteration_selected_counts':[int(v[2].sum()) for v in trace[1:]],'endpoint_and_motion_budget_valid':True})
            objective=objective+loss(scene,current,select(states,slice(index+1,index+2)))/2
        assert steps[-1]['retained_entities']>0 and steps[-1]['maximum_displacement_m']>1e-6
        objective.backward();gradient=torch.cat([v.grad.flatten() for v in model.parameters() if v.requires_grad and v.grad is not None]).double()
        assert bool(torch.isfinite(gradient).all()) and float(gradient.norm())>0
    finally:solver.choose=original_choose
    def unchanged(output,start):
        assert all(torch.equal(getattr(output,k),getattr(start,k)) for k in ('x','q','v','omega'))
        assert all(torch.equal(output.history[k],v) for k,v in start.history.items())
    # Deliberately reject every regular and predictor proposal. The nonzero
    # residual in this actual asset must not be called a numerical root.
    scene,states=episodes[1];current=apply_pin_input(scene,select(states,slice(155,156)),states,155);query(scene,current,wp)
    def no_progress(scene,current,start,*unused,**kwargs):
        return current,(~scene.movable[None]).expand(len(current.x),-1),torch.zeros_like(current.x[...,0])
    solver.choose=no_progress
    try:
        output,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(155,156)))
        assert not bool(d['accepted'].any());unchanged(output,current)
    finally:solver.choose=original_choose
    # The initial predictor is outside the geometric motion budget. Earlier
    # selected candidates cannot override that physical-step rejection.
    scene,states=episodes[2];current=apply_pin_input(scene,select(states,slice(155,156)),states,155);query(scene,current,wp)
    inputs=external_inputs(states,slice(155,156));force=inputs.get('force',torch.zeros_like(current.x)).clone()
    force[:,torch.where(scene.movable)[0][0],0]+=1e8;inputs['force']=force
    output,d=model(scene,current,scene.metadata['dt'],**inputs)
    assert not bool(d['accepted'].any());unchanged(output,current)
    report={'status':'PASS','device':a.device,'steps':steps,'two_step_loss':float(objective.detach()),'shared_head_gradient_norm':float(gradient.norm()),
            'retained_points_equal_previously_selected_iterate':True,'entirely_stalled_nonroot_step_rejected':True,
            'invalid_motion_budget_step_rejected':True,'rejections_preserve_all_state_and_history':True,
            'regular_iterations':configuration['unroll'],'line_search_scales':configuration['line_search'],
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Actual rejected mixed training window. Retain only already accepted iterates within the unchanged fixed budget; complete tasks, selected optimization and realtime remain separate.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

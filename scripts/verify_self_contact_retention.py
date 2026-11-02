"""Verify a real rejected self window, its backward, and strict rollback."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle,SelfContactExampleSolver
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.self_contact_learning import configure_parameters,EMBEDDING,HEAD
    from wp_vbd import rigid_contact_solver as solver
    torch.set_num_threads(1);torch.manual_seed(67);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    data=ROOT/'.local/cloth_self_contact_v64/twist_authored.npz'
    checkpoint=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt'
    scene,states=load_reference(data,wp,newton)
    scene.metadata['self_contact_broad_phase']='kdtree'
    scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during retention checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    config={**stored['config']['model'],'self_retain_accepted_primal_iterate':True}
    model=MixedSolver(config).eval();model.load_state_dict(stored['model'])
    configure_parameters(model,typed_self=True)
    original_choose=solver.choose;records=[]
    def capture(*values,**options):
        result=original_choose(*values,**options)
        records.append((result[0].x.detach().clone(),result[0].q.detach().clone()))
        return result
    solver.choose=capture
    current=select(states,slice(2627,2628));objective=current.x.new_zeros(())
    hops=[];first_count=0
    try:
        for offset in range(2):
            index=2627+offset
            set_controls(scene,states,index)
            current=apply_pin_input(scene,current,states,index);query(scene,current,wp)
            before=current
            print(f'backward probe predict index={index} rows={len(scene.candidates.owners)}',flush=True)
            predicted,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
            assert bool(diagnostic['accepted'].all())
            assert all(value>0 for value in diagnostic['active_self_rows_by_kind'].values())
            if offset:
                # One warm proposal precedes the four regular proposals.
                selected_x,selected_q=records[first_count+1]
                assert torch.equal(predicted.x,selected_x) and torch.equal(predicted.q,selected_q)
                assert int(diagnostic['retained_accepted_iterate_entities'].sum())==int(scene.movable.sum())
                pins=scene.fixed_particle_ids
                assert torch.equal(predicted.history['pin_x_prev'],before.x[:,pins])
                assert torch.equal(predicted.v[:,pins],(before.x[:,pins]-before.history['pin_x_prev'])/scene.metadata['dt'])
                assert torch.equal(predicted.v[:,scene.movable],(predicted.x[:,scene.movable]-before.x[:,scene.movable])/scene.metadata['dt'])
            first_count=len(records) if not offset else first_count
            hops.append({'index':index,'active_self_rows_by_kind':diagnostic['active_self_rows_by_kind'],
                         'retained_mobile_entities':int(diagnostic['retained_accepted_iterate_entities'].sum())})
            objective=objective+loss(scene,predicted,select(states,slice(index+1,index+2)))/2
            current=predicted
        objective.backward()
        gradients={name:p.grad for name,p in model.named_parameters() if p.requires_grad and p.grad is not None}
        assert all(bool(torch.isfinite(value).all()) for value in gradients.values())
        head=sum(float(g.norm()) for name,g in gradients.items() if name.startswith(HEAD))
        typed={str(k):float(gradients[EMBEDDING][k].norm()) for k in (9,10)}
        assert head>1e-8 and all(value>0 for value in typed.values())
    finally:solver.choose=original_choose
    # Free the large real-window graph before independent failure injections.
    objective_value=float(objective.detach())
    del objective,current,predicted,before,states,scene,records,gradients
    model.zero_grad(set_to_none=True)
    import gc
    gc.collect()
    builder=newton.ModelBuilder()
    for position in ((0.,0.,.6),(.03,.02,.63)):
        builder.add_cloth_grid(pos=wp.vec3(*position),rot=wp.quat_identity(),vel=wp.vec3(0.,0.,0.),
            dim_x=2,dim_y=2,cell_x=.1,cell_y=.1,mass=.01,tri_ke=50.,tri_ka=50.,tri_kd=5.,
            edge_ke=10.,edge_kd=10.,fix_left=True)
    builder.add_ground_plane();builder.color();asset=builder.finalize(device='cpu')
    asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu=100.,2.,.5
    with __import__('numpy').load(data,allow_pickle=False) as archive:configuration=json.loads(str(archive['metadata']))['solver_configuration']
    configuration={**configuration,'particle_self_contact_margin':.05,'particle_self_contact_gap':.05}
    tiny=export_model(asset,configuration,None,newton,1/600,motion_budget=.01)
    native=asset.state();runtime=SelfContactExampleSolver(model,tiny,1/600,wp,newton,asset,native)
    start=runtime.read(native);tiny.geometry_oracle=runtime.oracle
    c=runtime.oracle.query(start);tiny.candidates=c;tiny.candidate_kind=c.relation_kind
    def reject_all(scene,current,*unused,**kwargs):
        return current,(~scene.movable)[None].expand(len(current.x),-1),torch.zeros_like(current.x[...,0])
    try:
        solver.choose=reject_all
        with torch.no_grad():rejected,diagnostic=model(tiny,start,1/600)
        assert not bool(diagnostic['accepted'].any())
        assert int(diagnostic['retained_accepted_iterate_entities'].sum())==0
        assert all(torch.equal(getattr(rejected,k),getattr(start,k)) for k in ('x','q','v','omega'))
        assert all(torch.equal(rejected.history[k],start.history[k]) for k in start.history)
    finally:solver.choose=original_choose
    force=torch.zeros_like(start.x);force[:,tiny.movable,0]=1e6
    with torch.no_grad():rejected,forecast_diagnostic=model(tiny,start,1/600,force=force)
    assert not bool(forecast_diagnostic['accepted'].any())
    assert all(torch.equal(getattr(rejected,k),getattr(start,k)) for k in ('x','q','v','omega'))
    assert all(torch.equal(rejected.history[k],start.history[k]) for k in start.history)
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in stored['model'].items())
    result={'status':'SELF_RETAINED_ITERATE_CPU_PASS','checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'exact_rejected_source_window_start':2627,
        'physical_steps':2,'physical_rounds_per_step':model.config['unroll'],'line_search_scales':model.config['line_search'],
        'hops':hops,'shared_head_gradient_norm_sum':head,'self_relation_embedding_gradient_norms':typed,
        'two_hop_loss':objective_value,'last_pose_equals_already_accepted_first_regular_iterate':True,
        'prescribed_history_and_velocity_committed_once':True,'all_regular_proposals_stalled_rejects_and_rolls_back':True,
        'out_of_envelope_forecast_rejects_and_rolls_back':True,'production_weights_bitexact':True,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'CPU actual failed source window and real backward, with independent negative failure injections. Fixed K/alphas and existing guards. No CUDA, selected training, full native task or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

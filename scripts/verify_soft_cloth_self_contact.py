"""Check real reciprocal cloth/tet loads in the shared self-contact path."""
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
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd import self_contact_system as physics
    from wp_vbd.self_contact_learning import configure_parameters,EMBEDDING,HEAD
    torch.set_num_threads(1);torch.manual_seed(66);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    _,configurations,_=make_example('multiphysics.example_softbody_dropping_to_cloth',reference=False,preserve_defaults=True)
    configuration={**configurations[0][1],'particle_self_contact_margin':.05,'particle_self_contact_gap':.02}
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during cross-type verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_cloth_grid(pos=wp.vec3(0.,0.,.6),rot=wp.quat_identity(),vel=wp.vec3(0.,0.,0.),
        dim_x=2,dim_y=2,cell_x=.1,cell_y=.1,mass=.001,tri_ke=300.,tri_ka=300.,tri_kd=.1,
        edge_ke=.03,edge_kd=.01,fix_left=True,particle_radius=.005)
    builder.add_soft_grid(pos=wp.vec3(.025,.025,.63),rot=wp.quat_identity(),vel=wp.vec3(0.,0.,0.),
        dim_x=1,dim_y=1,dim_z=1,cell_x=.04,cell_y=.04,cell_z=.04,density=50.,
        k_mu=100.,k_lambda=100.,k_damp=.1,particle_radius=.005)
    builder.color();asset=builder.finalize(device='cpu')
    asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu=100.,.1,.3
    checkpoint=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    configure_parameters(model,typed_self=True)
    dt=1/600;scene=export_model(asset,configuration,None,newton,dt,motion_budget=.01)
    native=asset.state();runtime=SelfContactExampleSolver(model,scene,dt,wp,newton,asset,native)
    current=runtime.read(native);initial=current
    assert all(bool(((scene.kind==kind)&scene.movable).any()) for kind in (0,1))
    scene.geometry_oracle=runtime.oracle
    candidates=runtime.oracle.query(current)
    scene.candidates=candidates;scene.candidate_kind=candidates.relation_kind
    context=physics.begin(scene,current,candidates,dt)
    rows=physics.rows(scene,current,current,context)['self_rows']
    residual=rows['residual'][...,:3]
    exchanged={str(k):(-residual[:,scene.kind==k].sum(1))[0] for k in (0,1)}
    assert all(float(value.norm())>1e-6 for value in exchanged.values())
    balance=float((exchanged['0']+exchanged['1']).abs().max());assert balance<1e-9
    hops=[]
    for hop in range(2):
        if hop:
            candidates=runtime.oracle.query(current)
            scene.candidates=candidates;scene.candidate_kind=candidates.relation_kind
        predicted,diagnostic=model(scene,current,dt)
        assert bool(diagnostic['accepted'].all()),diagnostic['iterations']
        assert all(value>0 for value in diagnostic['active_self_rows_by_kind'].values())
        assert diagnostic['active_soft_cloth_self_rows']>0
        assert torch.equal(predicted.x[:,~scene.movable],current.x[:,~scene.movable])
        hops.append({'accepted':True,'active_self_rows_by_kind':diagnostic['active_self_rows_by_kind'],
                     'active_soft_cloth_self_rows':diagnostic['active_soft_cloth_self_rows'],
                     'candidate_rows':diagnostic['self_candidate_rows_by_kind']})
        current=predicted
    objective=(current.x[:,scene.movable]-initial.x[:,scene.movable]).square().sum()/scene.length**2
    objective.backward()
    gradients={name:p.grad for name,p in model.named_parameters() if p.requires_grad and p.grad is not None}
    assert gradients and all(bool(torch.isfinite(value).all()) for value in gradients.values())
    typed={str(k):float(gradients[EMBEDDING][k].norm()) for k in (9,10)}
    head=sum(float(g.norm()) for name,g in gradients.items() if name.startswith(HEAD))
    assert head>0 and all(value>0 for value in typed.values())
    result={'status':'SOFT_CLOTH_RECIPROCAL_SYSTEM_PASS','device':'cpu',
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'material_particle_counts':{str(k):int((scene.kind==k).sum()) for k in (0,1)},
            'tet_count':len(scene.tets),'cloth_face_count':int(((scene.kind[scene.triangles]==1).all(-1)).sum()),
            'initial_self_force_by_material_N':{k:v.tolist() for k,v in exchanged.items()},
            'initial_self_force_balance_error_N':balance,'two_hop_results':hops,
            'shared_head_gradient_norm_sum':head,'self_relation_embedding_gradient_norms':typed,
            'fixed_dof_exact':True,'all_production_weights_unchanged':True,'new_optimizer_updates':0,
            'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Small physical cloth/tet coupling and real gradients through the same production checkpoint. This is not the complete official falling-softbody task, source-teacher convergence or selected training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

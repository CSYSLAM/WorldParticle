"""Verify v39 volume geometry, temporal targets and exact v38 migration."""
import argparse,json,sys,functools
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from wp_vbd.material_strain_features import volume_coordinates
    from wp_vbd.direct_objective import DirectObjective
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.manual_seed(39);d=torch.float64
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,.05]]],dtype=d,requires_grad=True)
    scene=NS(n=4,tets=torch.tensor([[0,1,2,3]]),tet_Dm=torch.eye(3,dtype=d)[None],
             structural_slices={'tets':(slice(0,1),torch.tensor([0]))})
    nodes,rows,direction=volume_coordinates(scene,x,1)
    j=torch.linalg.det((x[:,scene.tets][:,:,1:]-x[:,scene.tets][:,:,:1]).transpose(-1,-2)).sum()
    gradient=torch.autograd.grad(j,x)[0]
    expected=gradient/gradient.square().sum((-1,-2),keepdim=True).sqrt()*(.95/1.05)
    assert torch.allclose(direction,expected,atol=1e-14)
    assert direction.sum(1).abs().max()<1e-14 and torch.linalg.cross(x,direction).sum(1).abs().max()<1e-14
    flat=x.detach().clone();flat[...,2]=0
    assert volume_coordinates(scene,flat,1)[2].norm()>0 and torch.isfinite(volume_coordinates(scene,flat,1)[0]).all()
    rotation=so3.matrix(so3.normalize(torch.randn(4,dtype=d)))
    other=volume_coordinates(scene,x@rotation.T+.7,1)
    assert torch.allclose(nodes,other[0],atol=1e-13) and torch.allclose(rows,other[1],atol=1e-13)
    assert torch.allclose(direction@rotation.T,other[2],atol=1e-13)
    rest=x.detach().clone();rest[0,3,2]=1
    assert torch.count_nonzero(volume_coordinates(scene,rest,1)[2])==0
    assert all(torch.count_nonzero(t)==0 for t in volume_coordinates(NS(n=4),x,1))
    assert volume_coordinates(scene,x,1,deficit_floor=.15)[2].norm()>0
    healthy=x.detach().clone();healthy[0,3,2]=.4
    assert torch.count_nonzero(volume_coordinates(scene,healthy,1,deficit_floor=.15)[2])==0
    from wp_vbd.direct_response import DirectResponse
    positive=DirectResponse(material_strain=True,incremental_motion=True,seed_preconditioned=True,
        excitation_gated=True,volume_strain=True,positive_volume=True,volume_deficit_floor=.15)
    optimizer=torch.optim.SGD([positive.volume_gain],lr=.1)
    assert float(positive.volume_gain.detach())==0
    for sign in (-1.,1.,-1.):
        optimizer.zero_grad();amplitude=positive.volume_gain.clamp(0,1)*torch.tensor(.5)
        (sign*amplitude).backward();assert positive.volume_gain.grad.abs()>0
        optimizer.step();positive.project_parameters();assert 0<=positive.volume_gain<=1
    assert positive.volume_gain>0,'A projected zero gate must remain trainable'
    # Four semi-implicit native steps have a nonzero trapezoidal defect.
    q=torch.zeros(1,4,4,dtype=d);q[...,3]=1;zero=torch.zeros_like(x);h=.01
    previous=State(zero,q,zero,zero);endx=zero.clone();endx[...,2]=-.625*9.81*h*h
    endv=zero.clone();endv[...,2]=-9.81*h;target=State(endx,q,endv,zero)
    objective=NS(scene=NS(kind=torch.zeros(4,dtype=torch.long)),groups=[(torch.arange(4),torch.tensor(1.,dtype=d))])
    loss=lambda state,old:DirectObjective.temporal_consistency(objective,state,target,old,previous,h)
    assert float(loss(target,previous))==0
    shifted=endx.clone().requires_grad_();perturbed=State(shifted+torch.tensor([0.,0.,.001],dtype=d),q,endv,zero)
    value=loss(perturbed,previous);value.backward();assert value>0 and torch.isfinite(shifted.grad).all() and shifted.grad.norm()>0
    boost=torch.tensor([.3,-.2,.1],dtype=d);boosted_old=State(zero,q,zero+boost,zero)
    boosted_end=State(endx+boost*h,q,endv+boost,zero)
    assert abs(float(DirectObjective.temporal_consistency(objective,boosted_end,target,boosted_old,previous,h)))<1e-20
    surface=NS(scene=NS(kind=torch.ones(4,dtype=torch.long),mass=torch.ones(4,dtype=d)),groups=objective.groups)
    sequence=[previous,State(endx,q,endv,zero),State(endx*2,q,endv,zero)]
    assert DirectObjective.surface_curvature(surface,sequence,sequence,(h,h))==0
    disturbed=endx.clone();disturbed[0,0,2]+=.001;disturbed.requires_grad_()
    own=[previous,State(disturbed,q,endv,zero),sequence[-1]]
    curve=DirectObjective.surface_curvature(surface,own,sequence,(h,h));curve.backward()
    assert curve>0 and torch.isfinite(disturbed.grad).all() and disturbed.grad.norm()>0
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import warp as wp,newton
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):raise AssertionError('No native dynamics in migration tests')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=functools.wraps(cls.__init__)(lambda *args,**kwargs:forbid());cls.step=forbid
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.multirate_data import load_reference,advance
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.mixed_experiment import select
    parent=torch.load(a.parent,map_location='cpu',weights_only=True);saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    old=MixedSolver(parent['model_config']).eval();old.load_state_dict(parent['model'],strict=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    cases=[]
    for row in json.loads(a.manifest.read_text())['scenes']:
        if row['loader']!='robot_regression':continue
        sc,states=load_reference(row,wp,newton,'cpu');index=215 if 'piper' in row['dataset_id'] else 120
        state=select(states,slice(index,index+1));actions=inputs_for_span(states,index,1,durations=[1/60])
        if model.direct_response.surface_time and 'piper' in row['dataset_id']:
            with torch.no_grad():
                for head in (model.direct_response.surface_position,model.direct_response.surface_velocity):
                    head[-1].weight.normal_(0,.1);head[-1].bias.fill_(.3)
        with torch.no_grad():
            baseline,info=advance(old,row,sc,state.clone(),actions,1/60,wp)
            result,other=advance(model,row,sc,state.clone(),actions,1/60,wp)
        assert info['accepted'].all() and other['accepted'].all()
        error=max(float((getattr(baseline,k)-getattr(result,k)).abs().max()) for k in ('x','q','v','omega'));assert error<1e-12,error
        model.load_state_dict(saved['model'],strict=True)
        if 'piper' in row['dataset_id']:
            model.train();model.zero_grad(set_to_none=True)
            result,_=advance(model,row,sc,state.clone(),actions,1/60,wp)
            (result.x.square().mean()+result.v.square().mean()).backward()
            g=model.direct_response.material_local[-1].weight.grad if model.direct_response.positive_volume else model.direct_response.volume_local[-1].weight.grad
            assert g is not None and torch.isfinite(g).all() and g.norm()>0
            model.eval()
        if model.direct_response.surface_time and 'w1' in row['dataset_id']:
            model.train();model.zero_grad(set_to_none=True)
            result,_=advance(model,row,sc,state.clone(),actions,1/60,wp)
            (result.x.square().mean()+result.v.square().mean()).backward();gradient=model.direct_response.surface_position[-1].weight.grad
            assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm()>0
            if model.direct_response.temporal is not None:
                gradient=model.direct_response.temporal.output.weight.grad
                assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm()>0
                from wp_vbd.temporal_dynamics import PREFIX
                assert result.history[PREFIX+'valid'].sum()==3
            model.eval()
        cases.append(dict(dataset=row['dataset_id'],migration_error=error))
    report=dict(status='PASS',cofactor_matches_autograd=True,flattened_tet_direction_finite=True,rigid_covariance=True,
        rest_and_nonvolume_zero=True,positive_gate_zero_initialization_and_live_gradient=True,
        healthy_tets_have_zero_deficit_direction=True,temporal_teacher_defect_preserved=True,temporal_galilean_invariant=True,
        temporal_finite_nonzero_gradient=True,real_migration_and_volume_gradient=cases,
        surface_curvature_has_finite_nonzero_gradient=True,
        scope='Geometry, supervised time contract and real three-substep migration; full GPU tasks still required')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

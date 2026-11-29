"""Check v37 geometric coordinates, winding and exact v36 migration."""
import argparse,json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from wp_vbd.material_strain_features import hinge_coordinates,coordinates
    from wp_vbd.material_damping import dihedral
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.manual_seed(37);dtype=torch.float64
    points=torch.randn(2,32,4,3,dtype=dtype,requires_grad=True)
    angle,jac=hinge_coordinates(points);expected=dihedral(points)
    derivative=torch.autograd.grad(expected.sum(),points)[0]
    assert torch.allclose(angle,expected,atol=1e-14) and torch.allclose(jac,derivative,rtol=1e-10,atol=1e-12)
    assert jac.sum(-2).abs().max()<1e-12
    assert torch.linalg.cross(points,jac).sum(-2).abs().max()<1e-12
    rest=torch.tensor([[[0.,1.,0.],[0.,-1.,0.],[0.,0.,0.],[1.,0.,0.]]],dtype=dtype)
    scene=NS(n=4,structural_slices={'bend_edges':(slice(0,1),torch.tensor([0]))},
        bend_edges=torch.tensor([[0,1,2,3]]),bend_angle=torch.zeros(1,dtype=dtype),periodic_bending=True)
    assert coordinates(scene,rest,1)[2].abs().max()==0
    folded=rest.clone();folded[:,0,2]=.3
    n,r,d=coordinates(scene,folded,1);assert d.norm()>0
    scene.bend_edges=torch.tensor([[1,0,2,3]])
    n2,r2,d2=coordinates(scene,folded,1)
    assert torch.allclose(n,n2,atol=1e-14) and torch.allclose(r,r2,atol=1e-14) and torch.allclose(d,d2,atol=1e-14)
    rotation=so3.matrix(so3.normalize(torch.randn(4,dtype=dtype)))
    rotated=folded@rotation.T+torch.tensor([.5,-.2,.3],dtype=dtype)
    n2,r2,d2=coordinates(scene,rotated,1)
    assert torch.allclose(n,n2,atol=1e-14) and torch.allclose(r,r2,atol=1e-14) and torch.allclose(d@rotation.T,d2,atol=1e-14)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import warp as wp,newton,functools
    wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):raise AssertionError('No native dynamics in migration/gradient check')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        original=cls.__init__;cls.__init__=functools.wraps(original)(lambda *args,**kwargs:forbid());cls.step=forbid
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.multirate_data import load_reference,advance
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.mixed_experiment import select
    parent=torch.load(a.parent,map_location='cpu',weights_only=True);saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    old=MixedSolver(parent['model_config']).eval();old.load_state_dict(parent['model'],strict=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    rows=[row for row in json.loads(a.manifest.read_text())['scenes'] if row['loader']=='robot_regression']
    cases=[]
    for row in rows:
        scene,states=load_reference(row,wp,newton,'cpu');index=row['multirate']['training']['windows'][3]['start']
        current=select(states,slice(index,index+1));actions=inputs_for_span(states,index,1,durations=[1/60])
        with torch.no_grad():
            baseline,info=advance(old,row,scene,current.clone(),actions,1/60,wp)
            changed,other=advance(model,row,scene,current.clone(),actions,1/60,wp)
        assert bool(info['accepted'].all()) and bool(other['accepted'].all())
        error=max(float((getattr(baseline,k)-getattr(changed,k)).abs().max()) for k in ('x','q','v','omega'))
        assert error<1e-12,error
        model.train();model.zero_grad(set_to_none=True)
        result,info=advance(model,row,scene,current.clone(),actions,1/60,wp)
        (result.x.square().mean()+result.v.square().mean()).backward()
        gradient=model.direct_response.material_local[-1].weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm()>0
        cases.append(dict(dataset=row['dataset_id'],migration_max_error=error,finite_new_head_gradient=True,
            label_kind='prior_model_behavior_NOT_native_VBD',physical_substeps=info['regression_physical_substeps']))
        model.eval()
    report=dict(status='PASS',closed_form_hinge_matches_autograd=True,hinge_gradient_reciprocal=True,
        unstrained_hinge_no_direction=True,winding_invariant=True,rotation_translation_covariant=True,
        exact_parent_migration=True,cases=cases,scope='Geometry, data alignment, real three-substep migration/gradients; no trained-task acceptance')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

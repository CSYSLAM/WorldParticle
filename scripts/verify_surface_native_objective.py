"""Check contact-scoped neural authority and native-relative motion loss."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--version',type=int,choices=(4,5,6),default=4)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.actuated_response import material_boundary_nodes
    from wp_vbd.direct_objective import DirectObjective
    from wp_vbd.data import State
    torch.set_num_threads(1)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    s=torch.load(a.data,map_location='cpu',weights_only=True)['samples'][0]
    config={**c['model_config'],'direct_surface_direction_readout':True,'direct_surface_direction_version':a.version,
        'direct_surface_direction_boundary':True,'direct_surface_velocity_budget_factor':4.,'direct_surface_defect_factor':6.}
    m=MixedSolver(config).eval();missing,unexpected=m.load_state_dict(c['model'],strict=False)
    assert not unexpected and all(k.startswith('direct_response.surface_direction_head.') for k in missing)
    m.requires_grad_(False);b=pack_graphs([s['frame']]);kw=dict(latent=s['spatial_latent'],history=s['history'])
    m.direct_response.surface_direction_boundary=False
    with torch.no_grad():before_restore=predict(m,b,**kw)
    contact,_,_=restore(b.scene,s['contact_packet'])
    with torch.no_grad():baseline=predict(m,b,**kw,readout_contact=contact)
    for x,y in zip(before_restore[1:],baseline[1:]):assert torch.equal(x,y)
    boundary=material_boundary_nodes(b.scene,contact,b.seed.x)
    cloth=(b.scene.kind==1)&b.scene.movable;assert boundary[:,cloth].any()
    m.direct_response.surface_direction_boundary=True
    parent=MixedSolver(c['model_config']).eval();parent.load_state_dict(c['model']);parent.requires_grad_(False)
    with torch.no_grad():
        baseline=predict(m,b,**kw,readout_contact=contact)
        old=predict(parent,b,**kw,readout_contact=contact)
    for x,y in zip(old[1:],baseline[1:]):assert torch.equal(x[boundary],y[boundary])
    with torch.no_grad():
        m.direct_response.surface_direction_head[-1].bias.fill_(.1)
        changed=predict(m,b,**kw,readout_contact=contact)
    for x,y in zip(baseline[1:],changed[1:]):
        assert torch.equal(x[boundary],y[boundary])
        assert not torch.equal(x[:,cloth&~boundary[0]],y[:,cloth&~boundary[0]])
    objective=DirectObjective(b.scene);target=b.target;h=s['frame']['dt']
    zero,_=objective.surface_increment(target,target,b.start,h);assert float(zero)==0.
    boosted=State(target.x+.7,target.q,target.v+.3,target.omega)
    boost,_=objective.surface_increment(boosted,target,b.start,h);assert float(boost)<1e-15
    ids=torch.where(cloth)[0];mass=b.scene.mass[ids];mass=mass/mass.sum()
    center=(target.v[:,ids]*mass[None,:,None]).sum(1,keepdim=True)
    velocity=target.v.clone().index_copy(1,ids,center.expand(-1,len(ids),-1)).requires_grad_()
    damped=State(target.x,target.q,velocity,target.omega)
    loss,_=objective.surface_increment(damped,target,b.start,h);assert float(loss)>0
    loss.backward();assert torch.isfinite(velocity.grad).all() and velocity.grad[:,ids].norm()>0
    assert not velocity.grad[:,~cloth].any()
    r=dict(status='PASS',new_typed_field_zero_only_on_current_actuated_contact_owners=True,
        free_cloth_readout_remains_active=True,legacy_zero_head_prediction_bit_exact=True,
        current_grip_original_neural_fields_and_budgets_bit_exact=True,
        native_target_zero_loss=True,bulk_translation_invariant=True,
        overdamped_deformation_nonzero_loss_and_gradient=True,other_type_gradient_zero=True,
        boundary_nodes=int(boundary.sum()))
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(r,indent=2)+'\n');print(r)


if __name__=='__main__':main()

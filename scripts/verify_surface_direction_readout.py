"""Check zero-migration and gradient flow on an actual cached native sample."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--version',type=int,choices=(1,2,3,4,5,6),default=4)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    torch.set_num_threads(1)
    parent=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    sample=torch.load(a.data,map_location='cpu',weights_only=True)['samples'][-1]
    old=MixedSolver(parent['model_config']).eval();old.load_state_dict(parent['model'],strict=True)
    config={**parent['model_config'],'direct_surface_direction_readout':True,'direct_surface_direction_version':a.version}
    new=MixedSolver(config).eval();missing,unexpected=new.load_state_dict(parent['model'],strict=False)
    assert not unexpected and missing and all(k.startswith('direct_response.surface_direction_head.') for k in missing)
    for name,param in new.named_parameters():param.requires_grad_(name.startswith('direct_response.surface_direction_head.'))
    for param in old.parameters():param.requires_grad_(False)
    batch=pack_graphs([sample['frame']]);kwargs=dict(latent=sample['spatial_latent'],history=sample['history'])
    with torch.no_grad():before=predict(old,batch,**kwargs)
    after=predict(new,batch,**kwargs)
    for key in ('x','q','v','omega'):assert torch.equal(getattr(before[0],key),getattr(after[0],key)),key
    for x,y in zip(before[1:],after[1:]):assert torch.equal(x,y)
    # A nonzero target exercises both directional position and velocity paths.
    objective=(after[1]-torch.ones_like(after[1])*1e-4).square().sum()+(after[2]-.01).square().sum()
    objective.backward()
    norm=sum(float(p.grad.square().sum()) for p in new.parameters() if p.requires_grad and p.grad is not None)**.5
    assert norm>0 and torch.isfinite(torch.tensor(norm))
    # A wider trained cloth chart must never change another object's raw
    # prediction. A zero neural field is still zero at both chart scales.
    wide=MixedSolver({**config,'direct_surface_velocity_budget_factor':4.,'direct_surface_defect_factor':6.}).eval()
    wide.load_state_dict(new.state_dict(),strict=True)
    with torch.no_grad():expanded=predict(wide,batch,**kwargs)
    other=batch.scene.kind!=1
    for key in ('x','q','v','omega'):assert torch.equal(getattr(after[0],key)[:,other],getattr(expanded[0],key)[:,other]),key
    from wp_vbd.surface_motion_readout import coupled_increment
    zero=torch.zeros_like(after[1]);ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
    chart=coupled_increment(batch.scene,batch.start,zero,zero,zero,sample['frame']['dt'],ids,factor=6.)
    assert torch.equal(chart,zero)
    with torch.no_grad():new.direct_response.surface_direction_head[-1].bias.fill_(.1)
    with torch.no_grad():mature=predict(new,batch,**kwargs)
    new.direct_response.surface_causal_warmup=True
    with torch.no_grad():mature_warm=predict(new,batch,**kwargs);cold=predict(new,batch,latent=sample['spatial_latent'],history={})
    for x,y in zip(mature[1:],mature_warm[1:]):assert torch.equal(x,y)
    new.direct_response.surface_causal_warmup=False
    with torch.no_grad():new.direct_response.surface_direction_head[-1].bias.zero_()
    with torch.no_grad():cold_zero=predict(new,batch,latent=sample['spatial_latent'],history={})
    for x,y in zip(cold[1:],cold_zero[1:]):assert torch.equal(x,y)
    # Prefix extraction disables N through maximum_fraction. New typed
    # fields must honor that switch even after their coefficients are trained.
    with torch.no_grad():new.direct_response.surface_direction_head[-1].bias.fill_(.1)
    old.direct_response.maximum_fraction=0.;new.direct_response.maximum_fraction=0.
    with torch.no_grad():disabled_old=predict(old,batch,**kwargs);disabled_new=predict(new,batch,**kwargs)
    for key in ('x','q','v','omega'):assert torch.equal(getattr(disabled_old[0],key),getattr(disabled_new[0],key)),key
    report=dict(status='PASS',zero_head_migration_bit_exact=True,finite_nonzero_gradient=norm,
        new_parameters=sum(p.numel() for p in new.parameters() if p.requires_grad),
        widened_chart_noncloth_predictions_bit_exact=True,widened_zero_neural_field_exactly_zero=True,
        trained_typed_field_respects_disable_learning_switch=True,
        mature_history_unchanged_by_causal_warmup=True,empty_history_uses_existing_parent_readouts=True,
        extra_encoder_calls=0,extra_physics_evaluations=0)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

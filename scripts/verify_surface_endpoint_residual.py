"""Actual-cache migration, corrective capacity and time-scaled chart checks."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_motion_readout import bounded_endpoint_residual
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    old=MixedSolver(saved['model_config']).eval();old.load_state_dict(saved['model']);old.requires_grad_(False)
    new=MixedSolver({**saved['model_config'],'direct_surface_residual_endpoint':True,
                     'direct_surface_residual_endpoint_factor':6.}).eval()
    missing,unexpected=new.load_state_dict(saved['model'],strict=False)
    assert not unexpected and set(missing)=={'direct_response.surface_direction_head.endpoint_delta.'+k for k in ('weight','bias')}
    new.requires_grad_(False);head=new.direct_response.surface_direction_head.endpoint_delta;head.requires_grad_(True)
    rows=[]
    for path in a.data:
        sample=torch.load(path,map_location='cpu',weights_only=True)['samples'][-1]
        batch=pack_graphs([sample['frame']]);contact,_,_=restore(batch.scene,sample['contact_packet'])
        kw=dict(latent=sample['spatial_latent'],history=sample['history'],readout_contact=contact)
        with torch.no_grad():before=predict(old,batch,**kw);after=predict(new,batch,**kw)
        for x,y in zip(before[1:],after[1:]):assert torch.equal(x,y)
        for key in ('x','q','v','omega'):assert torch.equal(getattr(before[0],key),getattr(after[0],key)),key
        # A pure gravity-direction endpoint coefficient can exceed the old
        # per-node velocity cap without moving another type's raw readout.
        with torch.no_grad():head.bias[4]=1.
        warmup=new.direct_response.surface_causal_warmup
        if not sample['history'].get('_learned_time_valid',torch.zeros(1,dtype=torch.bool)).any():
            with torch.no_grad():cold=predict(new,batch,**kw)
            for x,y in zip(before[1:],cold[1:]):assert torch.equal(x,y)
        # Capacity is the mature-chart property, separate from the actual
        # empty-history gate checked above. Do not fabricate past frames.
        new.direct_response.surface_causal_warmup=False
        changed=predict(new,batch,**kw)
        other=batch.scene.kind!=1
        for x,y in zip(before[1:],changed[1:]):assert torch.equal(x[:,other],y[:,other])
        ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
        h=sample['frame']['dt'];seed=new.direct_response.last_seed_velocity
        bound=(seed[:,:,:3]-batch.start.v).norm(dim=-1)+batch.scene.gravity.norm(dim=-1)*h+1e-6*batch.scene.length/h
        ratio=changed[2][:,ids,:3].norm(dim=-1)/bound[:,ids]
        assert ratio.max()>1. and ratio.max()<=6.+1e-12,ratio.max()
        value=changed[2][:,ids,:3].square().mean();value.backward()
        grad=float(head.bias.grad.norm());assert grad>0 and torch.isfinite(head.bias.grad).all()
        head.zero_grad(set_to_none=True)
        with torch.no_grad():head.bias.zero_()
        new.direct_response.surface_causal_warmup=warmup
        # Prefix extraction remains exactly N=0 with a trained residual.
        with torch.no_grad():head.bias.fill_(.2)
        old.direct_response.maximum_fraction=0.;new.direct_response.maximum_fraction=0.
        with torch.no_grad():x=predict(old,batch,**kw);y=predict(new,batch,**kw)
        for lhs,rhs in zip(x[1:],y[1:]):assert torch.equal(lhs,rhs)
        old.direct_response.maximum_fraction=saved['model_config'].get('direct_maximum_fraction',.08)
        new.direct_response.maximum_fraction=old.direct_response.maximum_fraction
        with torch.no_grad():head.bias.zero_()
        rows.append(dict(path=str(path),zero_extra_field_bit_exact=True,
            old_velocity_bound_exceeded_with_new_capacity=True,maximum_envelope_ratio=float(ratio.max()),
            capacity_measured_without_initial_history_attenuation=True,
            other_type_raw_outputs_unchanged=True,new_head_gradient_norm=grad,disabled_N_exact=True))
    dtype=torch.float64;base=torch.tensor([[[.02,.01,0.]]],dtype=dtype)
    raw=torch.tensor([[[.8,-.3,.1]]],dtype=dtype);limit=torch.tensor([[[.06]]],dtype=dtype)
    torch.testing.assert_close(bounded_endpoint_residual(base,torch.zeros_like(raw),limit),base,rtol=0,atol=0)
    value=bounded_endpoint_residual(base,raw,limit)
    assert value.norm()<=limit.max()+1e-15
    torch.testing.assert_close(bounded_endpoint_residual(base*.5,raw*.5,limit*.5),value*.5,rtol=1e-14,atol=1e-15)
    report=dict(status='PASS',samples=rows,time_scaled_homogeneous_endpoint_envelope=True,
        new_parameters=sum(v.numel() for v in head.parameters()),extra_encoder_calls=0,
        extra_physical_solves=0,scope='Readout/chart migration and gradients only; autonomous softness and grasp still require full recordings')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Check conditional coefficients without static-world or batch leakage."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.response_operator import RelationLayout,RelationResponse,point_pair_jacobian


def main():
    torch.manual_seed(20261101);torch.set_num_threads(2);dtype=torch.float64
    layout=RelationLayout(torch.tensor([[0,2],[1,2]]),torch.tensor([2,2,2]),torch.tensor([3,4]),torch.tensor([0,1]),torch.tensor([0,1]),conditioning_mask=torch.tensor([True,True,False]))
    model=RelationResponse(learned_baseline=True,metric_normalization=True,material_film=True).to(dtype)
    entities=torch.randn(1,3,24,dtype=dtype);relations=torch.randn(1,2,32,dtype=dtype)
    raw=sum(module(entities)*(layout.entity_kind==kind)[None,:,None] for kind,module in enumerate(model.entity_encoders))
    encoded=model.encode_entities(layout,entities,relations)
    assert torch.equal(raw,encoded),'The initial conditioner must preserve the previous checkpoint exactly'
    with torch.no_grad():
        model.material_film[-1].weight.normal_(0,.2);model.material_film[-1].bias.normal_(0,.1)
    w=torch.eye(6,dtype=dtype).expand(1,3,6,6).clone();w[:,2]=0
    baseline=torch.eye(6,dtype=dtype).expand_as(w)
    jac=torch.zeros(1,2,9,2,6,dtype=dtype)
    jac[:,:,:3]=point_pair_jacobian(torch.randn(1,2,3,dtype=dtype),torch.zeros(1,2,3,dtype=dtype))
    r=torch.randn(1,3,6,dtype=dtype);r[:,2]=0
    def apply(residual=r,entity=entities,relation=relations):
        return model(layout,residual,w,baseline,jac,entity,relation)
    update=apply();zero=apply(residual=torch.zeros_like(r))
    assert torch.count_nonzero(zero)==0 and float((r*update).sum().detach())<0
    altered=relations.clone();altered[:,1]*=100
    other_entities=entities.clone();other_entities[:,1]*=100
    changed=apply(entity=other_entities,relation=altered)
    error=float((changed[:,0]-update[:,0]).detach().abs().max())
    assert error<1e-12,error
    update.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.material_film.parameters())
    report={'status':'PASS','additional_parameters':sum(p.numel() for p in model.material_film.parameters()),'zero_initialized_adapter_preserves_encoding_exactly':True,'zero_complete_residual_update':float(zero.abs().max()),'shared_static_world_condition_leakage_error':error,'finite_conditioner_backward':True,'scope':'Frozen-feature response algebra, active-entity conditioning only; whole-network equivariance and general material extrapolation are not established.'}
    (ROOT/'reports/coupling_v3/conditioning_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

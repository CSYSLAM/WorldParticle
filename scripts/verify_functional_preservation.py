"""Verify old-task replay protects outputs instead of refitting native labels."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from train_surface_consolidation import Files,digest,optimization_loss,preservation_fields,detached_fields,preservation_error
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    adapter=model.direct_response.surface_additive.coupled_free_adapter
    if adapter is None:raise ValueError('An initialized optional adapter is required')
    adapter.requires_grad_(True);parameters=list(adapter.parameters())
    initial={k:v.detach().clone() for k,v in adapter.state_dict().items()}
    def forbid(*args,**kwargs):raise AssertionError('No encoder in cached objective checks')
    model.protected_response.hierarchy.forward=forbid
    files=Files();manifest=json.loads(a.manifest.read_text())
    source=next(s for s in manifest['sources'] if s['group']=='bag')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    records=[r for r in encoded['records'] if r['split']=='training'];record=records[len(records)//2]
    sample=data['samples'][record['locator']['sample_index']]
    ids=torch.where((sample['frame']['scene']['values']['kind']==1)&sample['frame']['scene']['values']['movable'])[0]
    def query():
        value,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_fields=True)
        return value,audit['filtered_fields'][:,ids,:,:3],audit['filtered_fields']
    def norm(value,retain=False):
        gradients=torch.autograd.grad(value,parameters,allow_unused=True,retain_graph=retain)
        if not all(torch.isfinite(g).all() for g in gradients if g is not None):raise AssertionError('Nonfinite gradient')
        return sum(float(g.square().sum()) for g in gradients if g is not None)**.5
    try:
        value,fields,all_fields=query();reference=fields.detach().clone()
        whole=preservation_fields(sample,all_fields,coupled=True);whole_reference=detached_fields(whole)
        assert float(preservation_error(whole,whole_reference,sample['frame']['dt']))==0
        body_ids=torch.where(sample['frame']['scene']['values']['body']&sample['frame']['scene']['values']['movable'])[0]
        assert len(body_ids)
        perturbed=all_fields.detach().clone();perturbed[:,body_ids[0],1,3]+=sample['frame']['dt']*.01
        body_anchor=float(preservation_error(preservation_fields(sample,perturbed,coupled=True),whole_reference,sample['frame']['dt']))
        assert body_anchor>0
        anchor=((fields-reference)/(sample['frame']['dt']*.002)).square().mean()
        original=norm(optimization_loss(value,anchor,float(value.detach()),'bag'),True)
        protected=norm(optimization_loss(value,anchor,float(value.detach()),'bag',functional_preservation_only=True))
        assert original>0 and protected==0
        with torch.no_grad():adapter.output.weight.add_(1e-4)
        value,fields,_=query();anchor=((fields-reference)/(sample['frame']['dt']*.002)).square().mean()
        recovery=norm(optimization_loss(value,anchor,float(value.detach()),'bag',functional_preservation_only=True))
        assert float(anchor.detach())>0 and recovery>0
        result=dict(status='PASS',source_id=source['source_id'],split='training',
            checkpoint_sha256=digest(a.checkpoint),native_refit_gradient_norm=original,
            preservation_gradient_at_unchanged_output=protected,
            preservation_gradient_after_output_perturbation=recovery,
            whole_coupling_zero_output_anchor=0.,body_angular_perturbation_detected=True,body_angular_perturbation_anchor=body_anchor,
            perturbed_output_anchor=float(anchor.detach()),encoder_calls=0,native_calls=0,optimizer_updates=0)
    finally:
        adapter.load_state_dict(initial)
        assert all(torch.equal(v.detach().cpu(),saved['model'][k]) for k,v in model.state_dict().items())
    result['all_weights_restored_bitexact']=True
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

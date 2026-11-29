"""Training-only least-squares probe of the existing material readout.

Fits two real Native queries and checks training bag preservation. This
measures feature/readout fit, never autonomous task performance. All fitted
weights are discarded and restored on exit; no checkpoint is exported.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    from verify_coupled_inverse_targets import install_observer,inverse_targets
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    adapter=model.direct_response.surface_additive.coupled_free_adapter
    if adapter is None or any(bool(v.ne(0).any()) for v in adapter.output.parameters()):
        raise ValueError('An explicitly zero-output material adapter is required')
    initial={k:v.clone() for k,v in adapter.output.state_dict().items()}
    def forbid(*args,**kwargs):raise AssertionError('No encoder during cached readout probes')
    model.protected_response.hierarchy.forward=forbid
    manifest=json.loads(a.manifest.read_text());files=Files();cases=[];bag=[]
    context,handles=install_observer(model)
    def fetch(source,index=None):
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        records=[r for r in encoded['records'] if r['split']=='training']
        if not records:raise ValueError('Training queries required')
        record=records[len(records)//2] if index is None else next(r for r in records if r['locator']['sample_index']==index)
        return data['samples'][record['locator']['sample_index']],record['final_latent']
    def design(phi):return torch.cat((phi.double(),torch.ones_like(phi[...,:1],dtype=torch.float64)),-1)
    rows=[]
    try:
        with torch.no_grad():
            for name in ('held01_native','held02_native'):
                source=next(s for s in manifest['sources'] if s['source_id']==name)
                sample,z=fetch(source,80)
                _,_,audit=supervised_loss(model,sample,'cpu',final_latent=z,return_proposal=True)
                target=inverse_targets(context,audit['target']);mask=target['valid'];ids=target['ids']
                cases.append(dict(name=name,sample=sample,z=z,ids=ids,mask=mask,
                    X=design(target['features'])[mask],Y=target['logits'][mask][:,:20].double()))
            for source in (s for s in manifest['sources'] if s['group']=='bag'):
                sample,z=fetch(source)
                _,_,audit=supervised_loss(model,sample,'cpu',final_latent=z,return_fields=True)
                scene,seed,_,_,_,_,contact,ids,_=context['args']
                protected=Decoder.contact_neighborhood(scene,seed,contact,ids,2)
                mask=~protected
                if not bool(mask.any()):raise ValueError('Bag preservation needs an active free region')
                bag.append(dict(name=source['source_id'],sample=sample,z=z,ids=ids,
                    X=design(context['phi'])[mask],reference=audit['filtered_fields'][:,ids,:,:3].clone()))
            for handle in handles:handle.remove()
            gram=sum(c['X'].T@c['X']/len(c['X']) for c in cases)
            rhs=sum(c['X'].T@c['Y']/len(c['X']) for c in cases)
            preservation=sum(c['X'].T@c['X']/len(c['X']) for c in bag)
            ridge=1e-4*float(gram.diagonal().mean())
            regularization=torch.eye(len(gram),dtype=gram.dtype)*ridge
            for penalty in (0.,1.,10.,100.):
                coefficient=torch.linalg.solve(gram+penalty*preservation+regularization,rhs)
                adapter.output.weight.zero_();adapter.output.bias.zero_()
                adapter.output.weight[:20].copy_(coefficient[:-1].T)
                adapter.output.bias[:20].copy_(coefficient[-1])
                errors=[]
                for case in cases:
                    _,_,audit=supervised_loss(model,case['sample'],'cpu',final_latent=case['z'],return_proposal=True)
                    errors.append(dict(source=case['name'],nodes=int(case['mask'].sum()),
                        coefficient_rmse=float((case['X']@coefficient-case['Y']).square().mean().sqrt()),
                        **{name+'_rmse':float((getattr(audit['proposal'],name)[:,case['ids']]-
                            getattr(audit['target'],name)[:,case['ids']])[case['mask']].square().mean().sqrt())
                           for name in ('x','v')}))
                anchors=[]
                for case in bag:
                    _,_,audit=supervised_loss(model,case['sample'],'cpu',final_latent=case['z'],return_fields=True)
                    anchor=((audit['filtered_fields'][:,case['ids'],:,:3]-case['reference'])/
                            (case['sample']['frame']['dt']*.002)).square().mean()
                    anchors.append(dict(source=case['name'],anchor=float(anchor)))
                row=dict(bag_coefficient_penalty=penalty,ridge=ridge,native_training_queries=errors,
                         bag_training_queries=anchors,maximum_output_weight=float(adapter.output.weight.abs().max()))
                rows.append(row);print(json.dumps(row),flush=True)
            result=dict(status='TRAINING_READOUT_PROBE_COMPLETE',checkpoint_sha256=digest(a.checkpoint),
                rows=rows,training_only=True,held_out_used=False,least_squares_fits=len(rows),
                encoder_calls=0,native_calls=0,optimizer_updates=0,qualified=False,scope=__doc__)
    finally:
        for handle in handles:handle.remove()
        adapter.output.load_state_dict(initial)
        assert all(torch.equal(v,saved['model'][k]) for k,v in model.state_dict().items())
    result['all_weights_restored_bitexact']=True
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

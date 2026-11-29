"""Check exact prior preservation and nonzero learning authority of its residual."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','candidate','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.modules['warp']=sys.modules['newton']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from train_surface_consolidation import Files
    torch.set_num_threads(1);torch.manual_seed(42);files=Files();models=[]
    for path in (a.parent,a.candidate):
        saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        model=MixedSolver(saved['model_config']).eval().requires_grad_(False);model.load_state_dict(saved['model'])
        def forbid(*args,**kwargs):raise AssertionError('Frozen features only')
        model.protected_response.hierarchy.forward=forbid;models.append(model)
    sources=json.loads(a.manifest.read_text())['sources'];checks=[]
    def query(source,index):
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']]
        return sample,record['final_latent']
    for group in ('grasp','bag'):
        source=next(s for s in sources if s['group']==group and (group!='grasp' or s.get('split')=='training'))
        encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        for index in sorted({0,len(encoded['records'])//4,len(encoded['records'])//2,len(encoded['records'])-1}):
            sample,z=query(source,index)
            with torch.no_grad():result=[supervised_loss(m,sample,'cpu',final_latent=z,return_fields=True) for m in models]
            if not torch.equal(result[0][2]['filtered_fields'],result[1][2]['filtered_fields']):
                raise AssertionError('Zero residual changed parent contact/material fields')
            if not torch.equal(result[0][0],result[1][0]):raise AssertionError('Zero residual changed the objective')
            checks.append(dict(group=group,query=index,fields_and_loss_exact=True))
    source=next(s for s in sources if s['group']=='grasp' and s.get('split')=='training')
    sample,z=query(source,360)
    residual=models[1].direct_response.surface_additive.coupled_free_adapter;residual.requires_grad_(True)
    loss=supervised_loss(models[1],sample,'cpu',final_latent=z)[0];loss.backward()
    output_gradient=sum(float(p.grad.square().sum()) for p in residual.output.parameters() if p.grad is not None)**.5
    if not output_gradient>0:raise AssertionError('Zero independent residual has no learning gradient')
    with torch.no_grad():residual.output.weight.add_(1e-3*torch.randn_like(residual.output.weight))
    models[1].zero_grad(set_to_none=True)
    supervised_loss(models[1],sample,'cpu',final_latent=z)[0].backward()
    gradients={name:sum(float(p.grad.square().sum()) for p in module.parameters() if p.grad is not None)**.5
        for name,module in (('shared_context',residual.global_context),('physical_material',residual.physical_material))}
    if not all(value>0 for value in gradients.values()):raise AssertionError('Residual conditioning is not trainable')
    source=next(s for s in sources if s['group']=='twist');data=files.get(source['path'],source['sha256'])
    encoded=files.get(source['encoded_path'],source['encoded_sha256']);record=encoded['records'][0]
    frame=data['frames'][record['locator']['frame_index']]
    with torch.no_grad():states=[predict(m,pack_graphs([frame],'cpu'),final_latent=record['final_latent'])[0] for m in models]
    if not all(torch.equal(getattr(states[0],k),getattr(states[1],k)) for k in ('x','q','v','omega')):
        raise AssertionError('Nonzero coupled residual changed the prescribed twist response')
    report=dict(status='PASS',zero_checks=checks,output_gradient_norm=output_gradient,conditioning_gradient_norms=gradients,
        perturbed_twist_response_exact=True,native_calls=0,encoder_calls=0,scope='Cached same-input preservation and gradient checks; full autonomous cloth/W1 gates still required')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

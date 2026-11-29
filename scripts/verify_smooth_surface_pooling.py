"""Check continuous pooling, multiplicity and the unchanged analytic N=0 path."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu');a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.heterogeneous_backbone import smooth_merge_group,merge_group,build_plan
    from wp_vbd.cached_dynamics import encode,predict
    from wp_vbd.contact_correction_cache import conditioning,restore
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    graph=NS(interaction_id=torch.tensor([0]*8+[1]*8,device=a.device),
        object_id=torch.tensor([0]*8+[1]*8,device=a.device),kind=torch.tensor([1]*8+[2]*8,device=a.device),
        movable=torch.ones(16,dtype=torch.bool,device=a.device),device=torch.device(a.device))
    assert len(build_plan(graph,4).buckets)==1
    assert len(build_plan(graph,4,smooth_surface_pooling=True).buckets)==2
    value=torch.randn(2,17,24,dtype=torch.float64,requires_grad=True,device=a.device)
    sizes=torch.rand(2,17,1,dtype=torch.float64,device=a.device)+.1
    pooled,mass=smooth_merge_group(value,sizes,2)
    assert pooled.shape==(2,5,24)
    torch.testing.assert_close(mass.sum(1),sizes.sum(1),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close((pooled*mass).sum(1),(value*sizes).sum(1),rtol=1e-9,atol=1e-9)
    order=torch.randperm(17,device=a.device);permuted,pmass=smooth_merge_group(value[:,order],sizes[:,order],2)
    # Nonuniform token multiplicities alter centers only by their sorted
    # scalar location, never by arbitrary input index order.
    torch.testing.assert_close(pooled,permuted,rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(mass,pmass,rtol=1e-10,atol=1e-10)
    pooled.square().mean().backward();assert torch.isfinite(value.grad).all()
    constant=torch.full((1,17,24),.3,dtype=torch.float64,requires_grad=True,device=a.device)
    same,cmass=smooth_merge_group(constant,torch.ones(1,17,1,dtype=torch.float64,device=a.device),2)
    torch.testing.assert_close(same,torch.full_like(same,.3),rtol=1e-12,atol=1e-12)
    same.sum().backward();assert torch.isfinite(constant.grad).all()
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    models=[MixedSolver(saved['model_config']).eval(),MixedSolver({**saved['model_config'],'smooth_surface_pooling':True}).eval()]
    for model in models:model.to(a.device);model.load_state_dict(saved['model']);model.requires_grad_(False);model.direct_response.maximum_fraction=0.
    original=merge_group(value.detach(),sizes,2)
    noncloth=models[1].protected_response.hierarchy.pool_group(value.detach(),sizes,2,2)
    assert all(torch.equal(x,y) for x,y in zip(original,noncloth))
    sample=torch.load(ROOT/'outputs/cloth_v46/own_panel_training_native_pairs.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][0]
    actual=[]
    with torch.no_grad():
        for model in models:
            batch,_,history=conditioning(model,sample,a.device,current_encoding=True)
            contact,_,_=restore(batch.scene,sample['contact_packet'])
            output=predict(model,batch,latent=encode(model,batch),history=history,readout_contact=contact)[0]
            actual.append(output)
    differences={k:float((getattr(actual[0],k)-getattr(actual[1],k)).abs().max()) for k in ('x','q','v','omega')}
    if any(differences.values()):raise AssertionError('Changed the N=0 analytic path: '+str(differences))
    if 'newton' in sys.modules:raise AssertionError('No native dynamics in pooling tests')
    report=dict(status='PASS',device=a.device,coarse_token_budget_unchanged=True,multiplicity_conserved=True,
        weighted_feature_mean_conserved=True,node_permutation_equivariant=True,constant_preserved=True,
        mixed_type_buckets_isolated=True,noncloth_pooling_bit_exact=True,
        finite_random_and_tied_gradients=True,analytic_N0_maximum_differences=differences,
        new_parameters=0,extra_attention_layers=0,extra_physical_solves=0,
        scope='Pooling algebra and cached N=0 migration; not autonomous grasp quality or speed.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

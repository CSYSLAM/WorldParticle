"""Compare packed/dense neural outputs and gradients at fixed physical topology."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from verify_heterogeneous_backbone import fixture
    from verify_protected_response import fixture as response_fixture
    from wp_vbd.heterogeneous_backbone import HeterogeneousBackbone,build_plan
    from wp_vbd.protected_response import InvariantPortResponse
    from wp_vbd.neural_relations import active_layout
    torch.set_num_threads(1);torch.manual_seed(20261102);torch.use_deterministic_algorithms(True)
    results=[]
    for width in (32,648):
        graph,data=fixture('cpu')
        dtype=torch.float64 if width==32 else torch.float32
        data=[v.to(dtype) for v in data]
        dense=HeterogeneousBackbone(width=width,heads=4 if width==32 else 12,
            encoder_layers=3 if width==32 else 6,decoder_layers=2 if width==32 else 4,
            maximum_super_tokens=8).to(dtype)
        with torch.no_grad():
            for head in dense.readout:head.weight.normal_(0,.01)
        packed=copy.deepcopy(dense);packed.compact_relations=True
        plan=build_plan(graph,8)
        patterns=('all','sparse','mixed_batch','none','reactivated') if width==32 else ('sparse',)
        for pattern in patterns:
            values=[v.clone() for v in data]
            if pattern=='all':values[-1].fill_(1.)
            if pattern=='sparse':values[-1][:,torch.arange(values[-1].shape[1])%3!=0]=0
            if pattern=='mixed_batch':values[-1][0,::2]=0;values[-1][1,1::2]=0
            if pattern=='none':values[-1].zero_()
            if pattern=='reactivated':values[-1][:,-1]=1
            dense.zero_grad(set_to_none=True);packed.zero_grad(set_to_none=True)
            original=[v.clone().requires_grad_(i<4) for i,v in enumerate(values)]
            compact=[v.detach().clone().requires_grad_(i<4) for i,v in enumerate(values)]
            a=dense(graph,*original,plan=plan);b=packed(graph,*compact,plan=plan)
            atol,rtol=(1e-11,1e-9) if width==32 else (2e-6,2e-4)
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
            a.square().sum().backward();b.square().sum().backward()
            maximum=0.
            for name,p in dense.named_parameters():
                q=dict(packed.named_parameters())[name]
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:
                    torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)
                    if p.grad.numel():maximum=max(maximum,float((p.grad-q.grad).abs().max()))
            for x,y in zip(original[:4],compact[:4]):
                if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,atol=atol,rtol=rtol)
            _,selected=active_layout(graph.layout,values[-1])
            results.append({'width':width,'pattern':pattern,'physical_relations_retained':len(graph.layout.incidence),
                'neural_relations':len(selected),'maximum_output_error':float((a-b).abs().max()),
                'maximum_parameter_gradient_error':maximum,'input_gradients_match':True})
        del dense,packed,a,b,original,compact
    # The older two-round message encoder must preserve its nodal features too.
    scene,state,_,_,relation,_,baseline=response_fixture()
    relation[...,27]=torch.tensor([1,0,1,0,0,1,0,1,0,0],dtype=relation.dtype)
    dense=InvariantPortResponse().double();packed=copy.deepcopy(dense);packed.compact_relations=True
    physical=torch.randn(1,scene.n,6,dtype=torch.float64)*scene.dof
    a,f=dense.encode(scene,state,physical,baseline,relation,.01)
    b,g=packed.encode(scene,state,physical,baseline,relation,.01)
    torch.testing.assert_close(f,g,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    a.square().sum().backward();b.square().sum().backward()
    for name,p in dense.named_parameters():
        q=dict(packed.named_parameters())[name]
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-9)
    report={'status':'PACKED_NEURAL_RELATION_CPU_EQUIVALENCE_PASS','cases':results,
        'base_message_encoder_latent_error':float((a-b).abs().max()),
        'base_message_encoder_feature_error':float((f-g).abs().max()),
        'new_optimizer_updates':0,'new_training_admissions':0,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Synthetic mixed-type CPU neural output/input-gradient/parameter-gradient equivalence, including empty, changing and batch-dependent active sets. Full physical topology unchanged. Not full dynamics, CUDA or dense official training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()

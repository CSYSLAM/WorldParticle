"""Compare neural recomputation after the live scene changes topology."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--component-batch',action='store_true');parser.add_argument('--real-scene',action='store_true');args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from verify_protected_response import fixture
    from wp_vbd.hierarchical_response import HierarchicalVectorResponse
    from wp_vbd.data import State
    torch.set_num_threads(1);torch.manual_seed(83);torch.use_deterministic_algorithms(True)
    scene,state,_,_,relation,_,baseline=fixture()
    if args.real_scene:
        from wp_vbd.mixed_experiment import load_sample,select
        scene,states=load_sample(ROOT/'.local/coupling_v3/data/mixed_00.npz','cpu')
        state=select(states,slice(60,61))
        relation=.1*torch.randn(1,len(scene.layout.incidence),32,dtype=scene.mass.dtype);relation[...,27]=1
        baseline=torch.eye(6,dtype=scene.mass.dtype).expand(1,scene.n,6,6)
    if args.component_batch:
        scene.kind[scene.kind==3]=2
        scene.metadata['contract']='elastic_shape_contact_v33';scene.component_batch=True
    scene.object_id=torch.arange(scene.n)//6;scene.interaction_id=scene.object_id.clone();scene.topology_generation=0
    relation[...,9:18].abs_()
    dense=HierarchicalVectorResponse().to(relation.dtype).train();dense.compact_relations=True;dense.hierarchy.compact_relations=True
    with torch.no_grad():
        for head in dense.hierarchy.readout:head.weight.normal_(0,.01)
    recomputed=copy.deepcopy(dense);recomputed.encoder_checkpointing=True
    original_layout=scene.layout;outputs=[[],[]];inputs=[[],[]]
    for step in range(2):
        ids=torch.arange(len(original_layout.incidence)) if step==0 else torch.tensor([0,2,3,5,7,9])
        incidence=original_layout.incidence[ids]
        scene.layout=SimpleNamespace(incidence=incidence,relation_kind=original_layout.relation_kind[ids],
            slots=tuple((torch.where(incidence[:,i]>=0)[0],incidence[incidence[:,i]>=0,i]) for i in range(incidence.shape[1])))
        scene.topology_generation=step
        physical=torch.randn(1,scene.n,6,dtype=relation.dtype)*scene.dof
        for branch,network in enumerate((dense,recomputed)):
            tensors=[v.detach().clone().requires_grad_(True) for v in (state.x,state.q,state.v,state.omega,physical,baseline,relation[:,ids])]
            inputs[branch].append(tensors)
            result=network.encode(scene,State(*tensors[:4]),*tensors[4:],.01)
            outputs[branch].append(result)
    # Change the original scene again before any recomputation occurs.
    scene.layout=SimpleNamespace(incidence=original_layout.incidence[:0],relation_kind=original_layout.relation_kind[:0],slots=tuple((torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long)) for _ in original_layout.slots))
    scene.topology_generation=99
    for branch in range(2):sum(h.square().sum()+f.square().sum() for h,f in outputs[branch]).backward()
    maximum=0.
    atol,rtol=(2e-5,2e-4) if args.real_scene else (1e-10,1e-8)
    for left,right in zip(outputs[0],outputs[1]):
        for a,b in zip(left,right):torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    for name,p in dense.named_parameters():
        q=dict(recomputed.named_parameters())[name]
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)
            maximum=max(maximum,float((p.grad-q.grad).abs().max()))
    for old,new in zip(inputs[0],inputs[1]):
        for a,b in zip(old,new):
            assert (a.grad is None)==(b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    report={'status':'NEURAL_RECOMPUTATION_TOPOLOGY_SNAPSHOT_CPU_PASS','forward_invocations':2,
            'component_batch':args.component_batch,
            'scene_type':type(scene).__name__,'relation_counts':[len(original_layout.incidence),6],'live_scene_generation_at_backward':99,
            'maximum_parameter_gradient_difference':maximum,'all_output_and_input_gradients_match':True,
            'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Pure neural encode recomputation with two distinct hypergraphs and a later mutated scene. CPU synthetic equivalence; original full648 GPU training, history-rich and native tasks remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()

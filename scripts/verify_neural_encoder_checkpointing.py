"""Compare neural recomputation after the live scene changes topology."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--component-batch',action='store_true');parser.add_argument('--real-scene',action='store_true')
    parser.add_argument('--host-inputs',action='store_true',help='Compare checkpointing with and without exact CPU input staging')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--width',type=int,choices=(32,648),default=32);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from verify_protected_response import fixture
    from wp_vbd.hierarchical_response import HierarchicalVectorResponse
    from wp_vbd.data import State
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.manual_seed(83);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,12.)
    scene,state,_,_,relation,_,baseline=fixture()
    def move(value):
        if isinstance(value,torch.Tensor):return value.to(args.device)
        if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return type(value)(move(v) for v in value)
        if hasattr(value,'__dict__'):
            result=type(value).__new__(type(value));vars(result).update({k:move(v) for k,v in vars(value).items()});return result
        return value
    scene=move(scene);state=move(state);relation=move(relation);baseline=move(baseline)
    scene.device=torch.device(args.device)
    if args.real_scene:
        from wp_vbd.mixed_experiment import load_sample,select
        scene,states=load_sample(ROOT/'.local/coupling_v3/data/mixed_00.npz',args.device)
        state=select(states,slice(60,61))
        relation=.1*torch.randn(1,len(scene.layout.incidence),32,dtype=scene.mass.dtype,device=args.device);relation[...,27]=1
        baseline=torch.eye(6,dtype=scene.mass.dtype,device=args.device).expand(1,scene.n,6,6)
    if args.component_batch:
        scene.kind[scene.kind==3]=2
        scene.metadata['contract']='elastic_shape_contact_v33';scene.component_batch=True
    scene.object_id=torch.arange(scene.n,device=args.device)//6;scene.interaction_id=scene.object_id.clone();scene.topology_generation=0
    relation[...,9:18].abs_()
    architecture={'width':648,'hierarchy_heads':12,'hierarchy_encoder_layers':6,'hierarchy_decoder_layers':4} if args.width==648 else {}
    dtype=torch.float32 if args.device.startswith('cuda') else relation.dtype
    dense=HierarchicalVectorResponse(**architecture).to(device=args.device,dtype=dtype).train();dense.compact_relations=True;dense.hierarchy.compact_relations=True
    if args.host_inputs:dense.encoder_checkpointing=True
    with torch.no_grad():
        for head in dense.hierarchy.readout:head.weight.normal_(0,.01)
    recomputed=copy.deepcopy(dense);recomputed.encoder_checkpointing=True
    recomputed.checkpoint_inputs_on_cpu=args.host_inputs
    original_layout=scene.layout;outputs=[[],[]];inputs=[[],[]]
    for step in range(2):
        ids=torch.arange(len(original_layout.incidence),device=args.device) if step==0 else torch.tensor([0,2,3,5,7,9],device=args.device)
        incidence=original_layout.incidence[ids]
        scene.layout=SimpleNamespace(incidence=incidence,relation_kind=original_layout.relation_kind[ids],
            slots=tuple((torch.where(incidence[:,i]>=0)[0],incidence[incidence[:,i]>=0,i]) for i in range(incidence.shape[1])))
        scene.topology_generation=step
        physical=torch.randn(1,scene.n,6,dtype=relation.dtype,device=args.device)*scene.dof
        for branch,network in enumerate((dense,recomputed)):
            tensors=[v.detach().clone().requires_grad_(True) for v in (state.x,state.q,state.v,state.omega,physical,baseline,relation[:,ids])]
            inputs[branch].append(tensors)
            result=network.encode(scene,State(*tensors[:4]),*tensors[4:],.01)
            outputs[branch].append(result)
    # Change the original scene again before any recomputation occurs.
    scene.layout=SimpleNamespace(incidence=original_layout.incidence[:0],relation_kind=original_layout.relation_kind[:0],slots=tuple((torch.empty(0,dtype=torch.long,device=args.device),torch.empty(0,dtype=torch.long,device=args.device)) for _ in original_layout.slots))
    scene.topology_generation=99
    for branch in range(2):sum(h.square().sum()+f.square().sum() for h,f in outputs[branch]).backward()
    maximum=0.
    atol,rtol=(2e-5,2e-4) if args.real_scene else (1e-10,1e-8)
    for left,right in zip(outputs[0],outputs[1]):
        for a,b in zip(left,right):
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
            if args.host_inputs:assert torch.equal(a,b)
    for name,p in dense.named_parameters():
        q=dict(recomputed.named_parameters())[name]
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)
            if args.host_inputs:assert torch.equal(p.grad,q.grad),name
            maximum=max(maximum,float((p.grad-q.grad).abs().max()))
    for old,new in zip(inputs[0],inputs[1]):
        for a,b in zip(old,new):
            assert (a.grad is None)==(b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
                if args.host_inputs:assert torch.equal(a.grad,b.grad)
    if args.device.startswith('cuda'):budget.observe(force=True)
    report={'status':'CHECKPOINT_INPUT_HOST_STORAGE_EQUIVALENCE_PASS' if args.host_inputs else 'NEURAL_RECOMPUTATION_TOPOLOGY_SNAPSHOT_CPU_PASS','forward_invocations':2,
            'device':args.device,'neural_width':args.width,'neural_dtype':str(dtype),'host_checkpoint_inputs':args.host_inputs,
            'outputs_and_all_input_parameter_gradients_bitexact':args.host_inputs,
            'gpu_resource_budget':budget.report(),
            'component_batch':args.component_batch,
            'scene_type':type(scene).__name__,'relation_counts':[len(original_layout.incidence),6],'live_scene_generation_at_backward':99,
            'maximum_parameter_gradient_difference':maximum,'all_output_and_input_gradients_match':True,
            'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Pure neural encode recomputation/storage with two distinct hypergraphs and a later mutated scene. Exact host input staging is compared against the same checkpointed encoder. Full physics, production training and native tasks remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()

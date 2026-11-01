"""Verify hierarchy isolation, dynamic graphs, merge accounting and gradients."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from wp_vbd.heterogeneous_backbone import HeterogeneousBackbone,build_plan,merge_group
from wp_vbd.unified_graph import build_topology


def layout(incidence,kinds):
    return SimpleNamespace(incidence=incidence,relation_kind=kinds,
        slots=tuple((torch.where(incidence[:,slot]>=0)[0],incidence[incidence[:,slot]>=0,slot]) for slot in range(incidence.shape[1])))


def fixture(device):
    kind=torch.arange(65,device=device)%4;mobile=torch.arange(65,device=device)<64
    objects=torch.arange(65,device=device)//16;components=torch.arange(65,device=device)//32
    rows=[[start+i,start+(i+1)%16,-1,-1] for start in range(0,64,16) for i in range(16)]
    rows.extend([[0,1,16,17],[32,33,48,49],[4,64,-1,-1],[36,64,-1,-1],[2,34,-1,-1]])
    incidence=torch.tensor(rows,device=device);kinds=torch.arange(len(rows),device=device)%16
    graph=SimpleNamespace(n=65,kind=kind,movable=mobile,object_id=objects,interaction_id=components,layout=layout(incidence,kinds),topology_generation=0)
    dtype=torch.float64 if device=='cpu' else torch.float32
    data=[torch.randn(2,65,28,device=device,dtype=dtype)*.2,torch.randn(2,len(rows),8,device=device,dtype=dtype)*.1,
          torch.rand(2,len(rows),9,device=device,dtype=dtype),torch.randint(0,2,(2,len(rows),9),device=device).to(dtype),torch.ones(2,len(rows),device=device,dtype=dtype)]
    data[-1][:,-1]=0
    return graph,data


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cpu');parser.add_argument('--report',type=Path,default=ROOT/'reports/shared_hierarchy_v20/backbone_cpu.json');args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(839);torch.use_deterministic_algorithms(True)
    graph,data=fixture(args.device);tol=1e-10 if args.device=='cpu' else 5e-5
    model=HeterogeneousBackbone(maximum_super_tokens=8).to(device=args.device,dtype=data[0].dtype)
    plan=build_plan(graph,8)
    def run(g,values,p=None):return model(g,*values,plan=build_plan(g,8) if p is None else p)
    initial=run(graph,data,plan);assert torch.count_nonzero(initial)==0
    initial.sum().backward();initial_gradient=sum(float(p.grad.norm()) for p in model.readout.parameters());assert initial_gradient>0
    with torch.no_grad():
        for head in model.readout:head.weight.normal_(0,.02)
    model.zero_grad(set_to_none=True);base=run(graph,data,plan);base.square().mean().backward()
    gradients={name:float(parameter.grad.norm()) for name,parameter in model.named_parameters() if parameter.grad is not None}
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert all(any(value>0 for name,value in gradients.items() if name.startswith(prefix)) for prefix in ('tokenizers.0.','tokenizers.1.','tokenizers.2.','tokenizers.3.','encoder.0.','encoder.2.','decoder.1.','relation_condition.film.'))
    changed=[value.clone() for value in data];changed[0][:,32:64]+=3
    isolated=run(graph,changed,plan);isolation=float((isolated[:,:32]-base[:,:32]).abs().max());assert isolation<tol
    poison=[value.clone() for value in data]
    for value in poison:value[1]=float('nan')
    batch=run(graph,poison,plan);assert torch.equal(batch[0],base[0])
    masked=[value.clone() for value in data];masked[1][:,-1]=float('nan');masked[2][:,-1]=float('nan')
    masked[2][masked[3]==0]=float('nan');masked[0][:,64]=float('nan')
    padding=run(graph,masked,plan);assert torch.equal(padding,base)
    permutation=torch.randperm(graph.n,device=data[0].device);inverse=torch.argsort(permutation)
    moved=copy.copy(graph)
    for key in ('kind','movable','object_id','interaction_id'):setattr(moved,key,getattr(graph,key)[permutation])
    incidence=graph.layout.incidence;remapped=torch.where(incidence>=0,inverse[incidence.clamp_min(0)],-1)
    moved.layout=layout(remapped,graph.layout.relation_kind)
    values=[data[0][:,permutation],*data[1:]]
    permuted=run(moved,values)[:,inverse];permutation_error=float((base-permuted).abs().max());assert permutation_error<tol
    renamed=copy.copy(graph);renamed.object_id=torch.tensor([9,3,17,1,70],device=data[0].device)[graph.object_id]
    renamed.interaction_id=19-graph.interaction_id
    rename_error=float((run(renamed,data)-base).abs().max());assert rename_error<tol
    reorder=torch.randperm(len(incidence),device=data[0].device);reordered=copy.copy(graph);reordered.layout=layout(incidence[reorder],graph.layout.relation_kind[reorder])
    row_values=[data[0],*(value[:,reorder] for value in data[1:])]
    relation_order_error=float((run(reordered,row_values)-base).abs().max());assert relation_order_error<tol
    potential=data[-1][0].bool()
    topology=build_topology(graph.kind,graph.movable,graph.object_id,graph.layout.incidence,graph.layout.relation_kind,potential_active=potential)
    topology.validate_active(data[-1])
    topology_error=float((run(topology,data)-base).abs().max());assert topology_error<tol
    activated=data[-1].clone();activated[:,-1]=1
    try:topology.validate_active(activated)
    except ValueError:pass
    else:raise AssertionError('An unrepresented potential contact was accepted')
    packed_incidence=torch.cat((incidence,torch.where(incidence>=0,incidence+graph.n,-1)))
    packed=build_topology(graph.kind.repeat(2),graph.movable.repeat(2),graph.object_id.repeat(2),packed_incidence,graph.layout.relation_kind.repeat(2),batch_id=torch.arange(2,device=data[0].device).repeat_interleave(graph.n),potential_active=potential.repeat(2))
    packed_values=[torch.cat((value[:1],value[:1]),1) for value in data]
    packed_out=run(packed,packed_values)
    packed_error=max(float((packed_out[:,:graph.n]-base[:1]).abs().max()),float((packed_out[:,graph.n:]-base[:1]).abs().max()));assert packed_error<tol
    connected=copy.copy(graph);connected.interaction_id=torch.zeros_like(graph.interaction_id);connected.topology_generation=1
    try:run(connected,data,plan)
    except ValueError:pass
    else:raise AssertionError('Stale dynamic topology plan accepted')
    joined=[value.clone() for value in data];joined[-1][:,-1]=1
    other=[value.clone() for value in joined];other[0][:,32:64]+=3
    coupling=float((run(connected,joined)[:,:32]-run(connected,other)[:,:32]).abs().max());assert coupling>1e-6
    raw=torch.randn(2,13,32,device=data[0].device,dtype=data[0].dtype);sizes=torch.rand(2,13,1,device=data[0].device,dtype=raw.dtype)+.1
    merged,mass=merge_group(raw,sizes,3)
    accounting=float(((raw*sizes).sum(1)-(merged*mass).sum(1)).abs().max());assert accounting<tol
    projection=torch.sin(torch.arange(1,33,device=raw.device,dtype=raw.dtype))
    tied=raw.new_zeros(1,4,32);tied[0,:,0]=projection[1]*raw.new_tensor([1,-1,2,-2]);tied[0,:,1]=-projection[0]*raw.new_tensor([1,-1,2,-2])
    weights=raw.new_tensor([1,3,2,4])[None,:,None];order=torch.tensor([3,1,0,2],device=raw.device)
    first,first_mass=merge_group(tied,weights,1);second,second_mass=merge_group(tied[:,order],weights[:,order],1)
    tie_error=max(float((first-second).abs().max()),float((first_mass-second_mass).abs().max()));assert tie_error<tol
    # Profile the backbone on a 2500-node single cloth-sized component.
    n=2500;large=SimpleNamespace(n=n,kind=torch.ones(n,device=data[0].device,dtype=torch.long),movable=torch.ones(n,device=data[0].device,dtype=torch.bool),object_id=torch.zeros(n,device=data[0].device,dtype=torch.long),interaction_id=torch.zeros(n,device=data[0].device,dtype=torch.long),topology_generation=0)
    incidence=torch.stack((torch.arange(n-1,device=data[0].device),torch.arange(1,n,device=data[0].device)),-1)
    large.layout=layout(incidence,torch.ones(n-1,device=data[0].device,dtype=torch.long))
    values=[torch.randn(1,n,28,device=data[0].device,dtype=data[0].dtype),torch.randn(1,n-1,8,device=data[0].device,dtype=data[0].dtype),torch.rand(1,n-1,9,device=data[0].device,dtype=data[0].dtype),torch.ones(1,n-1,9,device=data[0].device,dtype=data[0].dtype),torch.ones(1,n-1,device=data[0].device,dtype=data[0].dtype)]
    large_plan=build_plan(large,128)
    with torch.no_grad():
        model(large,*values,plan=large_plan)
        if args.device!='cpu':torch.cuda.synchronize()
        start=time.perf_counter();out=model(large,*values,plan=large_plan)
        if args.device!='cpu':torch.cuda.synchronize()
        milliseconds=(time.perf_counter()-start)*1000
    assert torch.isfinite(out).all()
    report={'status':'PASS','device':args.device,'parameters':sum(p.numel() for p in model.parameters()),'zero_readout_exact':True,'initial_readout_gradient_norm':initial_gradient,'all_four_tokenizers_and_shared_blocks_receive_gradients':True,'component_isolation_error':isolation,'batch_nan_isolation_exact':True,'static_world_and_inactive_padding_exact':True,'permutation_error':permutation_error,'object_and_component_renumber_error':rename_error,'relation_order_error':relation_order_error,'unified_topology_error':topology_error,'packed_ragged_batch_error':packed_error,'new_contact_requires_potential_graph_update':True,'dynamic_contact_connection_changes_response':coupling,'stale_topology_rejected':True,'merge_weighted_sum_error':accounting,'equal_score_unequal_features_merge_permutation_error':tie_error,'large_probe':{'nodes':n,'super_tokens':large_plan.components[0].coarse_count,'backbone_forward_ms':milliseconds,'physical_solver_timing_included':False},'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('heterogeneous_backbone.py','unified_graph.py')},'scope':'Backbone and synthetic hypergraph verification, not dynamics/geometry admission for reserved relation types or all-demo training.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);(args.report.parent/'.gitignore').write_text('*.log\n*.npz\n');args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

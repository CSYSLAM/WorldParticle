"""Check both local message sweeps against the original dense encoder."""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--duty-cycle',type=float,default=.25)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if not 0<args.duty_cycle<=1:parser.error('Duty cycle in (0,1] required')
    import torch
    from torch.utils.checkpoint import checkpoint
    from wp_vbd.protected_response import InvariantPortResponse
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(208)
    budget=GpuBudget(args.device,12.);begin=time.perf_counter();records=[]
    try:
        for width in (32,648):
            for dtype in (torch.float32,torch.float64):
                for count in (0,257):
                    for host in (False,True):
                        for outer in (False,True):
                            nodes=37;batch=2;original=InvariantPortResponse(width).to(dtype=dtype)
                            data=[torch.randn(batch,nodes,width,dtype=dtype),torch.randn(batch,count,19,dtype=dtype),torch.rand(batch,count,dtype=dtype)]
                            positions=tuple((torch.arange(count)[slot::4],torch.randint(nodes,((count-slot+3)//4,))) for slot in range(4))
                            positions+=((torch.arange(count),torch.randint(nodes,(count,))),)
                            mobile=torch.rand(nodes)>.2;coefficient=torch.randn(batch,nodes,width,dtype=dtype)
                            def run(device,kind,streamed,external):
                                model=deepcopy(original).to(device=device,dtype=kind).train()
                                model.relation_chunk_rows=128;model.checkpoint_inputs_on_cpu=host
                                inputs=[v.to(device=device,dtype=kind).detach().requires_grad_(True) for v in data]
                                slots=tuple((r.to(device),i.to(device)) for r,i in positions);movable=mobile.to(device)
                                denominator=torch.zeros(count,device=device,dtype=kind)
                                for rows,ids in slots:denominator=denominator.index_add(0,rows,torch.ones(len(rows),device=device,dtype=kind))
                                def evaluate(node,features,active):
                                    h=node;initial=h;degree=h.new_zeros(batch,nodes)
                                    for rows,ids in slots:degree=degree.index_add(1,ids,active[:,rows])
                                    for sweep in range(2):
                                        if streamed:gathered=model.stream_local_messages(h,features,active,denominator,slots)
                                        else:
                                            pooled=h.new_zeros(batch,count,width)
                                            for rows,ids in slots:pooled=pooled.index_add(1,rows,h[:,ids])
                                            message=model.message(torch.cat((pooled/denominator.clamp_min(1)[None,:,None],features),-1))*active[...,None]
                                            gathered=torch.zeros_like(h)
                                            for rows,ids in slots:gathered=gathered.index_add(1,ids,message[:,rows])
                                        updated=h+model.update(torch.cat((h,gathered/degree.clamp_min(1)[...,None]),-1))
                                        h=torch.where(movable[None,:,None],updated,initial)
                                    return h
                                result=checkpoint(evaluate,*inputs,use_reentrant=False) if external else evaluate(*inputs)
                                (torch.tanh(result)*coefficient.to(device=device,dtype=kind)).sum().div(max(1,count)).backward()
                                return result.detach().cpu(),[None if g is None else g.detach().cpu() for g in [*[v.grad for v in inputs],*[p.grad for p in model.parameters()]]]
                            dense=run(args.device,dtype,False,outer);streamed=run(args.device,dtype,True,outer);truth=run('cpu',torch.float64,False,False)
                            maximum=0.
                            for index,(left,right,reference) in enumerate(zip((dense[0],*dense[1]),(streamed[0],*streamed[1]),(truth[0],*truth[1]))):
                                if reference is None:assert left is None and right is None;continue
                                assert left is not None and right is not None
                                if not reference.numel():assert not left.numel() and not right.numel();continue
                                for value in (left,right):
                                    assert torch.isfinite(value).all();difference=value.double()-reference
                                    relative=float(difference.norm()/reference.norm().clamp_min(1e-12))
                                    normalized=float(difference.abs().max()/reference.abs().max().clamp_min(1e-12))
                                    maximum=max(maximum,relative,normalized)
                                    assert max(relative,normalized)<(2e-5 if dtype==torch.float32 else 2e-10),(width,dtype,count,host,outer,index,relative,normalized)
                            records.append({'width':width,'dtype':str(dtype),'rows':count,'host_node_shared_once':host,'outer_checkpoint':outer,
                                'local_sweeps':2,'forward_bitexact':torch.equal(dense[0],streamed[0]),'maximum_output_input_parameter_fp64_oracle_error':maximum})
                            del dense,streamed,truth
        if args.device.startswith('cuda'):torch.cuda.synchronize();budget.observe(force=True)
        result={'status':'BOTH_LOCAL_RELATION_SWEEPS_STREAMING_FORWARD_AND_FULL_VJP_PASS','device':args.device,'cases':records,
            'gpu_resource_budget':budget.report(),'new_optimizer_updates':0,'new_training_admissions':0,
            'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('protected_response.py','hierarchical_response.py','heterogeneous_backbone.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Both original local message/update sweeps, complete648 channels and original denominator/active algebra; output, initial node, relation, active and all used/unused parameter gradients compared with independent dense FP64. Empty relations, prescribed nodes, host sharing and outer checkpoint covered. Original physical guards and model weights unchanged; full physical CUDA phases remain separate.'}
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'status':result['status'],'device':args.device,'cases':len(records),'max_oracle_error':max(r['maximum_output_input_parameter_fp64_oracle_error'] for r in records)}),flush=True)
    finally:
        if args.device.startswith('cuda'):
            gc.collect();torch.cuda.empty_cache();remaining=(time.perf_counter()-begin)*(1/args.duty_cycle-1)
            while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration


if __name__=='__main__':main()

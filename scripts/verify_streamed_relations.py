"""Compare complete relation-row streaming to the original dense neural map."""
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
    from wp_vbd.heterogeneous_backbone import HeterogeneousBackbone,relation_members
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(203)
    budget=GpuBudget(args.device,12.);begin=time.perf_counter();records=[]
    try:
        for width in (32,648):
            for dtype in (torch.float32,torch.float64):
                for count in (0,257):
                    for host in (False,True):
                        for outer in (False,True):
                            nodes=37;batch=2;bound=128
                            original=HeterogeneousBackbone(width,4 if width==32 else 12,0,0).to(dtype=dtype)
                            data=[torch.randn(batch,nodes,width,dtype=dtype),torch.randn(batch,count,8,dtype=dtype),torch.randn(batch,count,9,dtype=dtype)]
                            masks=torch.rand(batch,count,9)>.2;active=torch.rand(batch,count)>.15
                            kinds=torch.randint(16,(count,));movable=torch.rand(nodes)>.2
                            slots=tuple((torch.arange(count)[slot::4],torch.randint(nodes,((count-slot+3)//4,))) for slot in range(4))
                            slots+=((torch.arange(count),torch.randint(nodes,(count,))),)
                            coefficient=torch.randn(batch,nodes,width,dtype=dtype)
                            def run(device,kind,streamed,external):
                                model=deepcopy(original).to(device=device,dtype=kind).train()
                                model.relation_condition.checkpoint_rows=bound if streamed else 0
                                model.relation_condition.checkpoint_inputs_on_cpu=host
                                inputs=[value.to(device=device,dtype=kind).detach().requires_grad_(True) for value in data]
                                positions=tuple((r.to(device),i.to(device)) for r,i in slots)
                                enabled=active.to(device);mm=masks.to(device=device,dtype=kind)
                                row_kinds=kinds.to(device);mobile=movable.to(device);events=[]
                                original_chunk=model._relation_chunk
                                def observe(node,rf,*values):events.append(rf.shape[1]);return original_chunk(node,rf,*values)
                                model._relation_chunk=observe
                                def evaluate(node,rf,material):
                                    h=node*mobile[None,:,None]
                                    rf=torch.where(enabled[...,None],rf,0.)
                                    material=torch.where(enabled[...,None]&mm.bool(),material,0.)
                                    mask=torch.where(enabled[...,None],mm,0.)
                                    if streamed:
                                        return model.stream_relation_messages(h,rf,material,mask,enabled,row_kinds,positions,mobile)
                                    row=model.relation_state(rf)+model.relation_kind(row_kinds)[None]
                                    members=relation_members(h,positions,count)
                                    denominator=h.new_zeros(count,1)
                                    for rows,ids in positions:denominator=denominator.index_add(0,rows,mobile[ids,None].to(kind))
                                    row=row+model.relation_members(members/denominator.clamp_min(1)[None])
                                    row=model.relation_condition(row,torch.cat((material,mask),-1))
                                    message=torch.zeros_like(h)
                                    for rows,ids in positions:
                                        message=message.index_add(1,ids,torch.where(enabled[:,rows,None],row[:,rows],0.))
                                    return message
                                try:
                                    result=checkpoint(evaluate,*inputs,use_reentrant=False) if external else evaluate(*inputs)
                                    forward_events=events.copy()
                                    (torch.tanh(result)*coefficient.to(device=device,dtype=kind)).sum().div(max(1,count)).backward()
                                    gradients=[value.grad for value in inputs]+[p.grad for p in model.parameters()]
                                    if streamed:
                                        assert sum(forward_events)==count and max(events,default=0)<=bound
                                    return result.detach().cpu(),[None if g is None else g.detach().cpu() for g in gradients],forward_events
                                finally:del model._relation_chunk
                            dense=run(args.device,dtype,False,outer);streamed=run(args.device,dtype,True,outer)
                            truth=run('cpu',torch.float64,False,False);maximum=0.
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
                            records.append({'width':width,'dtype':str(dtype),'rows':count,'host_checkpoint_inputs':host,'outer_checkpoint':outer,
                                'complete_forward_chunk_rows':streamed[2],'forward_bitexact':torch.equal(dense[0],streamed[0]),
                                'maximum_output_input_parameter_fp64_oracle_error':maximum})
                            del dense,streamed,truth
        if args.device.startswith('cuda'):torch.cuda.synchronize();budget.observe(force=True)
        result={'status':'COMPLETE_RELATION_ROW_STREAMING_FORWARD_AND_FULL_VJP_PASS','device':args.device,'cases':records,
            'gpu_resource_budget':budget.report(),'new_optimizer_updates':0,'new_training_admissions':0,
            'backbone_sha256':hashlib.sha256((ROOT/'src/wp_vbd/heterogeneous_backbone.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Complete original relation state/embedding/member linear/FiLM/FFN/message algebra, bounded128 rows, full648 channels. All output, node/relation/material inputs and used/unused parameter gradients compared to independent dense FP64. Reduction association may change FP32 bits. No physical guard, dataset or model architecture changed; actual full rollers CUDA windows remain required.'}
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'status':result['status'],'device':args.device,'cases':len(records),'max_oracle_error':max(r['maximum_output_input_parameter_fp64_oracle_error'] for r in records)}),flush=True)
    finally:
        if args.device.startswith('cuda'):
            gc.collect();torch.cuda.empty_cache();remaining=(time.perf_counter()-begin)*(1/args.duty_cycle-1)
            while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration


if __name__=='__main__':main()

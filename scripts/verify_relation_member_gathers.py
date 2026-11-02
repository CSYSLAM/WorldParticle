"""Compare bounded incidence gathers with the original dense forward/VJP."""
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
    if not 0<args.duty_cycle<=1:parser.error('Duty cycle must be in (0,1]')
    import torch
    from torch.utils.checkpoint import checkpoint
    from wp_vbd.heterogeneous_backbone import relation_members
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(197)
    budget=GpuBudget(args.device,12.);begin=time.perf_counter();records=[]
    try:
        for width in (32,648):
            for dtype in (torch.float32,torch.float64):
                for count in (0,19,1031):
                    for outer in (False,True):
                        for host in (False,True):
                            batch=2;nodes=37
                            original=torch.nn.Sequential(torch.nn.Linear(17,width),torch.nn.Tanh()).to(dtype=dtype)
                            after=torch.nn.Linear(width,7).to(dtype=dtype)
                            features=torch.randn(batch,nodes,17,dtype=dtype)
                            coefficient=torch.randn(batch,count,7,dtype=dtype)
                            slots=tuple((torch.arange(count)[slot::4].repeat(1),torch.randint(nodes,((count-slot+3)//4,)))
                                        for slot in range(4))
                            # Add a second ordered incidence slot for all rows,
                            # exercising cross-slot sums and repeated node IDs.
                            slots=slots+((torch.arange(count),torch.randint(nodes,(count,))),)
                            def run(device,kind,bound,checkpointed,save_host):
                                first=deepcopy(original).to(device=device,dtype=kind)
                                last=deepcopy(after).to(device=device,dtype=kind)
                                x=features.to(device=device,dtype=kind).detach().requires_grad_(True)
                                positions=tuple((r.to(device),i.to(device)) for r,i in slots)
                                def evaluate(value):
                                    h=first(value)
                                    summed=relation_members(h,positions,count,chunk_rows=bound)
                                    return last(torch.tanh(summed))
                                if checkpointed:
                                    if save_host:
                                        with torch.autograd.graph.save_on_cpu(pin_memory=False):
                                            result=checkpoint(evaluate,x,use_reentrant=False)
                                    else:result=checkpoint(evaluate,x,use_reentrant=False)
                                else:result=evaluate(x)
                                objective=(result*coefficient.to(device=device,dtype=kind)).sum()/max(1,count)
                                objective.backward()
                                gradients=[x.grad,*[p.grad for p in first.parameters()],*[p.grad for p in last.parameters()]]
                                return result.detach().cpu(),[None if g is None else g.detach().cpu() for g in gradients]
                            dense=run(args.device,dtype,0,outer,host)
                            bounded=run(args.device,dtype,17,outer,host)
                            reference=run('cpu',torch.float64,0,False,False)
                            assert torch.equal(dense[0],bounded[0]),(width,dtype,count,outer,host,'forward')
                            maximum=0.;all_exact=True
                            for left,right,truth in zip(dense[1],bounded[1],reference[1]):
                                if truth is None:
                                    assert left is None and right is None;continue
                                assert left is not None and right is not None
                                assert torch.isfinite(left).all() and torch.isfinite(right).all()
                                all_exact=all_exact and torch.equal(left,right)
                                for value in (left,right):
                                    difference=value.double()-truth
                                    relative=float(difference.norm()/truth.norm().clamp_min(1e-12))
                                    normalized=float(difference.abs().max()/truth.abs().max().clamp_min(1e-12))
                                    maximum=max(maximum,relative,normalized)
                                    assert max(relative,normalized)<(2e-5 if dtype==torch.float32 else 1e-11),(width,dtype,count,outer,host,relative,normalized)
                            records.append({'width':width,'dtype':str(dtype),'rows':count,'outer_checkpoint':outer,
                                'checkpoint_inputs_on_cpu':host,'forward_bitexact':True,'all_input_parameter_gradients_bitexact':all_exact,
                                'maximum_fp64_oracle_relative_l2_or_normalized_max_error':maximum})
                            del dense,bounded,reference
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        result={'status':'RELATION_MEMBER_GATHER_FORWARD_AND_FULL_VJP_PASS','device':args.device,'cases':records,
            'gpu_resource_budget':budget.report(),'new_optimizer_updates':0,'new_training_admissions':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'backbone_sha256':hashlib.sha256((ROOT/'src/wp_vbd/heterogeneous_backbone.py').read_bytes()).hexdigest(),
            'scope':'Pure original ordered slot sums with bounded gathers and in-place accumulation before consumption; exact forward, input/upstream/downstream parameter VJPs against independent FP64. No physical candidate, model width or weight changes. Full rollers phases and training require separate evidence.'}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'status':result['status'],'device':args.device,'cases':len(records),
            'maximum_oracle_error':max(r['maximum_fp64_oracle_relative_l2_or_normalized_max_error'] for r in records)}),flush=True)
    finally:
        if args.device.startswith('cuda'):
            gc.collect();torch.cuda.empty_cache()
            remaining=(time.perf_counter()-begin)*(1/args.duty_cycle-1)
            while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration


if __name__=='__main__':main()

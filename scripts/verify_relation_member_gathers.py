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
    from wp_vbd.heterogeneous_backbone import relation_members,relation_messages
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(197)
    budget=GpuBudget(args.device,12.);begin=time.perf_counter();records=[]
    try:
        for width in (32,648):
            for dtype in (torch.float32,torch.float64):
                for stage,count in ((stage,count) for stage in ('members','messages') for count in (0,19,1031)):
                    for outer in (False,True):
                        for host in (False,True):
                            batch=2;nodes=37
                            original=torch.nn.Sequential(torch.nn.Linear(17,width),torch.nn.Tanh()).to(dtype=dtype)
                            after=torch.nn.Linear(width,7).to(dtype=dtype)
                            features=torch.randn(batch,nodes if stage=='members' else count,17,dtype=dtype)
                            coefficient=torch.randn(batch,count if stage=='members' else nodes,7,dtype=dtype)
                            active=torch.rand(batch,count)>.2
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
                                    if stage=='members':summed=relation_members(h,positions,count,chunk_rows=bound)
                                    elif bound:summed=relation_messages(h,positions,nodes,active.to(device),chunk_rows=bound)
                                    else:
                                        # Independent original per-slot expression,
                                        # including gather-then-mask and duplicate IDs.
                                        summed=h.new_zeros(batch,nodes,width)
                                        for rows,ids in positions:
                                            summed=summed.index_add(1,ids,torch.where(active.to(device)[:,rows,None],h[:,rows],0.))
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
                                if not truth.numel():
                                    assert not left.numel() and not right.numel();continue
                                for value in (left,right):
                                    difference=value.double()-truth
                                    relative=float(difference.norm()/truth.norm().clamp_min(1e-12))
                                    normalized=float(difference.abs().max()/truth.abs().max().clamp_min(1e-12))
                                    maximum=max(maximum,relative,normalized)
                                    assert max(relative,normalized)<(2e-5 if dtype==torch.float32 else 1e-11),(width,dtype,count,outer,host,relative,normalized)
                            records.append({'operator':stage,'width':width,'dtype':str(dtype),'rows':count,'outer_checkpoint':outer,
                                'checkpoint_inputs_on_cpu':host,'forward_bitexact':True,'all_input_parameter_gradients_bitexact':all_exact,
                                'maximum_fp64_oracle_relative_l2_or_normalized_max_error':maximum})
                            del dense,bounded,reference
        probe=torch.randn(1,5,3,device=args.device,dtype=torch.float64,requires_grad=True)
        slots=((torch.arange(7,device=args.device),torch.tensor([0,1,2,1,4,0,3],device=args.device)),)
        operation=lambda value:relation_members(value,slots,7,chunk_rows=3)
        assert torch.autograd.gradcheck(operation,(probe,),eps=1e-6,atol=1e-7,rtol=1e-5)
        assert torch.autograd.gradgradcheck(operation,(probe,),eps=1e-6,atol=1e-7,rtol=1e-5)
        probe=torch.randn(1,7,3,device=args.device,dtype=torch.float64,requires_grad=True)
        active=torch.tensor([[True,False,True,True,False,True,True]],device=args.device)
        operation=lambda value:relation_messages(value,slots,5,active,chunk_rows=3)
        assert torch.autograd.gradcheck(operation,(probe,),eps=1e-6,atol=1e-7,rtol=1e-5)
        assert torch.autograd.gradgradcheck(operation,(probe,),eps=1e-6,atol=1e-7,rtol=1e-5)
        saved=[]
        def pack(value):saved.append({'dtype':str(value.dtype),'elements':value.numel()});return value
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
            relation_messages(probe,slots,5,active,chunk_rows=3).sum().backward()
        assert saved and all(value['dtype'] in ('torch.int64','torch.bool') for value in saved)
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        result={'status':'RELATION_MEMBER_GATHER_FORWARD_AND_FULL_VJP_PASS','device':args.device,'cases':records,
            'gpu_resource_budget':budget.report(),'finite_difference_gradcheck':True,'finite_difference_gradgradcheck':True,
            'bounded_incidence_saved_tensors':saved,'wide_float_feature_saved_tensors':0,
            'new_optimizer_updates':0,'new_training_admissions':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'backbone_sha256':hashlib.sha256((ROOT/'src/wp_vbd/heterogeneous_backbone.py').read_bytes()).hexdigest(),
            'scope':'Both incidence directions with explicit sparse-transpose VJP; saved indices/masks only. Original ordered forward reductions and input/upstream/downstream parameter gradients against independent FP64, plus first/second finite differences. No physical candidate, model width or weight changes. Full rollers phases and training require separate evidence.'}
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

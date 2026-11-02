"""Compare nested pure attention checkpoints, including host-restored layouts."""
import argparse
import copy
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu');parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from torch.utils.checkpoint import checkpoint
    from wp_vbd.heterogeneous_backbone import AttentionBlock
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.manual_seed(189);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,12.);cases=[]
    for width in (32,648):
        dtype=torch.float64 if width==32 else torch.float32
        dense=AttentionBlock(width,4 if width==32 else 12).to(device=args.device,dtype=dtype).train()
        bounded=copy.deepcopy(dense);bounded.checkpoint_block=True
        assert dense.state_dict().keys()==bounded.state_dict().keys()
        for shared_input in (False,True):
            for outer in (False,True):
                for host in (False,True):
                    begin=time.perf_counter();bounded.checkpoint_inputs_on_cpu=host
                    dense.zero_grad(set_to_none=True);bounded.zero_grad(set_to_none=True)
                    # Deliberately strided across batch. Host staging makes
                    # these contiguous, which previously changed Linear's
                    # checkpoint tensor ordering for the relation operator.
                    query=torch.randn(2,23,width,device=args.device,dtype=dtype)[:,2:19]
                    context=query if shared_input else torch.randn(2,11,width,device=args.device,dtype=dtype)[:,2:7]
                    sizes=torch.rand(2,len(context[0])+3,1,device=args.device,dtype=dtype)[:,:len(context[0])]+.1
                    inputs=[];outputs=[];calls=[]
                    handle=bounded.query_norm.register_forward_pre_hook(lambda module,values:calls.append(values[0].is_contiguous()))
                    for network in (dense,bounded):
                        q=query.detach().requires_grad_();c=q if shared_input else context.detach().requires_grad_()
                        inputs.append((q,c))
                        storage=torch.autograd.graph.save_on_cpu(pin_memory=False) if host else nullcontext()
                        with storage:result=checkpoint(network,q,c,sizes,use_reentrant=False) if outer else network(q,c,sizes)
                        outputs.append(result)
                    before=len(calls)
                    for result in outputs:result.square().sum().backward()
                    handle.remove();assert len(calls)>before and all(calls)
                    bitexact=True;maximum={'output':0.,'input_gradient':0.,'parameter_gradient':0.}
                    squared={'input_gradient':[0.,0.],'parameter_gradient':[0.,0.]}
                    def compare(a,b,kind):
                        nonlocal bitexact
                        assert (a is None)==(b is None)
                        if a is None:return
                        assert torch.isfinite(a).all() and torch.isfinite(b).all()
                        torch.testing.assert_close(a,b,atol=1e-10 if width==32 else 2e-5,rtol=1e-9 if width==32 else 2e-4)
                        bitexact &= torch.equal(a,b)
                        maximum[kind]=max(maximum[kind],float((a-b).abs().max()))
                        if kind in squared:
                            squared[kind][0]+=float((a.double()-b.double()).square().sum());squared[kind][1]+=float(a.double().square().sum())
                    compare(outputs[0].detach(),outputs[1].detach(),'output')
                    for a,b in zip(inputs[0],inputs[1]):compare(a.grad,b.grad,'input_gradient')
                    slots=0
                    for (name,a),(other,b) in zip(dense.named_parameters(),bounded.named_parameters()):
                        assert name==other;compare(a.grad,b.grad,'parameter_gradient');slots+=1
                    relative={k:(v[0]/max(v[1],1e-60))**.5 for k,v in squared.items()}
                    assert all(v<(1e-9 if width==32 else 2e-5) for v in relative.values()),relative
                    with torch.no_grad():torch.testing.assert_close(dense(query,context,sizes),bounded(query,context,sizes),atol=1e-10 if width==32 else 2e-6,rtol=1e-9 if width==32 else 2e-5)
                    cases.append({'width':width,'shared_query_context_input':shared_input,'outer_encoder_checkpoint':outer,'host_inputs':host,
                        'source_query_noncontiguous':not query.is_contiguous(),'all_nested_query_layouts_contiguous':True,
                        'additional_recompute_calls':len(calls)-before,'parameter_gradient_slots':slots,'maximum_differences':maximum,
                        'relative_gradient_l2_errors':relative,'outputs_and_gradients_bitexact':bitexact})
                    del inputs,outputs,result,q,c,query,context,sizes
                    dense.zero_grad(set_to_none=True);bounded.zero_grad(set_to_none=True);gc.collect()
                    if args.device.startswith('cuda'):
                        budget.observe(force=True);torch.cuda.empty_cache()
                        remaining=(time.perf_counter()-begin)*3
                        while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration
        del dense,bounded;gc.collect()
    out={'status':'NESTED_ATTENTION_BLOCK_HOST_LAYOUT_AND_GRADIENT_EQUIVALENCE_PASS','device':args.device,'cases':cases,
         'gpu_resource_budget':budget.report(),'gpu_compute_window_duty_cycle':.25 if args.device.startswith('cuda') else None,
         'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/heterogeneous_backbone.py').read_bytes()).hexdigest(),
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
         'scope':'Pure attention-block recomputation with32/648 widths,shared/cross inputs,strided batch layouts and outer/host checkpoints. Same formulas and parameter shapes. Not full rollers, resource admission, native quality or realtime.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

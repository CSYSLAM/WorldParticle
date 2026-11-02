"""Compare bounded nested relation FFN checkpoints with the original formula."""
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu');parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from torch.utils.checkpoint import checkpoint
    from wp_vbd.heterogeneous_backbone import ConditionalFFN
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.manual_seed(187);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,12.);cases=[]
    for width in (32,648):
        dtype=torch.float64 if width==32 else torch.float32
        dense=ConditionalFFN(width,18).to(device=args.device,dtype=dtype).train()
        with torch.no_grad():
            dense.film[-1].weight.normal_(0,.01);dense.film[-1].bias.normal_(0,.01)
        bounded=copy.deepcopy(dense);bounded.checkpoint_rows=7 if width==32 else 32
        master=copy.deepcopy(dense).double() if dtype==torch.float32 else None
        assert dense.state_dict().keys()==bounded.state_dict().keys()
        for outer in (False,True):
            for host in (False,True):
                begin=time.perf_counter()
                bounded.checkpoint_inputs_on_cpu=host
                dense.zero_grad(set_to_none=True);bounded.zero_grad(set_to_none=True)
                if master is not None:master.zero_grad(set_to_none=True)
                outputs=[[],[]];inputs=[[],[]];calls=[];layouts=[]
                reference_outputs=[];reference_inputs=[]
                handle=bounded.film.register_forward_pre_hook(lambda module,values:calls.append(values[0].shape[1]))
                film_layout=bounded.film.register_forward_pre_hook(lambda module,values:layouts.append(values[0].is_contiguous()))
                norm_layout=bounded.norm.register_forward_pre_hook(lambda module,values:layouts.append(values[0].is_contiguous()))
                counts=(0,257,19)
                for count in counts:
                    raw=(torch.randn(2,count,width,device=args.device,dtype=dtype),torch.randn(2,count,18,device=args.device,dtype=dtype))
                    for branch,network in enumerate((dense,bounded)):
                        leaves=[v.detach().clone().requires_grad_() for v in raw];inputs[branch].append(leaves)
                        storage=torch.autograd.graph.save_on_cpu(pin_memory=False) if host else nullcontext()
                        with storage:
                            output=checkpoint(network,*leaves,use_reentrant=False) if outer else network(*leaves)
                        outputs[branch].append(output)
                    if master is not None:
                        leaves64=[v.detach().double().requires_grad_() for v in raw]
                        reference_inputs.append(leaves64);reference_outputs.append(master(*leaves64))
                forward_calls=list(calls)
                assert sum(forward_calls)==sum(counts) and max(forward_calls)<=bounded.checkpoint_rows
                for branch in range(2):sum(v.square().sum() for v in outputs[branch]).backward()
                if master is not None:sum(v.square().sum() for v in reference_outputs).backward()
                handle.remove();film_layout.remove();norm_layout.remove()
                assert len(calls)>len(forward_calls) and all(layouts)
                maximum={'output':0.,'input_gradient':0.,'parameter_gradient':0.};squared={'input_gradient':[0.,0.],'parameter_gradient':[0.,0.]};bitexact=True
                def compare(a,b,kind):
                    nonlocal bitexact
                    assert (a is None)==(b is None),kind
                    if a is None:return
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    if width==648 and kind=='parameter_gradient':
                        # Chunking changes the FP32 reduction grouping for a
                        # shared weight. Near-zero entries need a norm-scaled
                        # comparison; both paths also face the FP64 oracle.
                        scale=float(a.abs().max()) if a.numel() else 0.
                        assert float((a-b).abs().max())<=2e-5*max(scale,1e-30)
                    else:
                        torch.testing.assert_close(a,b,atol=1e-10 if width==32 else 2e-5,rtol=1e-9 if width==32 else 2e-4)
                    bitexact &= torch.equal(a,b)
                    if a.numel():maximum[kind]=max(maximum[kind],float((a-b).abs().max()))
                    if kind in squared:
                        squared[kind][0]+=float((a.double()-b.double()).square().sum())
                        squared[kind][1]+=float(a.double().square().sum())
                for old,new in zip(outputs[0],outputs[1]):compare(old.detach(),new.detach(),'output')
                for old,new in zip(inputs[0],inputs[1]):
                    for a,b in zip(old,new):compare(a.grad,b.grad,'input_gradient')
                gradient_slots=0
                for (name,a),(other,b) in zip(dense.named_parameters(),bounded.named_parameters()):
                    assert name==other;compare(a.grad,b.grad,'parameter_gradient');gradient_slots+=1
                relative={k:(v[0]/max(v[1],1e-60))**.5 for k,v in squared.items()}
                assert all(v<(1e-9 if width==32 else 2e-5) for v in relative.values()),relative
                oracle_errors={}
                if master is not None:
                    reference_parameters=dict(master.named_parameters())
                    for branch,(label,network) in enumerate((('dense',dense),('bounded',bounded))):
                        errors={'output':0.,'input_gradient':0.,'parameter_gradient':0.}
                        def check64(actual,reference,kind):
                            assert (actual is None)==(reference is None)
                            if actual is None or not actual.numel():return
                            difference=actual.double()-reference
                            relative_l2=float(difference.norm()/reference.norm().clamp_min(1e-30))
                            relative_max=float(difference.abs().max()/reference.abs().max().clamp_min(1e-30))
                            assert relative_l2<2e-5 and relative_max<2e-5,(label,kind,relative_l2,relative_max)
                            errors[kind]=max(errors[kind],relative_l2,relative_max)
                        for value,reference in zip(outputs[branch],reference_outputs):check64(value.detach(),reference.detach(),'output')
                        for leaves,leaves64 in zip(inputs[branch],reference_inputs):
                            for value,reference in zip(leaves,leaves64):check64(value.grad,reference.grad,'input_gradient')
                        for name,value in network.named_parameters():check64(value.grad,reference_parameters[name].grad,'parameter_gradient')
                        oracle_errors[label]=errors
                with torch.no_grad():
                    dense.eval();bounded.eval()
                    torch.testing.assert_close(dense(*inputs[0][1]),bounded(*inputs[1][1]),atol=1e-10 if width==32 else 2e-6,rtol=1e-9 if width==32 else 2e-5)
                    dense.train();bounded.train()
                cases.append({'width':width,'outer_encoder_checkpoint':outer,'host_checkpoint_inputs':host,
                    'relation_counts':list(counts),'chunk_rows':bounded.checkpoint_rows,'forward_row_calls':forward_calls,
                    'additional_recompute_calls':len(calls)-len(forward_calls),'gradient_slots':gradient_slots,
                    'maximum_differences':maximum,'relative_gradient_l2_errors':relative,'outputs_and_gradients_bitexact':bitexact,
                    'same_inputs_and_weights_fp64_oracle_errors':oracle_errors,
                    'model_state_keys_unchanged':True,'seconds':time.perf_counter()-begin})
                cases[-1]['chunked_no_grad_inference_outputs_compared']=True
                cases[-1]['all_checkpoint_chunk_input_layouts_contiguous']=True
                del outputs,inputs,leaves,output,raw,reference_outputs,reference_inputs
                dense.zero_grad(set_to_none=True);bounded.zero_grad(set_to_none=True);gc.collect()
                if args.device.startswith('cuda'):
                    budget.observe(force=True);torch.cuda.empty_cache()
                    remaining=(time.perf_counter()-begin)*3
                    while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration
        del dense,bounded,master;gc.collect()
    out={'status':'NESTED_RELATION_FFN_ROW_CHECKPOINT_EQUIVALENCE_PASS','device':args.device,'cases':cases,
        'gpu_resource_budget':budget.report(),'gpu_compute_window_duty_cycle':.25 if args.device.startswith('cuda') else None,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/heterogeneous_backbone.py').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,
        'scope':'Exact rowwise FiLM/FFN formula evaluated in checkpointed chunks, empty/uneven inputs,32/648 widths and nested outer checkpoint with optional host inputs. All output/input/parameter gradients compared; row GEMM/reduction grouping can change floating-point rounding. Not a dense official physics window or training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

"""Check inference precision scope, exceptions and unchanged stored weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from wp_vbd.neural_precision import NeuralPrecision
    torch.set_num_threads(1);torch.manual_seed(270)
    class Example(torch.nn.Module):
        def __init__(self):
            super().__init__();self.first=torch.nn.Linear(8,32);self.second=torch.nn.Linear(32,8);self.fail=False
        def forward(self,value):
            result=self.first(value)
            if self.fail:raise ValueError('Deliberate exception between projections')
            return self.second(torch.nn.functional.silu(result))
    network=Example().eval();original={k:v.detach().clone() for k,v in network.state_dict().items()};value=torch.randn(4,8)
    with torch.no_grad():expected=network(value)
    normal=NeuralPrecision(network,'fp32','cpu')
    with torch.no_grad():assert torch.equal(expected,network(value))
    normal.close();policy=NeuralPrecision(network,'bf16','cpu')
    policy.verify_physical_boundary()
    with torch.no_grad():
        assert not torch.is_autocast_enabled('cpu');actual=network(value)
        assert actual.dtype==torch.float32 and not torch.is_autocast_enabled('cpu')
        with torch.autocast('cpu',dtype=torch.bfloat16):
            network(value);assert torch.is_autocast_enabled('cpu')
        assert not torch.is_autocast_enabled('cpu')
        network.fail=True
        try:network(value)
        except ValueError:pass
        else:raise AssertionError('Exception canary did not execute')
        assert not torch.is_autocast_enabled('cpu') and not policy.stack;network.fail=False
    refusals=[]
    for mode in ('gradient_enabled','training_mode'):
        network.train(mode=='training_mode')
        try:
            with torch.set_grad_enabled(mode=='gradient_enabled'):network(value)
        except RuntimeError as error:refusals.append({'case':mode,'failure':str(error)})
        else:raise AssertionError('Inference policy accepted training')
        assert not torch.is_autocast_enabled('cpu') and not policy.stack
    with torch.autocast('cpu',dtype=torch.bfloat16):
        try:policy.verify_physical_boundary()
        except RuntimeError as error:refusals.append({'case':'autocast_at_physical_boundary','failure':str(error)})
        else:raise AssertionError('Physical boundary accepted autocast')
    policy.verify_physical_boundary();policy.close();network.eval()
    with torch.no_grad():assert torch.equal(expected,network(value))
    assert all(torch.equal(original[k],v) for k,v in network.state_dict().items())
    stats=policy.report();assert stats['observed_bf16_linear_outputs']>0
    result={'status':'NEURAL_BF16_SCOPE_EXCEPTION_AND_FP32_RESTORATION_CPU_VERIFIED','policy':stats,'refusals':refusals,
        'all_original_weights_unchanged':True,'default_fp32_and_post_cleanup_outputs_bitwise_equal':True,
        'new_optimizer_updates':0,'new_training_admissions':0,'new_GPU_jobs':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/neural_precision.py').read_bytes()).hexdigest(),
        'scope':'Small explicit ABI/exception canaries only. Actual complete shared-network arithmetic, trajectory quality, device performance and CUDA budgets require independent native runs.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

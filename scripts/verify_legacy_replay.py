"""Keep the coupled live default and its physical-only wrapper reproducible."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from wp_vbd.mixed_experiment import configure,load_sample,rollout,select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=ROOT/'reports/rod_flexure_v15/legacy_replay_verification.json')
    args=parser.parse_args();sys.modules['newton']=None
    path=ROOT/'checkpoints/mixed_conditioned_v4/shared.pt'
    stored=torch.load(path,weights_only=True);configure(stored['config'])
    model=MixedSolver(stored['config']['model']).cuda().eval();model.load_state_dict(stored['model'])
    scene,states=load_sample(ROOT/'.local/coupling_v3/data/mixed_09.npz')
    sequence,accepted=rollout(model,scene,states,stored['config'],steps=240)
    assert accepted and len(sequence)==241
    original=ROOT/'reports/rod_cycle_v10/legacy_regression/00_mixed_09_prediction.npz'
    with np.load(original,allow_pickle=False) as baseline:
        differences={key:float(np.abs(torch.cat([getattr(state,key) for state in sequence]).cpu().numpy()-baseline[key]).max()) for key in ('x','q','v','omega')}
    assert all(error==0 for error in differences.values()),differences
    class Physical(torch.nn.Module):
        def forward(self,*inputs,**kwargs):return model(*inputs,learned=False,**kwargs)
    first=select(states,slice(0,1))
    graph=CapturedStepper(Physical(),scene,first,stored['config']['dt'])
    captured,diagnostic=graph.step(first)
    with torch.no_grad():eager,_=model(scene,first,stored['config']['dt'],learned=False)
    error=max(float((getattr(captured,key)-getattr(eager,key)).abs().max()) for key in ('x','q','v','omega'))
    assert bool(diagnostic['accepted'].all()) and error<2e-5,error
    result={'status':'PASS','checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'steps':240,'maximum_difference_from_saved_baseline':differences,'legacy_physical_wrapper_cuda_vs_eager_difference':error,'newton_import_blocked':True,'runtime_sha256':hashlib.sha256((ROOT/'src/wp_vbd/runtime.py').read_bytes()).hexdigest(),'baseline_snapshot_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'scope':'Existing coupled default regression only; not new rod task or all-demo quality acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

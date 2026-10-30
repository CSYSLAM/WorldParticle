"""Validation-only branch ablation; this does not select on frozen tests."""

import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from wp_vbd.mixed_experiment import load_sample,select,configure
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def main():
    config=json.loads((ROOT/'configs/mixed_response_v1.json').read_text());configure(config);sys.modules['newton']=None
    checkpoint=torch.load(ROOT/config['checkpoint_dir']/'shared.pt',weights_only=True)
    scene,states=load_sample(ROOT/config['data_dir']/'mixed_08.npz');records=[]
    for mode in ['full','local_gain','no_coarse','relation_only']:
        model=MixedSolver(checkpoint['config']['model']).cuda().eval();model.load_state_dict(checkpoint['model']);model.response.ablation=mode
        current=select(states,slice(0,1));graph=CapturedStepper(model,scene,current,config['dt']);trajectory=[current.x];accepted=True;start=time.perf_counter()
        for _ in range(240):
            candidate,d=graph.step(current)
            if not bool(d['accepted'].all()):accepted=False;break
            current=candidate;trajectory.append(current.x)
        x=torch.cat(trajectory,0);objects=[]
        for obj,g in enumerate(scene.metadata['groups']):
            mask=(scene.object_id==obj)&scene.movable
            error=(x[:,mask]-states['x'][:len(x),mask]).norm(dim=-1)/scene.length
            objects.append({'family':g['family'],'position_rmse_over_L':float(error.square().mean().sqrt())})
        records.append({'mode':mode,'accepted':accepted,'steps':len(x)-1,'objects':objects,'wall_seconds':time.perf_counter()-start})
        print(json.dumps(records[-1],indent=2),flush=True)
    report={'status':'VALIDATION_ABLATIONS_EXECUTED','checkpoint_step':checkpoint['step'],'dataset':'mixed_08 validation scene only','records':records,'scope':'Branch contribution on one validation scenario; all feature/factor computations retained for output ablation, not a production speed comparison.'}
    (ROOT/config['report_dir']/'ablation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

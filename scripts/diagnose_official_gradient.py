"""Reproduce the deterministic failed training range without CUDA capture."""
import json
import os
from pathlib import Path
import random
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from wp_vbd.mixed_experiment import configure,load_sample,select,loss
from wp_vbd.mixed_solver import MixedSolver

def main():
    c=json.loads((ROOT/'configs/shared_official_v5.json').read_text());configure(c)
    rows=[r for r in json.loads((ROOT/'reports/official_demos/v5/data_manifest.json').read_text())['scenes'] if r['split']=='train']
    lengths=[len(np.load(ROOT/r['path'])['x']) for r in rows]
    weights=[4. if r.get('demo') else 1. for r in rows]
    rng=random.Random(c['seed']);generator=torch.Generator(device='cuda').manual_seed(c['training']['batch_seed'])
    cases=[]
    for step in range(1,181):
        i=rng.choices(range(len(rows)),weights=weights,k=1)[0];indices=torch.randint(lengths[i]-2,(1,),device='cuda',generator=generator)
        if step>=160:cases.append((step,i,indices))
    m=MixedSolver(c['model']).cuda();m.load_state_dict(torch.load(ROOT/'checkpoints/shared_official_v5/last.pt',weights_only=True)['model'])
    for step,i,indices in cases:
        r=rows[i];print(step,r['dataset_id'],indices.tolist(),flush=True)
        s,states=load_sample(ROOT/r['path']);dt=s.metadata['dt']
        def backward():
            state=select(states,indices);m.zero_grad();total=0
            for j in range(2):
                state,d=m(s,state,dt);total=total+loss(s,state,select(states,indices+j+1))*(c['loss_reference_dt']/dt)**4/2
            total.backward();return total
        total=backward()
        finite=all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None)
        print('finite',finite,'loss',float(total),flush=True)
        if not finite:
            m.config['batched_jacobian']=False
            with torch.autograd.detect_anomaly(check_nan=True):backward()

if __name__=='__main__':main()

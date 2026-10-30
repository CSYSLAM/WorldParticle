"""Isolated solver-step timing; excludes scene loading, capture and rendering."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from wp_vbd.mixed_experiment import configure,load_sample,select,controlled_start
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_official_transport_v8/shared_strict.pt');p.add_argument('--steps',type=int,default=32);a=p.parse_args()
    raw=a.checkpoint.read_bytes();stored=torch.load(io.BytesIO(raw),weights_only=True);config=stored['config'];configure(config);sys.modules['newton']=None
    model=MixedSolver(config['model']).cuda().eval();model.load_state_dict(stored['model']);results=[]
    datasets=['.local/official_v5/default/cloth_train.npz','.local/official_v5/default/softbody_train.npz','.local/official_v5/controlled/stretch_train.npz','.local/official_v5/default/rigid_train.npz']
    with torch.no_grad():
        for path in datasets:
            scene,states=load_sample(ROOT/path);current=select(states,slice(0,1));dt=scene.metadata['dt'];graph=CapturedStepper(model,scene,current,dt)
            times=[]
            for step in range(a.steps):
                current=controlled_start(scene,current,states,step)
                torch.cuda.synchronize();start=time.perf_counter();current,d=graph.step(current);torch.cuda.synchronize();times.append(time.perf_counter()-start)
                if not bool(d['accepted'].all()):raise RuntimeError('A benchmark proposal was rejected')
            median=float(np.median(times));row={'demo':scene.metadata['official_demo'],'entities':scene.n,'physical_dt':dt,'steps':a.steps,'step_median_ms':median*1000,'step_p95_ms':float(np.quantile(times,.95))*1000,'physical_seconds_per_wall_second':dt/median};results.append(row);print(json.dumps(row),flush=True)
            del graph,scene,states,current;torch.cuda.empty_cache()
    report={'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'status':'MEASURED','results':results,'scope':'Synchronized new solver step including physical operators, geometry guards and state copying. Scene creation, CUDA capture, reference I/O, external controllers and rendering excluded. Not a VBD speedup claim.'}
    (ROOT/config['report_dir']/'runtime_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

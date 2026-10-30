"""Verify explicit approximate backward leaves physical forward unchanged."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from wp_vbd.mixed_experiment import configure,load_sample,select,loss
from wp_vbd.mixed_solver import MixedSolver

def main():
    config=json.loads((ROOT/'configs/shared_official_bending_v7.json').read_text());configure(config)
    stored=torch.load(ROOT/'.local/official_v5/bending_initial.pt',weights_only=True)
    model=MixedSolver(config['model']).cuda();model.load_state_dict(stored['model'])
    scene,states=load_sample(ROOT/'.local/official_v5/default/cloth_train.npz');dt=scene.metadata['dt'];checks=[]
    for index in (0,351,738,1020):
        model.config['frozen_residual_backward']=False
        with torch.no_grad():full,fd=model(scene,select(states,slice(index,index+1)),dt)
        model.config['frozen_residual_backward']=True
        output,ad=model(scene,select(states,slice(index,index+1)),dt)
        difference=max(float((getattr(full,k)-getattr(output,k)).abs().max()) for k in ('x','q','v','omega'))
        assert difference<1e-5 and torch.equal(fd['accepted'],ad['accepted']),(index,difference)
        predicted=select(states,slice(index,index+1));total=0.;model.zero_grad()
        for j in range(2):
            predicted,_=model(scene,predicted,dt)
            total=total+loss(scene,predicted,select(states,slice(index+j+1,index+j+2)))*625/2
        total.backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert all(bool(torch.isfinite(g).all()) for g in gradients)
        norm=float(torch.stack([g.double().norm() for g in gradients]).norm())
        checks.append({'teacher_substep':index,'forward_max_difference':difference,'finite_approximate_gradient':True,'gradient_norm':norm})
    report={'status':'PASS','checks':checks,'backward_policy':'Explicit stopped derivative of assembled physical residual; geometry and response remain differentiable','exact_end_to_end_gradient':False,'supervised_horizon':2,'forward_equations_and_acceptance_unchanged':True}
    (ROOT/'reports/official_demos/approximate_backward_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

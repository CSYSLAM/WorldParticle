"""Compare coarse variants on validation only, with the same K and weights."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
import torch

from wp_vbd import math3d as so3
from wp_vbd.mixed_coarse import MixedCoarseLayout
from wp_vbd.mixed_experiment import configure,load_sample,select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


class Variant(torch.nn.Module):
    def __init__(self,model,learned):
        super().__init__();self.model=model;self.learned=learned

    def forward(self,scene,state,dt,force=None,torque=None):
        return self.model(scene,state,dt,learned=self.learned,force=force,torque=torque)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/mixed_response_v1/shared.pt')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--unroll',type=int,choices=[1,2,4,8])
    parser.add_argument('--modes',nargs='+',default=['physical','learned','rigid','patch'],choices=['physical','learned','rigid','patch','rigid_physical','patch_physical','without_coarse'])
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/mixed_response_v1.json').read_text());configure(config)
    if not 1<=args.steps<=240:parser.error('steps must be in [1,240]')
    sys.modules['newton']=None
    checkpoint_path=args.checkpoint
    checkpoint=torch.load(checkpoint_path,weights_only=True)
    config=checkpoint['config'];configure(config)
    records=[]
    for mode in args.modes:
        scene,states=load_sample(ROOT/config['data_dir']/'mixed_08.npz')
        model_config=deepcopy(checkpoint['config']['model'])
        if args.unroll is not None:model_config['unroll']=args.unroll
        if mode.startswith(('rigid','patch')):
            coarse_mode=mode.split('_')[0];model_config['coarse_mode']=coarse_mode
            scene.coarse_layout=MixedCoarseLayout(scene,coarse_mode)
        model=MixedSolver(model_config).cuda().eval();model.load_state_dict(checkpoint['model'])
        if mode=='without_coarse':
            if model.coarse_gain is None:raise ValueError('The checkpoint has no conditioned coarse branch')
            model.coarse_ablation='disabled'
        wrapper=Variant(model,'physical' not in mode)
        initial=select(states,slice(0,1))
        # All modes, including the physical baseline, use captured stepping.
        graph=CapturedStepper(wrapper,scene,initial,config['dt'])
        current=initial;trajectory=[initial];timings=[];failure=None;alphas=[]
        torch.cuda.synchronize();begin=time.perf_counter()
        with torch.no_grad():
            for step in range(args.steps):
                start=time.perf_counter();candidate,diagnostic=graph.step(current)
                torch.cuda.synchronize();timings.append(time.perf_counter()-start)
                if not bool(diagnostic['accepted'].all()):
                    failure={'at_step':step,'rejected_entity_ids':torch.where(diagnostic['rejected_entities'][0])[0].cpu().tolist(),'min_alpha':float(diagnostic['min_alpha'].min())}
                    break
                alphas.append(float(diagnostic['min_alpha'].min()))
                current=candidate;trajectory.append(current)
        elapsed=time.perf_counter()-begin
        x=torch.cat([s.x for s in trajectory],0);q=torch.cat([s.q for s in trajectory],0)
        objects=[]
        for obj,group in enumerate(scene.metadata['groups']):
            mask=(scene.object_id==obj)&scene.movable
            error=(x[:,mask]-states['x'][:len(x),mask]).norm(dim=-1)/scene.length
            angular=so3.log(so3.multiply(q[:,mask],so3.conjugate(states['q'][:len(q),mask]))).norm(dim=-1)
            objects.append({'family':group['family'],'position_rmse_over_L':float(error.square().mean().sqrt()),'angular_rmse_radians':float(angular.square().mean().sqrt()) if bool(scene.body[mask].any()) else None})
        sites=x[:,scene.site_owner]+so3.rotate(q[:,scene.site_owner],scene.site_local)
        clearance=sites[...,2]-scene.site_radius-scene.plane_height
        p=x[:,scene.tets];f=(p[:,:,1:]-p[:,:,:1]).transpose(-1,-2)@scene.tet_Dm
        determinant=torch.linalg.det(f)
        records.append({'mode':mode,'requested_steps':args.steps,'completed_steps':len(trajectory)-1,'accepted':failure is None,'failure':failure,'objects':objects,'minimum_surface_clearance':float(clearance.min()),'minimum_tet_detF':float(determinant.min()),'minimum_alpha':min(alphas) if alphas else None,'captured_inference_p50_ms':float(1000*np.median(timings[3:] or timings)),'rollout_wall_seconds':elapsed,'coarse_blocks_per_iteration':len(scene.coarse_layout.plans) if hasattr(scene,'coarse_layout') else 0})
        print(json.dumps(records[-1],indent=2),flush=True)
        del graph,wrapper,model
        torch.cuda.empty_cache()
    report={'status':'VALIDATION_COMPARISON_EXECUTED','dataset':'mixed_08 validation only','dataset_path':str(ROOT/config['data_dir']/'mixed_08.npz'),'checkpoint_architecture':checkpoint['architecture'],'checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),'checkpoint_step':checkpoint['step'],'same_checkpoint_all_variants':True,'network_microiterations':args.unroll or checkpoint['config']['model']['unroll'],'newton_import_blocked':True,'records':records,'physics_scope':config['scope'],'scope':'No retraining during this evaluation; coarse variants add metric/6x6 work at the same K. Includes entire captured step and synchronization, excludes capture. Not a production VBD speed comparison or frozen-test selection.'}
    directory=ROOT/'reports/mixed_coarse_v2';directory.mkdir(parents=True,exist_ok=True)
    path=args.output or directory/('validation_comparison.json' if args.steps==240 and args.modes==['physical','learned','rigid','patch'] else 'validation_'+'_'.join(args.modes)+f'_{args.steps}.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

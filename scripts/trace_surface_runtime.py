"""Diagnostic wrapper for a few actual Franka-cloth network attempts.

Snapshots stages without adding solver/encoder calls or changing weights.
Clones can alter GPU scheduling; repeat traces before attributing a cause.
"""
import argparse
import dataclasses
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-output',type=Path,required=True)
    parser.add_argument('--trace-steps',type=int,default=6)
    parser.add_argument('--trace-start-step',type=int,default=0,
                        help='Skip this many real network attempts before tracing')
    args,runner=parser.parse_known_args()
    if args.trace_steps<1:parser.error('Positive trace length required')
    if args.trace_start_step<0:parser.error('Nonnegative trace start required')
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.direct_response import DirectResponse
    from wp_vbd.surface_additive_response import SurfaceAdditiveResponse
    active=None
    traces=[]
    attempts=0

    def capture(prefix,value,seen=None):
        if active is None:return
        if isinstance(value,torch.Tensor):
            if value.numel()<=4_000_000:active[prefix]=value.detach().clone()
            return
        if isinstance(value,(str,int,float,bool)) or value is None:
            active[prefix]=value
            return
        if seen is None:seen=set()
        if id(value) in seen:return
        seen.add(id(value))
        if dataclasses.is_dataclass(value):items=[(f.name,getattr(value,f.name)) for f in dataclasses.fields(value)]
        elif isinstance(value,(dict,SimpleNamespace)):items=list((value if isinstance(value,dict) else vars(value)).items())
        elif isinstance(value,(list,tuple)):items=list(enumerate(value))
        else:return
        for name,item in items:capture(prefix+'/'+str(name),item,seen)

    forward=MixedSolver.forward
    def traced(self,scene,start,dt,*pos,**kw):
        nonlocal active,attempts
        attempt=attempts
        attempts+=1
        if attempt<args.trace_start_step:return forward(self,scene,start,dt,*pos,**kw)
        if len(traces)>=args.trace_steps:return forward(self,scene,start,dt,*pos,**kw)
        active={}
        capture('attempt',attempt)
        capture('input',start)
        capture('input/dt',dt)
        capture('input/extra',kw)
        if not traces:
            capture('static/values',scene.values)
            capture('static/joints',getattr(scene,'joint_spec',None))
            capture('static/mimic',getattr(scene,'mimic_spec',None))
            capture('static/config',self.config)
        candidates=scene.candidates
        for name in ('base','rigid','soft','self_contacts','normal','owners','relation_kind'):
            item=getattr(candidates,name,None)
            if hasattr(item,'__dict__') and not dataclasses.is_dataclass(item):
                item=vars(item)
            capture('query/'+name,item)
        try:
            result,info=forward(self,scene,start,dt,*pos,**kw)
            capture('output',result)
            capture('output/accepted',info['accepted'])
            capture('output/direct_response_work',info.get('direct_response_work'))
            return result,info
        finally:
            # Transfer only after the attempt; the next actual call is
            # unchanged apart from this diagnostic synchronization.
            traces.append({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in active.items()})
            active=None
    MixedSolver.forward=traced
    direct=DirectResponse.forward
    def traced_direct(self,backbone,scene,state,start,dt,*pos,**kw):
        capture('A1',state)
        for name in ('residual','contact','seed_inverse','mass_inverse'):
            capture('A1/'+name,kw.get(name))
        result=direct(self,backbone,scene,state,start,dt,*pos,**kw)
        capture('N/position',result)
        for name in ('last_latent','last_velocity','last_seed_velocity',
                     'last_surface_raw_delta','last_surface_residual_fields',
                     'last_surface_additive_fields','last_surface_readout_logits'):
            capture('N/'+name,getattr(self,name,None))
        branch=self.surface_additive
        if branch is not None:
            for name in ('last_gate','last_chart_correction','last_body_position','last_body_velocity'):
                capture('N/material/'+name,getattr(branch,name,None))
        return result
    DirectResponse.forward=traced_direct
    encode=DirectResponse.encode_features
    def traced_encode(self,backbone,scene,features,*pos,**kw):
        capture('features',features)
        value=encode(self,backbone,scene,features,*pos,**kw)
        capture('spatial_latent',value)
        return value
    DirectResponse.encode_features=traced_encode
    additive=SurfaceAdditiveResponse.forward
    def traced_additive(self,*pos,**kw):
        capture('N/material/base_position',kw.get('base_position'))
        capture('N/material/base_velocity',kw.get('base_velocity'))
        result=additive(self,*pos,**kw)
        capture('N/material/extra_position',result[0])
        capture('N/material/extra_velocity',result[1])
        return result
    SurfaceAdditiveResponse.forward=traced_additive
    sys.argv=[str(ROOT/'scripts/run_franka_cloth_corner.py'),*runner]
    try:runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        args.trace_output.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(schema='surface_stage_trace_v1',steps=traces,
            scope='Diagnostic synchronization may alter scheduling; no added solver/encoder calls'),args.trace_output)


if __name__=='__main__':main()

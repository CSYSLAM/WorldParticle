"""Record physical substeps through original Example.step and its controls.

One isolated process per authored scene/reference budget avoids module-level
solver aliases and persistent solver caches leaking between reference runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
NEWTON=Path('/home/oem/code/engine/newton')


def worker(args):
    import numpy as np
    import warp as wp
    import newton
    from wp_vbd.official import make_example
    from wp_vbd.official_adapter import export_official,snapshot
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    example,solvers,arguments=make_example(args.demo,iterations=args.iterations)
    if len(solvers)!=1:raise ValueError('A single VBD instance is required')
    solver,configuration=solvers[0]
    configuration={k:v if isinstance(v,(str,float,int,bool,type(None))) else str(v) for k,v in configuration.items()}
    model=example.model
    # Parameter variants keep the exact asset and authored h. Baseline factor
    # 1.0 is bit-for-bit authored; entire variant episodes are held out.
    for name in ('tet_materials','tri_materials','edge_bending_properties'):
        array=getattr(model,name,None)
        if array is not None and array.size:
            value=array.numpy();value[:,:min(3,value.shape[1])]*=args.factor
            array.assign(value)
    if args.demo=='basic.example_basic_dzhanibekov' and args.factor!=1:
        for state in (example.state_0,example.state_1):
            value=state.body_qd.numpy();value[:,3:]*=args.factor;state.body_qd.assign(value)
    static,metadata=export_official(example,configuration,args.demo,newton)
    metadata.update(index=0,arguments=arguments,parameter_factor=args.factor,source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=NEWTON,text=True).strip())
    trajectory=[snapshot(static,model,example.state_0)];original=solver.step
    max_contact_count=0;max_force=0.;max_control_jump=0.;commands_x=[];commands_q=[]
    def record(state_in,state_out,control,contacts,dt):
        nonlocal max_contact_count,max_force,max_control_jump
        if dt!=example.sim_dt:raise ValueError('The authored substep changed')
        before=snapshot(static,model,state_in)
        jump=max(float(np.max(np.abs(before[key]-trajectory[-1][key]))) for key in before)
        max_control_jump=max(max_control_jump,jump)
        if 'kinematic_ids' in static:
            ids=static['kinematic_ids'];mobile=static['movable']
            if max(float(np.max(np.abs(before[key][mobile]-trajectory[-1][key][mobile]))) for key in before)>1e-6:raise ValueError('A controller changed dynamic state outside the kinematic input contract')
            commands_x.append(before['x'][ids].copy());commands_q.append(before['q'][ids].copy())
        elif jump>1e-6:raise ValueError('Prescribed state control needs the kinematic input adapter before admission')
        for name in ('particle_f','body_f'):
            array=getattr(state_in,name,None)
            if array is not None and array.size:max_force=max(max_force,float(np.abs(array.numpy()).max()))
        if max_force>1e-12:raise ValueError('Nonzero external force requires the force input recording adapter')
        if contacts is not None:
            for name in ('soft_contact_count','rigid_contact_count'):
                array=getattr(contacts,name,None)
                if array is not None:max_contact_count=max(max_contact_count,int(array.numpy()[0]))
        # Collision buffers contain candidates out to the detection gap.
        # Only a compressive contact activates this missing ALM operator.
        owners=static['site_owner']
        if model.body_count and len(owners) and np.any(before['x'][owners,2]-static['plane_height']-static['site_margin']<=0):
            raise ValueError('Active ALM contacts require their persistent state operator')
        original(state_in,state_out,control,contacts,dt)
        trajectory.append(snapshot(static,model,state_out))
    solver.step=record
    begin=time.perf_counter()
    for frame in range(args.frames):
        example.step()
        if (frame+1)%60==0:print(f'{args.demo} factor={args.factor} budget={args.iterations}: {frame+1}/{args.frames}',flush=True)
    states={key:np.stack([s[key] for s in trajectory]) for key in trajectory[0]}
    if commands_x:states.update(input_x=np.stack(commands_x),input_q=np.stack(commands_q))
    if not all(np.isfinite(value).all() for value in states.values()):raise ValueError('Nonfinite teacher state')
    metadata.update(teacher_iterations=solver.iterations,teacher_frames=args.frames,teacher_substeps=len(trajectory)-1,max_contact_count=max_contact_count,max_external_force=max_force,max_control_jump=max_control_jump,teacher_seconds=time.perf_counter()-begin)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**static,**states,metadata=np.asarray(json.dumps(metadata)))
    print('saved',args.output,len(trajectory)-1,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',required=True);parser.add_argument('--factor',type=float,default=1.)
    parser.add_argument('--frames',type=int,default=120);parser.add_argument('--iterations',type=int)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();worker(args)

if __name__=='__main__':main()

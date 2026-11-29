"""Check observation units, COM/angular conventions, frames and input immutability."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import numpy as np
    import torch
    from wp_vbd import math3d as so3
    from wp_vbd.native_motion_targets import motion_targets
    torch.set_num_threads(1)
    times=np.arange(25,dtype=np.float64)/180
    t=torch.from_numpy(times)[:,None,None]
    x0=torch.tensor([[[.1,.2,.3],[.2,-.1,.4]]],dtype=torch.float64)
    v0=torch.tensor([[[.2,.3,-.1],[-.1,.2,.3]]],dtype=torch.float64)
    acceleration=torch.tensor([[[.4,-.2,.5],[.1,.2,-.3]]],dtype=torch.float64)
    x=x0+v0*t+.5*acceleration*t*t
    omega=torch.tensor([[[.4,-.6,.2]]],dtype=torch.float64)
    q=so3.exp(omega*t)
    com=torch.tensor([[.04,-.03,.02]],dtype=torch.float64)
    center=x[:,:1];origin=center-so3.rotate(q,com)
    arrays=dict(physical_time=times,particle_position=x.numpy(),body_pose=torch.cat((origin,q),-1).numpy(),
        particle_velocity=np.full(x.shape,19.),body_velocity=np.full((len(times),1,6),-23.))
    def digest(data):return {key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in data.items()}
    before=digest(arrays);errors={}
    rotation=so3.exp(torch.tensor([.3,.2,-.4],dtype=torch.float64))
    boost=torch.tensor([.7,-.2,.4],dtype=torch.float64)
    for radius in (1,2,3,6):
        result=motion_targets(arrays,com.numpy(),radius)
        error=max(float(np.abs(result['particle_velocity']-(v0+acceleration*t).numpy()).max()),
            float(np.abs(result['body_velocity'][...,:3]-(v0+acceleration*t)[:,:1].numpy()).max()),
            float(np.abs(result['body_velocity'][...,3:]-omega.numpy()).max()))
        flipped={**arrays,'body_pose':arrays['body_pose'].copy()}
        flipped['body_pose'][::2,:,3:]*=-1
        gauge=motion_targets(flipped,com.numpy(),radius)
        gauge_error=max(float(np.abs(result[key]-gauge[key]).max()) for key in result)
        changed={**arrays,'particle_position':(so3.rotate(rotation,x)+boost*t+2.).numpy(),
            'body_pose':torch.cat((so3.rotate(rotation,origin)+boost*t+2.,so3.multiply(rotation,q)),-1).numpy()}
        moved=motion_targets(changed,com.numpy(),radius)
        expected_p=so3.rotate(rotation,torch.from_numpy(result['particle_velocity']))+boost
        expected_v=so3.rotate(rotation,torch.from_numpy(result['body_velocity'][...,:3]))+boost
        expected_w=so3.rotate(rotation,torch.from_numpy(result['body_velocity'][...,3:]))
        frame_error=max(float(np.abs(moved['particle_velocity']-expected_p.numpy()).max()),
            float(np.abs(moved['body_velocity'][...,:3]-expected_v.numpy()).max()),
            float(np.abs(moved['body_velocity'][...,3:]-expected_w.numpy()).max()))
        if max(error,gauge_error,frame_error)>1e-9:raise AssertionError('Motion observation convention or units changed')
        errors[radius]=dict(polynomial_and_angular_error=error,quaternion_gauge_error=gauge_error,
            rotated_translated_boosted_frame_error=frame_error)
    assert before==digest(arrays)
    report=dict(status='PASS',radius_checks=errors,raw_arrays_unchanged=True,
        velocity_fields_not_used_as_observation_inputs=True,body_velocity_order='linear COM, angular',
        scope='Loss-only local quadratic observations; no quality claim or change to runtime states')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Offline small-angle cantilever audit, independent of VBD and NN inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def rotate(q,v):
    return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('.local/rod_boundary_v11/dahl_cpu512_full.npz'))
    parser.add_argument('--report',type=Path,default=Path('reports/rod_chain_v12/independent_linear_beam.json'))
    args=parser.parse_args()
    with np.load(args.reference,allow_pickle=False) as data:p={k:data[k].copy() for k in data.files}
    metadata=json.loads(str(p['metadata']))
    assert metadata['official_demo']=='vbd.example_cable_dahl_hysteresis'
    # Only the first, purely elastic, planar straight cantilever is admitted.
    ids=np.flatnonzero(p['object_id']==0);n=len(ids)
    rows=np.flatnonzero(p['object_id'][p['joints'][:,1]]==0)
    assert len(rows)==n-1 and not p['movable'][ids[0]] and p['movable'][ids[1:]].all()
    assert np.all(p['body_com'][ids]==0)
    assert np.all((p['rod_dahl_tau'][rows]<=0)|(p['rod_dahl_eps'][rows]<=0))
    assert np.ptp(p['rest_x'][ids,1])<1e-7 and np.ptp(p['rest_x'][ids,2])<1e-7
    assert np.all(np.diff(p['rest_x'][ids,0])>0)
    assert np.allclose(p['joint_stiffness'][rows,:3],p['joint_stiffness'][rows,:1])
    lookup={int(entity):i for i,entity in enumerate(ids)}
    shear=np.zeros((len(rows),2*n));bend=np.zeros_like(shear)
    for k,row in enumerate(rows):
        a,b=(lookup[int(entity)] for entity in p['joints'][row])
        arm_p=rotate(p['rest_q'][ids[a]].astype(np.float64),p['anchor_p'][row].astype(np.float64))
        arm_c=rotate(p['rest_q'][ids[b]].astype(np.float64),p['anchor_c'][row].astype(np.float64))
        assert abs(arm_p[1])+abs(arm_p[2])+abs(arm_c[1])+abs(arm_c[2])<1e-6
        shear[k,2*a]=-1;shear[k,2*b]=1
        shear[k,2*a+1]=arm_p[0];shear[k,2*b+1]=-arm_c[0]
        bend[k,2*a+1]=-1;bend[k,2*b+1]=1
    mass=np.zeros(2*n);mass[::2]=p['mass'][ids];mass[1::2]=p['inertia'][ids,1,1]
    stiffness=shear.T@(p['joint_stiffness'][rows,0,None]*shear)+bend.T@(p['joint_stiffness'][rows,4,None]*bend)
    damping=bend.T@(p['rod_damping'][rows,4,None]*bend)
    h=metadata['dt'];free=np.arange(2,2*n)
    m=mass[free]/h**2;d=damping[np.ix_(free,free)]/h;k=stiffness[np.ix_(free,free)]
    operator=np.diag(m)+d+k;inverse=np.linalg.solve(operator,np.eye(len(free)))
    force=np.zeros((len(p['input_force']),2*n))
    force[:,::2]=p['input_force'][:,ids,2];force[:,1::2]=p['input_torque'][:,ids,1]
    force=force[:,free]
    tip=ids[-1];row=np.flatnonzero(p['joints'][:,1]==tip)[-1]
    local=p['anchor_c'][row].astype(np.float64)
    arm=rotate(p['rest_q'][tip].astype(np.float64),local)
    y=np.zeros(len(free));previous=y.copy();values=[0.]
    for current_force in force:
        new=inverse@(m*(2*y-previous)+d@y+current_force)
        previous,y=y,new
        values.append(float(-y[-2]+arm[0]*y[-1]))
    linear=np.array(values)
    q=p['q'][:,tip].astype(np.float64)
    point=p['x'][:,tip].astype(np.float64)+rotate(q,local)
    reference=float(p['rest_x'][tip,2]+arm[2])-point[:,2]
    rmse=float(np.sqrt(np.mean((linear-reference)**2)))
    result={'status':'INDEPENDENT_LINEAR_AUDIT_MEASURED','duration_seconds':len(force)*h,
        'peak_linear_m':float(linear.max()),'peak_vbd_m':float(reference.max()),
        'node_bend_rmse_m':rmse,'node_bend_rmse_over_vbd_peak':rmse/float(reference.max()),
        'linear_system_backward_error':float(np.abs(operator@inverse-np.eye(len(free))).max()),
        'offline_system_dimension':len(free),'source_file':str(args.reference),'source_sha256':hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        'training_admission_granted':False,
        'scope':'Independent float64 backward-Euler linearization with analytic shear/bending, recorded COM wrenches and inertia. First elastic cantilever only; nonlinear geometric effects and Dahl material are not modeled. Dense solve is offline only. A discrepancy identifies an audit question, not proof that either nonlinear solver is incorrect.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

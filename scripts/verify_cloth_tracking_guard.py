"""Check the cheap training guard against independent completed recordings.

No model inference, optimizer, dynamics or checkpoint writes are performed.
The existing full audit remains responsible for bilateral contacts/shape.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--retained',type=Path,required=True)
    parser.add_argument('--rejected',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from scipy.spatial.transform import Rotation
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options,TOOL_OFFSET
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        def forbid(*args,**kwargs):raise AssertionError('Saved-state guard check must not run dynamics')
        cls.__init__=forbid
        cls.step=forbid
    run=json.loads((args.reference/'run.json').read_text())
    e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
    n,b=e.model.particle_count,e.model.body_count
    wrist=next(i for i,name in enumerate(e.model.body_label) if name.rsplit('/',1)[-1]=='fr3_link7')
    com=torch.zeros(n+b,3,dtype=torch.float64)
    com[n:]=wp.to_torch(e.model.body_com).double()
    environment=object.__new__(ClothReferenceWindow)
    environment.e=e
    environment.scene=SimpleNamespace(body_com=com)

    def distances(path):
        with np.load(path/'trajectory.npz') as tape:
            x=torch.as_tensor(tape['particle_position'],dtype=torch.float64)
            pose=torch.as_tensor(tape['body_pose'],dtype=torch.float64)
            times=tape['physical_time'].copy()
            expected=Rotation.from_quat(tape['body_pose'][:,wrist,3:]).apply(
                np.broadcast_to(TOOL_OFFSET,(len(times),3)).copy())+tape['body_pose'][:,wrist,:3]
            expected=np.linalg.norm(tape['particle_position'][:,e.corner_id]-expected,axis=-1)
        q=so3.normalize(pose[...,3:])
        body_x=pose[...,:3]+so3.rotate(q,com[n:])
        position=torch.cat((x,body_x),1)
        rotation=torch.zeros(len(x),n+b,4,dtype=torch.float64)
        rotation[...,3]=1
        rotation[:,n:]=q
        value=environment.corner_tool_distance(State(position,rotation,
            torch.zeros_like(position),torch.zeros_like(position))).numpy()
        difference=float(np.max(abs(value-expected)))
        assert difference<2e-6,('Distance differs from independent audit geometry',difference)
        return times,x[:,e.corner_id,2].numpy(),value,difference

    rt,rz,rd,error=distances(args.reference)
    reference_eligible=(rd<=.05)&((rz-rz[0])>=.05)
    assert reference_eligible.any() and np.all(rd[reference_eligible]<=.05)
    report=dict(status='PASS',reference_maximum_distance_m=float(rd[reference_eligible].max()),
                cases={},native_solver_calls=0,optimizer_updates=0,encoder_calls=0)
    for label,path,expected in (('retained',args.retained,True),('rejected',args.rejected,False)):
        t,z,d,error=distances(path)
        eligible=(np.interp(t,rt,rd)<=.05)&((np.interp(t,rt,rz)-rz[0])>=.05)
        assert eligible.any()
        passed=bool(np.all(d[eligible]<=.05))
        assert passed==expected,(label,passed)
        report['cases'][label]=dict(tracking_passed=passed,eligible_states=int(eligible.sum()),
            maximum_corner_tool_distance_m=float(d[eligible].max()),
            tracking_fraction=float((d[eligible]<=.05).mean()),
            maximum_independent_geometry_difference_m=error)
    report['scope']='Necessary tool tracking check only; does not certify bilateral contact, cloth deformation or continuous nonpenetration'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

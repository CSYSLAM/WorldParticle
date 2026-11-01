"""Check authored model/control mapping without constructing full SolverVBD."""
import functools
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.official import make_example
from wp_vbd import math3d as so3
from wp_vbd.general_joint_export import export_spec,read_controls
from wp_vbd.general_joint_rows import coordinates,evaluate


def main():
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original_init=newton.solvers.SolverVBD.__init__;calls=[]
    @functools.wraps(original_init)
    def forbidden(*args,**kwargs):calls.append('constructor');raise AssertionError('Full VBD construction forbidden')
    newton.solvers.SolverVBD.__init__=forbidden
    example,solvers,_=make_example('basic.example_basic_joints',reference=False)
    config=solvers[0][1]
    cases=[]
    def check(model,configuration,label):
        spec=export_spec(model,configuration,newton)
        pose=torch.tensor(model.body_q.numpy(),dtype=torch.float64)
        pose=torch.cat((pose,pose.new_tensor([[0.,0.,0.,0.,0.,0.,1.]])),0)
        com=torch.tensor(model.body_com.numpy(),dtype=torch.float64);com=torch.cat((com,com.new_zeros(1,3)),0)
        position=pose[:,:3]+so3.rotate(pose[:,3:],com)
        current=coordinates(spec,position[spec.owners][None],pose[spec.owners,3:][None],com[spec.owners],previous_angle=spec.coordinate_offset[None,:,3])
        control=model.control();target,rate,effort=read_controls(spec,control)
        result=evaluate(spec,current,current,.001,target,rate)
        assert bool(result['valid'].all()) and bool(torch.isfinite(result['pair_residual']).all())
        actual=model.joint_q.numpy();qstart=model.joint_q_start.numpy();dims=model.joint_dof_dim.numpy()
        maximum=0.
        for index,joint in enumerate(spec.source_joint_ids.tolist()):
            # BALL quaternion coordinates are deliberately not scalar drives.
            if int(model.joint_type.numpy()[joint]) in (int(newton.JointType.BALL),int(newton.JointType.FIXED)):continue
            lin,ang=map(int,dims[joint]);expected=np.zeros(6);expected[:lin]=actual[int(qstart[joint]):int(qstart[joint])+lin];expected[3:3+ang]=actual[int(qstart[joint])+lin:int(qstart[joint])+lin+ang]
            maximum=max(maximum,float(np.abs(current.axis[0,index].numpy()-expected).max()))
        assert maximum<2e-6,maximum
        # Distinct entries exercise target-vs-DOF indexing and fresh controls.
        if control.joint_target_q.size:
            values=np.arange(control.joint_target_q.size,dtype=np.float32)*.013;control.joint_target_q.assign(values)
            next_target,_,_=read_controls(spec,control)
            valid=spec.target_index>=0
            np.testing.assert_allclose(next_target[0][valid].numpy(),values[spec.target_index[valid].numpy()],rtol=0,atol=0)
        cases.append({'case':label,'joint_rows':len(spec.owners),'maximum_initial_scalar_coordinate_error':maximum,'target_mapping_checked':True,'finite_rows':True})
    check(example.model,config,'official_basic_joints')
    builder=newton.ModelBuilder(gravity=(0.,0.,0.))
    for index,ang in enumerate((1,2,3)):
        body=builder.add_link(xform=wp.transform((index*2.,0.,0.),wp.quat_identity()))
        builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
        linear=[newton.ModelBuilder.JointDofConfig(axis=(1.,0.,0.),target_ke=12.,target_kd=2.)]
        angular=[newton.ModelBuilder.JointDofConfig(axis=axis,target_ke=10.,target_kd=1.) for axis in [(1.,0.,0.),(0.,1.,0.),(0.,0.,-1.)][:ang]]
        joint=builder.add_joint_d6(parent=-1,child=body,linear_axes=linear,angular_axes=angular,parent_xform=wp.transform((index*2.,0.,0.),wp.quat_identity()))
        builder.add_articulation([joint]);begin=builder.joint_q_start[joint]
        builder.joint_q[begin]=.17
        for k in range(ang):builder.joint_q[begin+1+k]=(.2+.1*k)+(4*np.pi if ang==1 else 0.)
    builder.color();model=builder.finalize();newton.eval_fk(model,model.joint_q,model.joint_qd,model)
    check(model,config,'authored_D6_1_2_3_axes_and_multiturn_rest')
    mimic,_,_=make_example('basic.example_basic_mimic_joint',reference=False)
    try:export_spec(mimic.model,config,newton)
    except ValueError as error:assert 'Mimic' in str(error)
    else:raise AssertionError('Mimic must fail closed before its integration')
    assert not calls
    result={'status':'PASS','cases':cases,'full_vbd_constructor_calls':len(calls),'full_vbd_step_calls':0,'mimic_rejected_explicitly':True,'exporter_sha256':hashlib.sha256((ROOT/'src/wp_vbd/general_joint_export.py').read_bytes()).hexdigest(),'training_admissions':0,'scope':'Static joint/target export and finite row evaluation only. Native stepping, collision coupling, property/control lifecycle, mimic and shared training remain pending.'}
    directory=ROOT/'reports/general_joint_rows_v24';directory.mkdir(parents=True,exist_ok=True);(directory/'export.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

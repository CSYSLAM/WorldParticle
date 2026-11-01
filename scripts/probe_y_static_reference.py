"""Offline global linear statics from finite differences of pinned source geometry.

The dense factorization is a reference-only calculation. Deployment never
imports this script; its local block and fixed unroll budgets are unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']

import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import compute_geometric_rod_kappa_cached_z


@wp.kernel
def source_geometry(poses:wp.array2d[wp.transform],owners:wp.array2d[int],xp:wp.array[wp.transform],xc:wp.array[wp.transform],
                    kb:wp.array[wp.vec3],twist:wp.array[float],out:wp.array3d[float]):
    sample,row=wp.tid()
    parent=wp.transform_multiply(poses[sample,owners[row,0]],xp[row])
    child=wp.transform_multiply(poses[sample,owners[row,1]],xc[row])
    qa=wp.transform_get_rotation(parent);qb=wp.transform_get_rotation(child)
    delta=wp.quat_rotate(wp.quat_inverse(qa),wp.transform_get_translation(child)-wp.transform_get_translation(parent))
    angular=compute_geometric_rod_kappa_cached_z(qa,qb,kb[row],twist[row])
    for axis in range(3):out[sample,row,axis]=delta[axis];out[sample,row,axis+3]=angular[axis]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,_,_=make_example('cable.example_cable_y_junction',reference=False,preserve_defaults=True)
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden in independent static reference probe')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    data_path=ROOT/'.local/rod_branch_v43/y_junction_authored.npz'
    with np.load(data_path) as data:
        pairs=data['rod__joints'];joint_ids=data['rod__source_joint_ids'];k=data['rod__joint_stiffness']
        xp=np.concatenate((data['rod__anchor_p'],data['rod__anchor_qp']),-1).astype(np.float32)
        xc=np.concatenate((data['rod__anchor_c'],data['rod__anchor_qc']),-1).astype(np.float32)
        rest_bend=data['rod__rod_rest_bend'].astype(np.float32);rest_twist=data['rod__rod_rest_twist'].astype(np.float32)
        com=torch.from_numpy(data['body_com']);n=len(com);mass=data['mass'];mobile=mass>0
        initial_x=torch.from_numpy(data['x'][0,:n]);initial_q=torch.from_numpy(data['q'][0,:n]);gravity=data['gravity']
    source_static=ROOT/'.local/official_substeps_v1/cable.example_cable_y_junction/static.npz'
    with np.load(source_static) as data:
        starts=data['solver0__definition__joint_constraint_start'][joint_ids];material=data['solver0__definition__joint_material_k']
        source_k=np.stack((material[starts+1],material[starts+1],material[starts],material[starts+2],material[starts+2],material[starts+3]),-1)
    assert np.array_equal(source_k,k)
    variable=np.array([(body,axis) for body in range(n) if mobile[body] for axis in range(6)])
    dimensions=len(variable);assert dimensions==354
    owners=wp.array(pairs.astype(np.int32),dtype=int);px=wp.array(xp,dtype=wp.transform);cx=wp.array(xc,dtype=wp.transform)
    kb=wp.array(rest_bend,dtype=wp.vec3);twist=wp.array(rest_twist,dtype=float)
    external=np.zeros((n,6));external[:,:3]=mass[:,None]*gravity
    external=external[variable[:,0],variable[:,1]]
    results=[]
    for angle_step in (.02,.01,.005):
        # A larger translation increment avoids subtracting nanometres in
        # source FP32; translation is exactly affine in this geometry.
        step=np.where(variable[:,1]<3,.01,angle_step)
        translation=initial_x[None].repeat(1+2*dimensions,1,1)
        rotation=initial_q[None].repeat(1+2*dimensions,1,1)
        for column,(body,axis) in enumerate(variable):
            for sign,row in ((1,1+2*column),(-1,2+2*column)):
                if axis<3:translation[row,body,axis]+=sign*step[column]
                else:
                    delta=initial_x.new_zeros(3);delta[axis-3]=sign*step[column]
                    rotation[row,body]=so3.normalize(so3.multiply(so3.exp(delta),initial_q[body]))
        origin=translation-so3.rotate(rotation,com)
        poses=wp.array(torch.cat((origin,rotation),-1).numpy().astype(np.float32),dtype=wp.transform)
        values=wp.zeros((1+2*dimensions,len(pairs),6),dtype=float)
        wp.launch(source_geometry,(1+2*dimensions,len(pairs)),inputs=[poses,owners,px,cx,kb,twist],outputs=[values],device='cpu')
        measured=values.numpy().astype(np.float64);jac=((measured[1::2]-measured[2::2])/(2*step[:,None,None])).reshape(dimensions,-1).T
        stiffness=k.flatten();matrix=jac.T@(stiffness[:,None]*jac)
        rhs=external-jac.T@(stiffness*measured[0].flatten())
        delta=np.linalg.solve(matrix,rhs)
        residual=matrix@delta-rhs
        node_delta=np.zeros((n,6));node_delta[variable[:,0],variable[:,1]]=delta
        results.append({'source_rotation_fd_increment_rad':angle_step,'source_translation_fd_increment_m':.01,
                        'linear_static_mean_vertical_displacement_m':float(node_delta[mobile,2].mean()),
                        'linear_static_maximum_body_translation_m':float(np.linalg.norm(node_delta[mobile,:3],axis=-1).max()),
                        'linear_system_relative_residual':float(np.linalg.norm(residual)/np.linalg.norm(rhs)),
                        'maximum_linearized_rotation_rad':float(np.linalg.norm(node_delta[mobile,3:],axis=-1).max())})
    native=[]
    for name in ('y_baseline_180_cpu','y_gravity_180_cpu'):
        report=ROOT/'reports/rod_gravity_v55'/(name+'.json')
        with np.load(report.with_suffix('.npz')) as data:
            pose=data['final_accepted_body_pose_float64'];q=torch.from_numpy(pose[:,3:]);x=torch.from_numpy(pose[:,:3])+so3.rotate(q,com)
        native.append({'native_report':str(report.relative_to(ROOT)),'mean_vertical_displacement_m':float((x-initial_x)[mobile,2].mean())})
    result={'status':'OFFLINE_SOURCE_GEOMETRY_STATIC_REFERENCE_COMPLETED','dimension':dimensions,'source_material_slots_equal_exported_physical_K':True,
            'source_geometry_finite_difference_results':results,'learned_native_final_poses':native,
            'teacher_reference_scope':'Linearized static equilibrium, source FP32 joint geometry finite differences, source physical K and same COM masses/gravity. No damping, inertia, contact or ALM numerical warm start. Distinct algorithm and source geometry, not a fully independent material-law experiment or nonlinear dynamic truth.',
            'full_vbd_calls':0,'learned_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
            'deployment_global_factorizations_added':0,'offline_dense_factorization_dimension':dimensions,
            'input_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (data_path,source_static)},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Reference-only source-geometry linear statics and finite-difference increment sensitivity. Does not waive the original production-budget visual sag review or certify the complete goal.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

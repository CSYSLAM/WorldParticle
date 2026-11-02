"""Offline compare original structural contact weights without integration."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import warp as wp
from newton._src.solvers.vbd import rigid_vbd_kernels as source


@wp.kernel
def pinned_weights(s0:wp.array[int],s1:wp.array[int],p0:wp.array[wp.vec3],p1:wp.array[wp.vec3],
                   offset0:wp.array[wp.vec3],offset1:wp.array[wp.vec3],normal:wp.array[wp.vec3],
                   shape_body:wp.array[int],flags:wp.array[int],pose:wp.array[wp.transform],com:wp.array[wp.vec3],
                   inverse_mass:wp.array[float],inverse_inertia:wp.array[wp.mat33],structural:wp.array[float],
                   material:wp.array[float],inv_dt_sq:float,proxy:int,output:wp.array2d[float]):
    i=wp.tid();a=s0[i];b=s1[i];n=normal[i]
    normal_support=source._contact_conditioning_scale(a,b,p0[i],p1[i],n,shape_body,pose,com,inverse_mass,inverse_inertia,structural,inv_dt_sq)
    tangent=source._contact_tangent_conditioning_scale(a,b,p0[i]+offset0[i],p1[i]+offset1[i],n,shape_body,pose,com,inverse_mass,inverse_inertia,inv_dt_sq)
    pair=source._contact_pair_structural_scale(shape_body[a],shape_body[b],flags,inverse_mass,structural,proxy)
    rho=source._contact_auto_normal_rho(normal_support,material[i])
    output[i,0]=rho;output[i,1]=source._contact_auto_tangent_rho(tangent,rho,pair)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--verify-enabled-policy',action='store_true');args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import newton
    from wp_vbd.official import make_example
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rigid_contact_runtime import CollisionOracle
    from wp_vbd.rigid_contact_memory import authored_policy
    from wp_vbd.rigid_collision import supports
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'reference_construct':0,'reference_step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def construct(*values,**options):calls['reference_construct']+=1;return original(*values,**options)
    def forbidden(*unused,**kwargs):calls['reference_step']+=1;raise AssertionError('No VBD integration in static conditioning audit')
    newton.solvers.SolverVBD.__init__=construct;newton.solvers.SolverVBD.step=forbidden
    example,solvers,_=make_example('cable.example_cable_cross_slide_table',reference=True,preserve_defaults=True)
    native=example.solver;model=example.model;configuration=solvers[0][1]
    scene=export_model(model,configuration,'cable.example_cable_cross_slide_table',newton,example.sim_dt,'cpu',contact_policy=authored_policy(example))
    state=scene.initial_state(model,wp);scene.geometry_oracle=CollisionOracle(model,scene,wp,newton)
    contacts=scene.geometry_oracle.query(state);current_n,current_t=supports(scene,state,contacts,example.sim_dt)
    expected=np.zeros(model.body_count,np.float64)
    for owners,value in ((scene.rod.joints.numpy(),scene.rod.joint_stiffness[:,:3].amax(-1).numpy()),
                         (scene.joint_spec.owners.numpy(),scene.joint_spec.stiffness[:,0].numpy()*scene.joint_spec.enabled.numpy())):
        for side in (0,1):
            valid=owners[:,side]<model.body_count;np.maximum.at(expected,owners[valid,side],value[valid])
    original_structural=native.body_structural_k.numpy();np.testing.assert_allclose(expected,original_structural,rtol=1e-7,atol=1e-6)
    np.testing.assert_array_equal(native.body_inv_mass_effective.numpy()>0,scene.movable[:-1].numpy())
    ids=contacts.owners;q=state.q[:,ids];normal=contacts.normal[None,:,None]
    from wp_vbd import math3d as so3
    lever=contacts.points-scene.body_com[ids]
    local_n=so3.rotate(so3.conjugate(q),normal);cross=torch.linalg.cross(lever[None],local_n)
    invmass=torch.where(scene.movable[ids],scene.mass[ids].clamp_min(1e-30).reciprocal(),0.)
    w=invmass[None]+(cross*(scene.inverse_inertia[ids][None]@cross[...,None])[...,0]).sum(-1)
    stiffness=torch.cat((torch.as_tensor(original_structural,dtype=torch.float64),torch.zeros(1,dtype=torch.float64)))[ids]
    single=torch.where(w>0,1/(example.sim_dt**2*w.clamp_min(1e-30))+stiffness[None],0.)
    def series(a,b):
        lo=torch.minimum(a,b);hi=torch.maximum(a,b)
        return torch.where((a>0)&(b>0),lo/(1+lo/hi.clamp_min(1e-30)),0.)
    a,b=single.unbind(-1)
    normal_scale=torch.where((a>0)&(b>0),series(a,b),torch.maximum(a,b))
    normal_scale=torch.where((contacts.material[None]>0)&(normal_scale>0),normal_scale,0.)
    s=torch.where(scene.movable[ids],stiffness,0.)
    structural_pair=torch.where(scene.movable[ids].all(-1),series(s[:,0],s[:,1]),s.max(-1).values)[None]
    tangent_scale=torch.maximum(current_t,torch.minimum(normal_scale,structural_pair))
    def array(value,dtype):return wp.array(value.detach().contiguous().numpy(),dtype=dtype,device='cpu')
    out=wp.zeros((len(contacts.owners),2),dtype=float,device='cpu')
    wp.launch(pinned_weights,len(contacts.owners),[
        array(contacts.shapes[:,0],int),array(contacts.shapes[:,1],int),array(contacts.points[:,0],wp.vec3),array(contacts.points[:,1],wp.vec3),
        array(contacts.offsets[:,0],wp.vec3),array(contacts.offsets[:,1],wp.vec3),array(contacts.normal,wp.vec3),
        model.shape_body,model.body_flags,model.body_q,model.body_com,native.body_inv_mass_effective,native.body_inv_inertia_effective,native.body_structural_k,
        array(contacts.material,float),1/example.sim_dt**2,int(newton.BodyFlags.PROXY),out],device='cpu')
    actual=torch.stack((normal_scale[0],tangent_scale[0]),-1).numpy();np.testing.assert_allclose(actual,out.numpy(),rtol=5e-5,atol=1e-4)
    if args.verify_enabled_policy:
        from wp_vbd.contact_conditioning import body_structural_stiffness
        np.testing.assert_array_equal(body_structural_stiffness(scene)[:-1].numpy(),original_structural)
        scene.contact_structural_support=True
        enabled_weights=torch.stack(supports(scene,state,contacts,example.sim_dt),-1)[0].numpy()
        np.testing.assert_allclose(enabled_weights,out.numpy(),rtol=5e-5,atol=1e-4)
    current=torch.stack((current_n[0],current_t[0]),-1).numpy();mask=current>0;ratios=np.divide(out.numpy(),current,out=np.zeros_like(current),where=mask)
    assert np.max(ratios)>10 and calls=={'reference_construct':1,'reference_step':0}
    result={'status':'AUTHORED_SLIDE_STRUCTURAL_CONTACT_WEIGHT_GAP_OFFLINE_VERIFIED',
        'reference_calls':calls,'contact_rows':len(contacts.owners),'body_count':model.body_count,
        'native_structural_summary_reproduced':True,'minimum_body_structural_stiffness':float(original_structural.min()),'maximum_body_structural_stiffness':float(original_structural.max()),
        'minimum_positive_reference_to_current_normal_ratio':float(ratios[:,0][mask[:,0]].min()),'maximum_reference_to_current_normal_ratio':float(ratios[:,0].max()),
        'maximum_reference_to_current_tangent_ratio':float(ratios[:,1].max()),'rows_with_tangent_ratio_over_ten':int((ratios[:,1]>10).sum()),
        'source_pure_kernel_weights_reproduced':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'production_enabled_support_verified':args.verify_enabled_policy,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'src/wp_vbd/rigid_collision.py',ROOT/'src/wp_vbd/contact_conditioning.py',Path(source.__file__))},
        'scope':'Offline original constructor initializes static material/conditioning descriptors only; its integration step is forbidden and called zero times. Real115-body asset and own geometry snapshot compared to original pure conditioning funcs. No production-policy change, causal tracking repair, training or native quality/realtime implied.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()

"""Check a frozen normal-energy bound against independent SO(3) paths."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from wp_vbd.contact_activation_bound import normal_activation_curvature
    rng=np.random.default_rng(163);rows=768
    normal=rng.normal(size=(rows,3));normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    arm=rng.normal(size=(rows,2,3))*rng.uniform(.001,2.,size=(rows,2,1))
    angular=rng.normal(size=(rows,2,3));angular*=rng.uniform(0,8.,size=(rows,2,1))/np.linalg.norm(angular,axis=-1,keepdims=True)
    translation=rng.normal(size=(rows,2,3))*.1
    angular[:32,0]=0.;translation[:32,0]=0.;arm[:32,0]=0. # world/static endpoint
    translation[32:64]=0. # pure-rotation paths
    angular[64:96]=0. # affine particle/contact paths
    raw=-10**rng.uniform(-7,-.2,size=rows)
    shift=rng.uniform(-.5,.5,size=rows);shift[:rows//3]=0.
    raw[-64:]=rng.uniform(0,.1,size=64);shift[-64:]=raw[-64:]+rng.uniform(0,.1,size=64)
    material=10**rng.uniform(2,9,size=rows);material[::31]=0.
    velocity=translation+np.cross(angular,arm)
    linear=-np.sum(normal*(velocity[:,1]-velocity[:,0]),axis=-1)
    remainder=.5*np.sum(np.linalg.norm(arm,axis=-1)*np.sum(angular**2,axis=-1),axis=-1)
    tensor=lambda value:torch.as_tensor(value,dtype=torch.float64)
    bound=normal_activation_curvature(*[tensor(v) for v in (raw,linear,remainder,shift,material)]).numpy()
    maximum_ratio=0.;maximum_path_excess=0.;samples=0
    for t in np.r_[np.linspace(0,1,129),rng.uniform(0,1,size=129)]:
        rotation=Rotation.from_rotvec((angular*t).reshape(-1,3)).as_matrix().reshape(rows,2,3,3)
        displacement=translation*t+(rotation@arm[...,None])[...,0]-arm
        depth=raw-np.sum(normal*(displacement[:,1]-displacement[:,0]),axis=-1)
        path_bound=raw+t*linear+t*t*remainder
        scale=np.maximum(1.,np.abs(path_bound))
        excess=depth-path_bound;maximum_path_excess=max(maximum_path_excess,float(excess.max()))
        assert np.all(excess<=3e-13*scale)
        effective=np.where(depth<0,depth,depth-shift)
        energy=.5*material*np.maximum(effective,0)**2
        expected=.5*bound*t*t
        assert np.all(energy<=expected+1e-22+3e-12*np.maximum(expected,energy))
        positive=expected>0
        if positive.any():maximum_ratio=max(maximum_ratio,float((energy[positive]/expected[positive]).max()))
        samples+=rows
    # A scalar affine branch gives a tight endpoint bound. A negative
    # stabilization shift gives a tight *activation* bound at t_a=1/2;
    # using the endpoint alone would miss this discontinuity.
    r=tensor([-.25,-.25]);d=tensor([.5,.5]);zero=torch.zeros(2,dtype=torch.float64)
    k=tensor([2.,2.]);s=tensor([0.,-.5])
    scalar=normal_activation_curvature(r,d,zero,s,k)
    assert torch.equal(scalar,tensor([.125,2.]))
    assert scalar[0]/2==.5*k[0]*(r[0]+d[0])**2
    assert scalar[1]*.5**2/2==.5*k[1]*(-s[1])**2
    assert not bool(normal_activation_curvature(r,zero,zero,zero,k).any())
    assert not bool(normal_activation_curvature(-r,d,zero,zero,k).any()) # already loaded
    assert not bool(normal_activation_curvature(r,d,zero,zero,zero).any())
    frozen=normal_activation_curvature(r.clone().requires_grad_(),d,zero,zero,k)
    assert not frozen.requires_grad
    rejected=[]
    for name,values in [('negative_remainder',(r,d,-torch.ones_like(r),zero,k)),
                        ('negative_material',(r,d,zero,zero,-k)),
                        ('nonfinite',(r,d+float('nan'),zero,zero,k))]:
        try:normal_activation_curvature(*values)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    result={'status':'NORMAL_ACTIVATION_MAJORANT_INDEPENDENT_SO3_PATH_PASS','device':'cpu',
        'original_random_rows':rows,'sampled_path_states':samples,'maximum_path_upper_bound_excess':maximum_path_excess,
        'maximum_sampled_normal_energy_bound_ratio':maximum_ratio,
        'world_endpoint_pure_rotation_and_affine_particle_paths_verified':True,
        'negative_stabilization_jump_and_affine_endpoint_tight_examples_verified':True,
        'zero_motion_zero_material_and_active_rows_zero_addition':True,'coefficient_decision_frozen':True,
        'invalid_cases_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,
        'module_sha256':hashlib.sha256((ROOT/'src/wp_vbd/contact_activation_bound.py').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Independent finite sampling plus tight scalar edge cases supporting the stated analytic path/normal-energy bound. Prototype only: no solver acceptance integration, all-time CCD, active-friction/joint energy bound, training or native task claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

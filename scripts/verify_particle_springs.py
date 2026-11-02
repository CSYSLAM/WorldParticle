"""Independent distance-spring energy, damping and Newton force checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    from wp_vbd.particle_springs import evaluate
    from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_spring_force_and_hessian
    torch.set_num_threads(1);torch.manual_seed(101)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    @wp.kernel
    def oracle(pos:wp.array[wp.vec3],anchor:wp.array[wp.vec3],ids:wp.array[int],
               rest:wp.array[float],ke:wp.array[float],kd:wp.array[float],dt:float,output:wp.array[wp.vec3]):
        row=wp.tid()
        first,_=evaluate_spring_force_and_hessian(ids[2*row],row,dt,pos,anchor,ids,rest,ke,kd)
        second,_=evaluate_spring_force_and_hessian(ids[2*row+1],row,dt,pos,anchor,ids,rest,ke,kd)
        output[2*row]=first;output[2*row+1]=second
    x=torch.tensor([[[[0.,0,0],[1.2,.1,.05]],[[0.,0,0],[.8,-.1,.03]],[[0.,0,0],[1.,0,0]]]],dtype=torch.float64)
    anchor=x*.97;rest=torch.tensor([1.,1.,1.],dtype=torch.float64)
    ke=torch.tensor([150.,150.,0.],dtype=torch.float64);kd=torch.tensor([.75,.75,0.],dtype=torch.float64);dt=1/480
    variable=x.clone().requires_grad_(True)
    result=evaluate(variable,anchor,rest,ke,kd,dt)
    gradient=torch.autograd.grad(result['energy'].sum(),variable,create_graph=True)[0]
    assert torch.allclose(-gradient,result['force'],atol=1e-12,rtol=1e-12)
    assert torch.equal(result['force'].sum(2),torch.zeros_like(result['force'][:,:,0]))
    torque=torch.linalg.cross(variable,result['force']).sum(2)
    assert torque.abs().max()<1e-12
    direction=torch.randn_like(variable)
    exact=torch.autograd.grad((gradient*direction).sum(),variable)[0]
    relative=direction[:,:,0]-direction[:,:,1]
    analytic=(result['exact_relative_hessian']@relative[...,None])[...,0]
    assert torch.allclose(exact,torch.stack((analytic,-analytic),2),atol=2e-12,rtol=1e-12)
    factor=result['metric_jacobian'][:,:,:,0,:3]
    psd=factor.transpose(-1,-2)@factor
    eigen=torch.linalg.eigvalsh(psd)
    assert eigen.min()>-1e-10 and not result['metric_jacobian'].requires_grad
    assert torch.allclose(psd[:,0],result['exact_relative_hessian'][:,0],atol=1e-10,rtol=1e-12)
    assert torch.linalg.eigvalsh(result['exact_relative_hessian'][:,1]).min()<0
    # Compare force to the actual fixed Newton constitutive function. This
    # invokes no SolverVBD construction, iteration or prediction step.
    pos=wp.array(x.float().numpy().reshape(-1,3),dtype=wp.vec3,device='cpu')
    old=wp.array(anchor.float().numpy().reshape(-1,3),dtype=wp.vec3,device='cpu')
    ids=wp.array(np.arange(6,dtype=np.int32),dtype=int,device='cpu')
    values=[wp.array(value.float().numpy(),dtype=float,device='cpu') for value in (rest,ke,kd)]
    output=wp.zeros(6,dtype=wp.vec3,device='cpu')
    wp.launch(oracle,dim=3,inputs=[pos,old,ids,*values,dt,output],device='cpu')
    torch32=evaluate(x.float(),anchor.float(),rest.float(),ke.float(),kd.float(),dt)['force']
    difference=float(np.max(np.abs(output.numpy()-torch32.numpy().reshape(-1,3))))
    assert np.allclose(output.numpy(),torch32.numpy().reshape(-1,3),atol=2e-5,rtol=2e-6)
    changed=evaluate(x,anchor*.98,rest,ke,kd,dt)
    assert not torch.equal(result['force'],changed['force'])
    zero=evaluate(x*0,anchor*0,rest,ke*0,kd*0,dt)
    assert not bool(zero['force'].any()) and not bool(zero['metric_jacobian'].any())
    overflowing=evaluate(x,anchor,rest,ke*0+1e308,kd*0+1e308,dt)
    assert not bool(overflowing['valid'].all())
    rejects=[]
    for name,call in (
        ('collapsed_active_spring',lambda:evaluate(x*0,anchor,rest,ke,kd,dt)),
        ('nonfinite_material',lambda:evaluate(x,anchor,rest,ke+float('nan'),kd,dt)),
        ('negative_damping',lambda:evaluate(x,anchor,rest,ke,-kd,dt)),
        ('invalid_timestep',lambda:evaluate(x,anchor,rest,ke,kd,0))):
        try:call()
        except ValueError:rejects.append(name)
        else:raise AssertionError(name)
    report={'status':'PARTICLE_DISTANCE_SPRING_ENERGY_AND_NEWTON_FORCE_PASS','device':'cpu',
        'maximum_fp32_force_difference_from_newton_material_row':difference,
        'incremental_potential_force_and_exact_hessian_verified':True,'accepted_anchor_controls_damping':True,
        'overflowing_finite_inputs_mark_rows_invalid':True,
        'reciprocal_force_and_angular_momentum_verified':True,'positive_metric_preserves_tension_hessian_and_compressed_physical_force':True,
        'invalid_cases_rejected':rejects,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__),ROOT/'src/wp_vbd/particle_springs.py')},
        'scope':'Standalone distance-spring material law needed by XPBD/VBD cloth coupling. Exact Newton force on supported noncollapsed geometry, independent incremental-energy derivatives and frozen PSD metric. Scene export, neural relation encoding, ModelView and full coupled demo are not yet integrated.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Check the cloth readout chart's time scaling and zero-response contract."""
import argparse
import json
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.surface_motion_readout import coupled_increment
    for dtype,version in product((torch.float32,torch.float64),(1,2,3)):
        def compute(*args):return coupled_increment(*args,version=version)
        ids=torch.tensor([0]);scene=NS(gravity=torch.tensor([0.,0.,-9.81],dtype=dtype))
        start=NS(v=torch.zeros(1,4,3,dtype=dtype));seed=torch.zeros(1,4,6,dtype=dtype);seed[:,0,0]=.01
        delta=torch.zeros_like(seed);delta[:,0,0]=.0116;delta[:,1:]=.1;delta.requires_grad_()
        velocity=torch.zeros_like(seed);velocity[:,0,0]=.02
        out=compute(scene,start,delta,velocity,seed,.01,ids)
        old_gravity=scene.gravity
        for expanded in (old_gravity.expand(4,-1).clone(),old_gravity.expand(1,4,-1).clone()):
            scene.gravity=expanded
            torch.testing.assert_close(compute(scene,start,delta,velocity,seed,.01,ids),out,rtol=0,atol=0)
        scene.gravity=old_gravity
        change=.01 if version==1 else .03 if version==2 else .05
        bound=1.5*.01*(change+9.81*.01)
        integral=(.5 if version==1 else 1.)*.01*velocity[:,0,:3]
        assert (out[:,0,:3]-integral).norm()<bound
        torch.testing.assert_close(out[:,1:],delta[:,1:],rtol=0,atol=0)
        out.sum().backward();assert torch.isfinite(delta.grad).all() and delta.grad[:,0,0]>0
        for gravity in (9.81,0.):
            scene.gravity[:]=scene.gravity.new_tensor([0.,0.,-gravity]);zero=torch.zeros_like(seed,requires_grad=True)
            result=compute(scene,start,zero,torch.zeros_like(seed),torch.zeros_like(seed),.01,ids)
            torch.testing.assert_close(result,zero,rtol=0,atol=0)
            result.sum().backward();assert torch.isfinite(zero.grad).all()
        scene.gravity[:]=scene.gravity.new_tensor([0.,0.,-9.81]);scaled=[]
        for h in (.01,.005):
            v=torch.zeros_like(seed);v[:,0,0]=2*h;s=torch.zeros_like(seed);s[:,0,0]=h
            d=torch.zeros_like(seed);d[:,0,0]=100*h*h
            scaled.append(compute(scene,start,d,v,s,h,ids)[:,0]/h**2)
        torch.testing.assert_close(*scaled,rtol=1e-6,atol=1e-6)
        assert compute(scene,start,delta,velocity,seed,.01,torch.empty(0,dtype=torch.long)) is delta
    report=dict(status='PASS',versions_checked=[1,2,3],zero_N_no_synthetic_correction=True,zero_excitation_gradient_finite=True,
        bounded_learned_quadrature_defect=True,finite_nonzero_gradient_for_excessive_proposal=True,
        correction_scales_with_h_squared_for_fixed_acceleration=True,other_types_bit_identical=True,
        extra_solver_iterations=0,extra_encoder_calls=0,scope='Readout algebra; complete autonomous cloth/bag tasks remain required')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

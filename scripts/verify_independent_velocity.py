"""Check endpoint semantics, shape stabilization and prescribed velocities."""
import json,sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    import torch
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import MixedSolver
    d=torch.float64;h=.01;a=torch.tensor(-9.81,dtype=d,requires_grad=True)
    q=torch.zeros(1,2,4,dtype=d);q[...,3]=1.;zeros=torch.zeros(1,2,3,dtype=d)
    start=State(zeros,q,zeros.clone(),zeros.clone())
    seed_v=torch.stack((a*h,a*0,a*0))[None,None].expand(1,2,-1)
    # Four native semi-implicit substeps: same endpoint speed, different
    # quadrature for position from the one-step analytic predictor.
    reference_x=a*h*h*(4+1)/(2*4)
    def run(independent,shape_offset=0.):
        x=zeros.clone();x[0,0,0]=reference_x+shape_offset
        v=zeros.clone();v[0,0,0]=x[0,0,0]/h;v[0,1]=torch.tensor([.2,.3,.4],dtype=d)
        w=zeros.clone();w[0,1]=.3
        response=NS(independent_velocity=independent,last_seed_velocity=torch.cat((seed_v,zeros),-1),
            last_velocity=torch.zeros(1,2,6,dtype=d),last_scale=torch.ones(1,dtype=d),
            last_proposal=None,last_seed_pose=None,last_contact_trust=None,last_material_boundary=None,
            seed_preconditioned=True,actuator_trust=False,contact_increment_projection=False,material_boundary=False,
            material_strain=True,incremental_motion=True,excitation_gated=True,input_contract='test')
        model=NS(config={},shared_material_head=None,training=False,direct_response=response,terminal_velocity=None,
            _forward_step=lambda *args,**kwargs:(State(x,q,v,w),{'accepted':torch.tensor([True])}))
        scene=NS(dof=torch.tensor([[1,1,1,1,1,1],[0,0,0,0,0,0]],dtype=torch.bool),mimic_spec=None)
        return MixedSolver._step_with_velocity(model,scene,start,h,True,None,None)[0]
    old=run(False);new=run(True);stabilized=run(True,.003)
    assert abs(float(old.v[0,0,0].detach())-float(a.detach()*h*.625))<1e-14
    assert torch.allclose(new.v[0,0,0],a*h,atol=1e-14)
    assert torch.equal(stabilized.v,new.v),'Position stabilization must not be forced into endpoint speed'
    assert torch.equal(new.v[0,1],torch.tensor([.2,.3,.4],dtype=d)) and torch.equal(new.omega[0,1],torch.full((3,),.3,dtype=d))
    gradient=torch.autograd.grad(new.v[0,0,0],a)[0]
    assert abs(float(gradient)-h)<1e-14,'Keep differentiable analytic dynamics across learned rollout steps'
    out=ROOT/'outputs/direct_v38';out.mkdir(exist_ok=True)
    report=dict(status='PASS',four_substep_endpoint_speed_correct=True,geometric_position_correction_does_not_add_velocity=True,
        prescribed_linear_and_angular_velocities_preserved=True,differentiable_seed_velocity=True,
        old_speed=float(old.v[0,0,0].detach()),new_speed=float(new.v[0,0,0].detach()),
        true_speed=float(a.detach()*h),scope='Endpoint contract, not a complete-task or arbitrary-step stability proof')
    (out/'endpoint_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':main()

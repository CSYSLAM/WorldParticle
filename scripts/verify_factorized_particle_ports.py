"""Compare affine particle port operators with their full 3x6 Jacobians."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_system import ContactMetric
    from wp_vbd.physical_loads import _weighted,owner_loads
    torch.set_num_threads(1);torch.manual_seed(111)
    cases=[]
    for dtype in (torch.float32,torch.float64):
        batch,nodes=2,8
        owners=torch.tensor([[0,1,2,-1],[3,4,5,6],[1,3,5,-1]])
        weights=torch.rand(3,2,4,dtype=dtype)*(owners[:,None]>=0)
        weights/=weights.sum(-1,keepdim=True)
        ports=PointPorts(owners,weights,torch.zeros(3,2,dtype=torch.bool),
                         torch.zeros(3,2,3,dtype=dtype),torch.zeros(nodes,dtype=torch.bool))
        x=torch.randn(batch,nodes,3,dtype=dtype);q=torch.randn(batch,nodes,4,dtype=dtype)
        state=State(x,q,x*0,x*0);com=x.new_zeros(nodes,3)
        jacobian=ports.geometry(state,com)[1]
        force=torch.randn(batch,3,2,3,dtype=dtype,requires_grad=True)
        velocity=torch.randn(batch,nodes,6,dtype=dtype,requires_grad=True)
        full_force=ports.owner_wrenches(jacobian,force);factored_force=ports.owner_wrenches(None,force)
        full_velocity=ports.point_velocity(jacobian,velocity);factored_velocity=ports.point_velocity(None,velocity)
        tolerance=2e-6 if dtype==torch.float32 else 2e-13
        assert torch.allclose(full_force,factored_force,atol=tolerance,rtol=tolerance)
        assert torch.allclose(full_velocity,factored_velocity,atol=tolerance,rtol=tolerance)
        assert not bool(factored_force[...,3:].any())
        probe=torch.randn(batch,nodes,6,dtype=dtype)
        full_pullback=ports.pullback(jacobian,force);factored_pullback=ports.pullback(None,force)
        full_grad=torch.autograd.grad((full_pullback*probe).sum(),force)[0]
        factored_grad=torch.autograd.grad((factored_pullback*probe).sum(),force)[0]
        assert torch.allclose(full_grad,factored_grad,atol=tolerance,rtol=tolerance)
        full_velocity_grad=torch.autograd.grad(full_velocity.square().sum(),velocity)[0]
        factored_velocity_grad=torch.autograd.grad(factored_velocity.square().sum(),velocity)[0]
        assert torch.allclose(full_velocity_grad,factored_velocity_grad,atol=tolerance,rtol=tolerance)
        factor=torch.randn(batch,3,3,3,dtype=dtype)
        metric=(factor@factor.transpose(-1,-2))*torch.tensor([[1,0,0],[0,1,0]],dtype=dtype)[:,:,None,None]
        full_term=ports.metric_term(jacobian,metric,compact=True)
        factored_term=ports.metric_term(None,metric,compact=True)
        assert torch.equal(full_term.ids,factored_term.ids) and torch.equal(full_term.jacobian,factored_term.jacobian)
        assert torch.equal(full_term.weight,factored_term.weight)
        local=torch.eye(6,dtype=dtype)[None,None].repeat(batch,nodes,1,1)
        dof=torch.ones(nodes,6,dtype=torch.bool);dof[0]=False
        full_metric=ContactMetric(local,[full_term],dof);factored_metric=ContactMetric(local,[factored_term],dof)
        basis=torch.eye(nodes*6,dtype=dtype).reshape(1,nodes,6,nodes*6).expand(batch,-1,-1,-1)
        assert torch.equal(full_metric(basis),factored_metric(basis))
        assert torch.equal(full_metric.diagonal,factored_metric.diagonal)
        contacts=SimpleNamespace(ports=ports);valid=torch.ones(batch,3,dtype=torch.bool)
        full_packet=_weighted('self_contact',nodes,contacts,{'jacobian':jacobian,'force':force,'valid':valid})
        factored_packet=_weighted('self_contact',nodes,contacts,{'jacobian':None,'force':force,'valid':valid})
        assert torch.allclose(full_packet.wrench,factored_packet.wrench,atol=tolerance,rtol=tolerance)
        assert torch.allclose(owner_loads(full_packet),owner_loads(factored_packet),atol=tolerance,rtol=tolerance)
        assert bool(factored_packet.wrench[:,:,0].abs().sum()>0)
        empty=ports.metric_term(None,metric*0,compact=True);assert len(empty.ids)==0
        rejected=[]
        for name,compact,probe_metric in (('noncompact_factorized_metric',False,metric),('differentiable_factorized_metric',True,metric.clone().requires_grad_())):
            try:ports.metric_term(None,probe_metric,compact=compact)
            except ValueError:rejected.append(name)
            else:raise AssertionError(name)
        cases.append({'dtype':str(dtype),'batch':batch,'physical_rows':3,'maximum_force_difference':float((full_force-factored_force).detach().abs().max()),
                      'maximum_velocity_difference':float((full_velocity-factored_velocity).detach().abs().max()),
                      'maximum_pullback_gradient_difference':float((full_grad-factored_grad).abs().max()),
                      'maximum_velocity_gradient_difference':float((full_velocity_grad-factored_velocity_grad).abs().max()),
                      'metric_rows_weights_operator_and_diagonal_bitexact':True,
                      'unmasked_owner_force_packets_verified':True,'zero_metric_empty_term_verified':True,
                      'absolute_relative_tolerance':tolerance,'invalid_cases_rejected':rejected})
    result={'status':'FACTORIZED_PARTICLE_PORT_FORCES_VELOCITIES_GRADIENTS_METRICS_PASS','device':'cpu','cases':cases,
            'new_optimizer_updates':0,'new_training_admissions':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Complete affine particle port operators; dense metric rows/weights/operator/diagonal are exact. Force/velocity contractions may differ at floating point roundoff. Shared-backbone windows and GPU resources require separate checks.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

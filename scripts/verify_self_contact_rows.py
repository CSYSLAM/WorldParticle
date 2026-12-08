"""Independent pinned local-kernel checks for VF/EE force and PSD metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.newton_source import activate_newton_source

activate_newton_source()

import warp as wp
from newton._src.geometry.kernels import triangle_closest_point
from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_self_contact_force_norm,evaluate_vertex_triangle_collision_force_hessian,evaluate_edge_edge_contact


@wp.kernel
def reference(kind:int,position:wp.array[wp.vec3],previous:wp.array[wp.vec3],triangles:wp.array2d[int],edges:wp.array2d[int],
              margin:float,stiffness:float,damping:float,mu:float,epsilon:float,dt:float,
              forces:wp.array[wp.vec3],hessians:wp.array[wp.mat33],weights:wp.array2d[float],normal:wp.array[wp.vec3]):
    if kind==9:
        point,bary,_=triangle_closest_point(position[0],position[1],position[2],position[3])
        normal[0]=wp.normalize(position[3]-point)
        weights[0,0]=bary[0];weights[0,1]=bary[1];weights[0,2]=bary[2];weights[1,3]=1.0
    else:
        st=wp.closest_point_edge_edge(position[0],position[1],position[2],position[3],1e-5)
        p=position[0]+st[0]*(position[1]-position[0]);q=position[2]+st[1]*(position[3]-position[2])
        normal[0]=wp.normalize(q-p)
        weights[0,0]=1.0-st[0];weights[0,1]=st[0];weights[1,2]=1.0-st[1];weights[1,3]=st[1]
    for slot in range(4):
        if kind==9:
            force,hessian=evaluate_vertex_triangle_collision_force_hessian(3,slot,0,position,previous,triangles,margin,stiffness,damping,mu,epsilon,dt)
            forces[slot]=force;hessians[slot]=hessian
        else:
            force,hessian=evaluate_edge_edge_contact(slot,slot,0,1,position,previous,edges,margin,stiffness,damping,mu,epsilon,dt,1e-5)
            forces[slot]=force;hessians[slot]=hessian


@wp.kernel
def scalar_reference(distance:wp.array[float],radius:wp.array[float],stiffness:wp.array[float],out:wp.array[wp.vec2]):
    i=wp.tid()
    if radius[i]>0.0 and distance[i]<radius[i]:
        g,h=evaluate_self_contact_force_norm(distance[i],radius[i],stiffness[i]);out[i]=wp.vec2(g,h)
    else:out[i]=wp.vec2(0.0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import newton
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.self_contact_rows import SelfPointContacts,begin,rows,merit,normal_potential,friction_factor,friction_potential,safe_norm
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden in local self-contact verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    rest=torch.zeros(3,dtype=torch.float64)
    epsilon=rest.new_tensor(.001)
    expected_rest_curvature=2*torch.eye(3,dtype=rest.dtype)/epsilon
    rest_curvature=torch.func.hessian(lambda slip:friction_potential(slip,epsilon))(rest)
    rest_force_gradient=torch.func.jacfwd(lambda slip:friction_factor(slip,epsilon)*slip)(rest)
    torch.testing.assert_close(rest_curvature,expected_rest_curvature)
    torch.testing.assert_close(rest_force_gradient,expected_rest_curvature)
    slips = rest.new_tensor([[.00015, -.0003, .0001], [.002, .003, -.0015]])
    distance = safe_norm(slips)
    previous_potential = torch.where(distance > epsilon, distance - epsilon / 3,
                                     distance.square() / epsilon - distance.pow(3) / (3 * epsilon.square()))
    assert torch.equal(friction_potential(slips, epsilon), previous_potential)
    scalar_cases=[(distance,radius,70.) for radius in (.2,2e-6) for distance in (-1e-6,0.,1e-7,2e-6,1e-5,.03,.1,.15,.2,.3)]
    scalar_cases.append((.1,0.,70.))
    table=np.array(scalar_cases,dtype=np.float32);out=wp.zeros(len(table),dtype=wp.vec2,device='cpu')
    wp.launch(scalar_reference,len(table),inputs=[*(wp.array(table[:,i],dtype=float) for i in range(3))],outputs=[out],device='cpu')
    d,r,k=(torch.from_numpy(table[:,i].astype(float)) for i in range(3));_,g,h=normal_potential(d,r,k)
    expected=torch.from_numpy(out.numpy().astype(float));actual=torch.stack((g,h),-1)
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-5)
    scalar_error=float(((actual-expected).abs()/expected.abs().clamp_min(1)).max())
    results=[];derivative_error=0.;minimum_eigen=0.;force_balance=0.;normal_moment=0.
    live_metric_errors = []
    for kind in (9,10):
        for distance in (.3,.15,.07,2e-6):
            for phase in ('rest','closing_slide','closing_stick','opening','common_translation'):
                if kind==9:points=np.array([[-.5,-.5,0],[.5,-.5,0],[0,.5,0],[0,0,distance]],np.float32);side=[3]
                else:points=np.array([[-.5,0,0],[.5,0,0],[0,-.5,distance],[0,.5,distance]],np.float32);side=[2,3]
                previous=points.copy();mu=0. if phase=='rest' else 1.2;kd=1.7
                if phase=='closing_slide':previous[side]+=np.array([-.002,0,.001])
                if phase=='closing_stick':previous[side]+=np.array([-.00002,0,.001])
                if phase=='opening':previous[side,2]-=.001
                # Exact dyadic common motion isolates the local law from
                # FP32 cancellation in the source's relative displacement.
                if phase=='common_translation':previous+=np.array([.015625,.03125,.0625])
                f=wp.zeros(4,dtype=wp.vec3);hh=wp.zeros(4,dtype=wp.mat33);w=wp.zeros((2,4),dtype=float);n=wp.zeros(1,dtype=wp.vec3)
                wp.launch(reference,1,inputs=[kind,wp.array(points,dtype=wp.vec3),wp.array(previous,dtype=wp.vec3),wp.array([[0,1,2]],dtype=int),wp.array([[-1,-1,0,1],[-1,-1,2,3]],dtype=int),.2,70.,kd,mu,.02,1/60],outputs=[f,hh,w,n],device='cpu')
                owners=torch.arange(4,dtype=torch.long)[None];weights=torch.from_numpy(w.numpy())[None]
                ports=PointPorts(owners,weights,torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2,3,dtype=torch.float64),torch.zeros(4,dtype=torch.bool))
                normal=torch.from_numpy(n.numpy().astype(float));normal=normal/normal.norm(dim=-1,keepdim=True)
                snapshot=SelfPointContacts(ports,normal,torch.tensor([.2],dtype=torch.float64),torch.tensor([kind]))
                x=torch.from_numpy(points.astype(float))[None].requires_grad_(True);q=torch.zeros(1,4,4,dtype=torch.float64);q[...,3]=1.;zero=torch.zeros_like(x)
                state=State(x,q,zero,zero);past=State(torch.from_numpy(previous.astype(float))[None],q,zero,zero);com=torch.zeros(4,3,dtype=torch.float64)
                context=begin(snapshot,past,com,1/60,torch.tensor([70.]),torch.tensor([kd]),torch.tensor([mu]),.02)
                result=rows(snapshot,state,com,context);force=-result['residual'][0,:,:3]
                term=result['metric_term'];j=term.jacobian[0,0,:,:,:3];weight=term.weight[0,0]
                diagonal=torch.einsum('csi,c,csj->sij',j,weight,j)
                expected_f=torch.from_numpy(f.numpy().astype(float));expected_h=torch.from_numpy(hh.numpy().astype(float))
                label=lambda message:f'{kind=} {distance=} {phase=}:\n{message}'
                torch.testing.assert_close(force,expected_f,rtol=3e-4,atol=1e-5,msg=label)
                torch.testing.assert_close(diagonal,expected_h,rtol=3e-4,atol=1e-5,msg=label)
                if distance == .07 and phase == 'closing_slide':
                    context.live_row_metric = True
                    direction = torch.zeros_like(x)
                    direction[:, side, 2] = 1.

                    def metric_diagonal(positions):
                        live = rows(snapshot, State(positions, q, zero, zero), com, context)['metric_term']
                        jacobian = live.jacobian[0, 0, :, :, :3]
                        return torch.einsum('csi,c,csj->sij', jacobian, live.weight[0, 0], jacobian)

                    live = metric_diagonal(x)
                    torch.testing.assert_close(live, diagonal)
                    analytical = (torch.autograd.grad(live.sum(), x)[0] * direction).sum()
                    with torch.no_grad():
                        delta = 1e-6 * direction
                        numerical = (metric_diagonal(x + delta) - metric_diagonal(x - delta)).sum() / 2e-6
                    torch.testing.assert_close(analytical, numerical, rtol=1e-7, atol=1e-7)
                    assert float(analytical.abs()) > 0.
                    live_metric_errors.append(float((analytical - numerical).abs()))
                    context.live_row_metric = False
                dense=torch.einsum('ci,c,cj->ij',j.flatten(1),weight,j.flatten(1))
                minimum_eigen=min(minimum_eigen,float(torch.linalg.eigvalsh(dense).min()/dense.abs().max().clamp_min(1)))
                force_balance=max(force_balance,float(force.sum(0).abs().max()/force.abs().max().clamp_min(1)))
                moment=torch.linalg.cross(x[0],force,dim=-1).sum(0)
                if mu==0:normal_moment=max(normal_moment,float(moment.abs().max()/force.abs().max().clamp_min(1)))
                frozen={key:result[key].detach() for key in ('normal_load','damping_active')}
                gradient=torch.autograd.grad(merit(snapshot,state,com,context,frozen).sum(),x)[0]
                error=float((gradient-result['residual'][...,:3]).abs().max()/result['residual'].abs().max().clamp_min(1));derivative_error=max(derivative_error,error)
                assert error<1e-9 and bool(torch.isfinite(gradient).all())
                results.append({'kind':kind,'distance':distance,'phase':phase,'maximum_force_difference':float((force-expected_f).abs().max()),'maximum_metric_diagonal_difference':float((diagonal-expected_h).abs().max()),'normalized_merit_derivative_error':error})
    assert minimum_eigen>-1e-12 and force_balance<1e-12 and normal_moment<1e-12
    report={'status':'PASS','device':'cpu','source_scalar_cases':len(scalar_cases),'source_port_cases':len(results),
            'live_self_metric_directional_errors':live_metric_errors,
            'self_friction_nonzero_slip_potential_bitwise_unchanged':True,
            'regularized_friction_rest_curvature':rest_curvature.diag().tolist(),
            'regularized_friction_rest_force_gradient':rest_force_gradient.diag().tolist(),
            'scalar_law_max_normalized_error':scalar_error,'force_balance_max_normalized_error':force_balance,'frictionless_moment_max_normalized_error':normal_moment,
            'metric_minimum_normalized_eigenvalue':minimum_eigen,'lagged_merit_max_normalized_derivative_error':derivative_error,
            'cases':results,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/self_contact_rows.py').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_roundoff_observation':'An initial non-dyadic common shift [0.01,0.02,0.03] at EE distance0.15 produced a 1.8775e-4 near-zero tangential force difference through FP32 cancellation; exact dyadic common motion isolates this constitutive check. No arbitrary-motion bitexact equivalence claim.',
            'scope':'Local pinned VF/EE barrier, relative damping and regularized friction on frozen four-particle ports. Includes inactive, log, continuation, stick/slide/opening and dyadic common motion. Normal forces conserve moment; tangential separated-point moment is not claimed zero. No closest-feature/candidate completeness, path guarantee, neural rollout or training admission.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

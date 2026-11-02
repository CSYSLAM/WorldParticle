"""Measure self-barrier ray curvature at a rejected real physical proposal."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'.local/softbody_gift_v93/gift_runtime_authored.npz')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v92/shared_strict.pt')
    parser.add_argument('--index',type=int,default=2100)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd import rigid_contact_solver as solver,self_contact_rows as law
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.mixed_experiment import select,external_inputs
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.protected_response import metric_action
    from wp_vbd.training_window import transfer_window
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    from wp_vbd.material_damping import damping_potential,dihedral
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(args.data,wp,newton,'cpu',state_device='cpu')
    scene.metadata['self_contact_broad_phase']='kdtree';scene.metadata['self_contact_max_rows']=1000000
    scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    states=transfer_window(states,args.index,2,'cpu')
    @functools.wraps(newton.solvers.SolverVBD.__init__)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in curvature diagnostics')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config={**stored['config']['model'],'contact_metric_ray_step':True}
    model=MixedSolver(config).train();model.load_state_dict(stored['model']);del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    original_update=solver.protected_update;original_choose=solver.choose
    captured={};observations=[];reported=set();physical_index=args.index
    def material_components(x,start,target_x,dt):
        objective=scene.objective_scene if hasattr(scene,'objective_scene') else scene
        values={'inertia':(.5*objective.mass[None,:,None]/dt**2*(x-target_x).square()).sum()}
        for key in ('tets','triangles'):
            ids=getattr(objective,key);dm=objective.tet_Dm if key=='tets' else objective.tri_Dm
            mat=objective.tet_material if key=='tets' else objective.tri_material
            points=x[:,ids];f=(points[:,:,1:]-points[:,:,:1]).transpose(-1,-2)@dm
            mu,lam=mat[:,0],mat[:,:2].sum(-1)
            determinant=(f[...,0]*so3.cofactor(f)[...,0]).sum(-1) if key=='tets' else (torch.linalg.cross(f[...,0],f[...,1]).square().sum(-1)+1e-20).sqrt()
            measure=objective.tet_volume if key=='tets' else objective.tri_area
            values[key]=(measure*(.5*mu*f.square().sum((-1,-2))+.5*lam*(determinant-1-mu/lam.clamp_min(1e-20)).square())).sum()
        selected=objective.bending_indices;ids=objective.bend_edges[selected]
        values['bending']=(.5*objective.bend_material[selected,0]*objective.bend_length[selected]*(dihedral(x[:,ids])-objective.bend_angle[selected]).square()).sum()
        values['material_damping']=damping_potential(objective,x,start.x,dt).sum()
        return values
    def remember(*pos,**kw):
        captured['metric']=pos[3];captured['residual']=pos[5]
        return original_update(*pos,**kw)
    def diagnose(scene,current,start,update,tx,tq,context,frozen,alphas,*,physics=None):
        result=original_choose(scene,current,start,update,tx,tq,context,frozen,alphas,physics=physics)
        if physical_index in reported or 'metric' not in captured or bool(result[1][:,scene.movable].any()):return result
        reported.add(physical_index)
        with torch.no_grad():
            c=context.contacts.self_contacts;ctx=context.self_contact;r=frozen['self_rows']
            derivative=torch.einsum('brpsci,brsi->brpc',r['jacobian'],update[:,c.ports.ids])
            rate=((derivative[:,:,1]-derivative[:,:,0])*c.normal).sum(-1)
            initial=r['distance'];energy0,gradient,hessian=law.normal_potential(initial,c.margin,ctx.stiffness)
            total0=physics.merit(scene,current,start,tx,tq,context,frozen).sum()
            self0=law.merit(c,current,scene.body_com,ctx,r).sum()
            metric_ray=(update*metric_action(captured['metric'],update)).sum()
            residual_ray=(captured['residual']*update).sum()
            components0=material_components(current.x,context.material_start,tx,context.dt)
            objective=scene.objective_scene if hasattr(scene,'objective_scene') else scene
            ids=objective.triangles;points=current.x[:,ids];direction=update[...,:3][:,ids]
            f=(points[:,:,1:]-points[:,:,:1]).transpose(-1,-2)@objective.tri_Dm
            df=(direction[:,:,1:]-direction[:,:,:1]).transpose(-1,-2)@objective.tri_Dm
            dc=f.transpose(-1,-2)@df+df.transpose(-1,-2)@f
            _,sigma,vh=torch.linalg.svd(f,full_matrices=False)
            rotated=vh@dc@vh.transpose(-1,-2)
            du=rotated/(sigma[..., :,None]+sigma[...,None,:]).clamp_min(1e-300)
            area=objective.tri_area;mu=objective.tri_material[:,0]
            original_shear=.5*mu*area*dc.square().sum((-1,-2))
            polar_shear=2*mu*area*du.square().sum((-1,-2))
            material=mu>0
            gram=f.transpose(-1,-2)@f
            jacobian_area=torch.linalg.cross(f[...,0],f[...,1]).norm(dim=-1)
            lam=objective.tri_material[:,:2].sum(-1)
            pressure=lam*(jacobian_area-1)-mu
            stress=mu[None,:,None,None]*torch.eye(2,dtype=f.dtype)+(
                pressure*jacobian_area)[...,None,None]*torch.linalg.inv(gram)
            stress_values,stress_frame=torch.linalg.eigh((stress+stress.transpose(-1,-2))/2)
            positive_stress=(stress_frame*stress_values.clamp_min(0)[...,None,:])@stress_frame.transpose(-1,-2)
            direction_gram=df.transpose(-1,-2)@df
            shear_probe={'original_objective_shear_ray':float(original_shear.sum()),
                         'polar_stretch_shear_ray':float(polar_shear.sum()),
                         'positive_prestress_ray':float((area*(positive_stress*direction_gram).sum((-1,-2))).sum()),
                         'signed_prestress_ray':float((area*(stress*direction_gram).sum((-1,-2))).sum()),
                         'projected_F_shear_ray':float((mu*area*df.square().sum((-1,-2))).sum()),
                         'material_minimum_singular_value':float(sigma[:,material].amin()),
                         'material_maximum_singular_value':float(sigma[:,material].amax())}
            with torch.enable_grad():
                variable=current.x.detach().clone().requires_grad_(True)
                component_graph=material_components(variable,context.material_start,tx.detach(),context.dt)
                differential={}
                for key,value in component_graph.items():
                    first=torch.autograd.grad(value,variable,create_graph=True,retain_graph=True)[0]
                    ray=(first*update[...,:3].detach()).sum()
                    second=torch.autograd.grad(ray,variable,retain_graph=True)[0]
                    differential[key]={'energy':float(value.detach()),'linear_ray':float(ray.detach()),
                                       'exact_ray_curvature':float((second*update[...,:3].detach()).sum().detach())}
            scale,valid,cap=physics.proposal_scale(scene,current,update)
            records=[]
            for alpha in [*alphas,1e-6]:
                candidate=solver.move(scene,current,update,torch.full_like(scale,alpha)*scale)
                candidate,retraction=physics.retract(scene,candidate)
                distance=c.geometry(candidate,scene.body_com,jacobian=False)[-1]
                energy1,_,hessian1=law.normal_potential(distance,c.margin,ctx.stiffness)
                effective_rate=rate*scale[:,:1]
                remainder=energy1-energy0-alpha*gradient*effective_rate
                total1=physics.merit(scene,candidate,start,tx,tq,context,frozen).sum()
                self1=law.merit(c,candidate,scene.body_com,ctx,r).sum()
                components1=material_components(candidate.x,context.material_start,tx,context.dt)
                motion,_=scene.geometry_oracle.motion(start,candidate)
                largest=torch.topk(remainder[0],min(5,remainder.shape[1])).indices
                top=[]
                for index in largest.tolist():
                    top.append({'row':index,'kind':int(c.kind[index]),'owners':c.ports.owners[index].tolist(),
                                'initial_distance':float(initial[0,index]),'candidate_distance':float(distance[0,index]),
                                'margin':float(c.margin[index]),'normal_ray_rate':float(effective_rate[0,index]),
                                'stiffness':float(ctx.stiffness[index]),'initial_hessian':float(hessian[0,index]),
                                'candidate_hessian':float(hessian1[0,index]),'normal_energy_remainder':float(remainder[0,index])})
                records.append({'alpha':alpha,'motion_valid':bool(motion.all()),'retraction_valid':bool(retraction.all()),
                                'path_valid':bool(physics.path_feasible(scene,current,candidate).all()),
                                'total_merit_difference':float(total1-total0),'self_merit_difference':float(self1-self0),
                                'other_merit_difference':float((total1-self1)-(total0-self0)),
                                'normal_energy_difference':float((energy1-energy0).sum()),
                                'normal_linear_ray':float((gradient*effective_rate).sum()),
                                'normal_local_ray_curvature':float((hessian*effective_rate.square()).sum()),
                                'normal_finite_ray_curvature':float(2*remainder.sum()/alpha**2),
                                'new_active_normal_rows':int(((initial>=c.margin)&(distance<c.margin)).sum()),
                                'entered_log_barrier_rows':int(((initial>=.5*c.margin)&(distance<.5*c.margin)).sum()),
                                'material_component_differences':{key:float(value-components0[key]) for key,value in components1.items()},
                                'largest_normal_remainders':top})
            observation={'physical_index':physical_index,'all_regular_proposals_rejected':True,'merit_before':float(total0),
                         'self_merit_before':float(self0),'residual_ray':float(residual_ray),'metric_ray_curvature':float(metric_ray),
                         'material_component_differentials':differential,
                         'triangle_stretch_metric_probe':shear_probe,
                         'geometric_proposal_cap':cap,'cap_valid':bool(valid.all()),'trials':records}
            observations.append(observation)
            print(json.dumps({'physical_index':physical_index,'metric_ray_curvature':float(metric_ray),
                              'trials':[{k:v for k,v in row.items() if k!='largest_normal_remainders'} for row in records]}),flush=True)
        return result
    solver.protected_update=remember;solver.choose=diagnose
    accepted=[]
    try:
        current=select(states,slice(0,1))
        for offset in range(2):
            physical_index=args.index+offset;captured.clear()
            set_controls(scene,states,offset);current=apply_pin_input(scene,current,states,offset);query(scene,current,wp)
            current,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(offset,offset+1)))
            accepted.append(bool(d['accepted'].all()))
            if not accepted[-1]:break
    finally:solver.protected_update=original_update;solver.choose=original_choose
    assert observations and not all(accepted),'This diagnostic requires the actual rejected physical window'
    result={'status':'SELF_CONTACT_REJECTED_RAY_CURVATURE_MEASURED','device':'cpu','demo':scene.metadata['official_demo'],
            'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'effective_model_config':config,
            'step_acceptance':accepted,'observations':observations,
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Real rejected CPU proposal with unchanged production force/metric/acceptance. Frozen-feature normal-potential ray measurements separate self and other merit terms; no nonlinear curvature correction, training or native quality is claimed.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

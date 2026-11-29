"""CPU-only frozen-contact diagnostic; analytic fields are never task weights.

Minimum-norm tangent cancellation diagnoses the existing contact envelope.
The diagnostic least-squares direction is NOT an inference implementation.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=8);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import conditioning,restore
    from wp_vbd.cached_dynamics import predict
    from wp_vbd.contact_response_trust import filter_fields_with_surface_residual,filter_fields
    from wp_vbd.actuated_response import actuated_nodes
    torch.set_num_threads(1)
    data=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=MixedSolver(c['model_config']).eval();m.load_state_dict(c['model']);m.requires_grad_(False)
    source=torch.load(data['parent_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    for k,v in source['model'].items():
        if k.startswith(('protected_response.hierarchy.','direct_response.temporal.','direct_response.adapter.','direct_response.strain_node_adapter.','direct_response.volume_node_adapter.','direct_response.volume_relation_adapter.')) or k=='direct_response.strain_relation_gain':
            assert torch.equal(v,c['model'][k]),k
    rows=[]
    with torch.no_grad():
        for index in sorted({round(i*(len(data['samples'])-1)/max(a.queries-1,1)) for i in range(a.queries)}):
            s=data['samples'][index];b,l,h=conditioning(m,s,current_encoding=False);scene=b.scene;dt=s['frame']['dt']
            contact,inverse,seed_v=restore(scene,s['contact_packet']);soft=scene.candidates.soft;ports=soft.ports;row=contact['soft_rows']
            jac=ports.relative_jacobian(row['jacobian']).double();n=soft.normal.double()
            active=row['force_eligible']&(row['raw_depth']>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]
            cloth=torch.where((scene.kind==1)&scene.movable)[0];mapping=torch.full((scene.n,),-1,dtype=torch.long);mapping[cloth]=torch.arange(len(cloth))
            participant=(ports.weights[:,1]>0)&(mapping[ports.ids]>=0);active=active&participant.any(-1)[None]
            selected=torch.where(active[0])[0]
            if not len(selected):continue
            local_j=jac.new_zeros(len(selected),3,len(cloth),3)
            for r,original in enumerate(selected.tolist()):
                for slot,node in enumerate(ports.ids[original].tolist()):
                    if mapping[node]>=0:local_j[r,:,mapping[node],:]+=jac[0,original,slot,:,:3]
            tangent=torch.eye(3,dtype=jac.dtype)[None]-n[selected,:,None]*n[selected,None,:]
            jt=torch.einsum('rij,rjns->rins',tangent,local_j).reshape(-1,3*len(cloth))
            seed_relative=torch.einsum('brsci,brsi->brc',jac,seed_v[:,ports.ids])
            target=-torch.einsum('rij,rj->ri',tangent,seed_relative[0,selected]).reshape(-1)
            cancellation=torch.linalg.lstsq(jt,target,rcond=1e-3,driver='gelsd').solution.reshape(1,len(cloth),3)
            field=seed_v.new_zeros(seed_v.shape);field[:,cloth,:3]=cancellation
            extra=torch.stack((.5*dt*field,dt*field),-2)*scene.dof[None,:,None,:]
            _,delta,velocity=predict(m,b,latent=l,history=h,readout_contact=contact)
            fields=torch.stack((delta,velocity*dt),-2)*scene.dof[None,:,None,:]
            old_residual=m.direct_response.last_surface_residual_fields
            base_filtered,_=filter_fields(scene,b.seed,b.start,fields-old_residual,dt,contact,inverse,
                preserve_relative=True,allow_seed_slip_correction=m.direct_response.learned_slip_correction,
                seed_velocity=seed_v,complete_grasp_friction=m.direct_response.complete_grasp_friction,
                allow_surface_slip_correction=m.direct_response.surface_learned_slip_correction,
                allow_surface_normal_correction=m.direct_response.surface_normal_correction)
            teacher_j=ports.relative_jacobian(soft.geometry(b.target,scene.body_com)[1]);tv=torch.cat((b.target.v,b.target.omega),-1)
            teacher=torch.einsum('brsci,brsi->brc',teacher_j,tv[:,ports.ids])
            teacher_depth=soft.geometry(b.target,scene.body_com,jacobian=False)[-1]
            supervised=active&(teacher_depth>1e-7)
            def tangent_part(value):return value-(value*n[None]).sum(-1,keepdim=True)*n[None]
            trials=[]
            for gate in (0.,.25,.5,1.):
                proposed=fields+gate*extra;residual=old_residual+gate*extra
                filtered,_=filter_fields_with_surface_residual(scene,b.seed,b.start,proposed,dt,contact,inverse,
                    surface_residual=residual,preserve_relative=True,allow_seed_slip_correction=m.direct_response.learned_slip_correction,
                    seed_velocity=seed_v,complete_grasp_friction=m.direct_response.complete_grasp_friction,
                    allow_surface_slip_correction=m.direct_response.surface_learned_slip_correction,
                    allow_surface_normal_correction=m.direct_response.surface_normal_correction)
                endpoint=seed_v+filtered[...,1,:]/dt
                own=torch.einsum('brsci,brsi->brc',jac,endpoint[:,ports.ids]);err=tangent_part(own-teacher)
                extra_relative=torch.einsum('brsci,brski->brkc',jac,(filtered-base_filtered)[:,ports.ids])
                normal_motion=(extra_relative*n[None,:,None]).sum(-1)
                normal_budget=torch.minimum(.25*row['raw_depth'].clamp_min(0),torch.full_like(row['raw_depth'],.00025))*(dt*180)**2
                normal_excess=(normal_motion.abs()-normal_budget[...,None]).clamp_min(0)
                tangent_extra=tangent_part(extra_relative[...,1,:])/dt
                seed_tangent=tangent_part(seed_relative);seed_norm=seed_tangent.norm(dim=-1)
                direction=-seed_tangent/seed_norm.clamp_min(1e-30)[...,None]
                amount=(tangent_extra*direction).sum(-1)
                orthogonal=tangent_extra-direction*amount[...,None]
                trials.append(dict(gate=gate,native_tangent_velocity_rmse_m_s=float(err[supervised].square().mean().sqrt()) if supervised.any() else None,
                    actual_tangent_speed_m_s=float(tangent_part(own)[active].norm(dim=-1).mean()),
                    correction_speed_max_m_s=float((gate*field[:,:,:3]).norm(dim=-1).max()),
                    learned_extra_normal_envelope_excess_max_m=float(normal_excess[active].max()),
                    learned_extra_normal_opening_max_m=float(normal_motion[...,0][active].clamp_min(0).max()),
                    learned_extra_tangent_orthogonal_speed_max_m_s=float(orthogonal[active].norm(dim=-1).max()),
                    learned_extra_wrong_sign_speed_max_m_s=float((-amount[active]).clamp_min(0).max()),
                    learned_extra_overcancellation_speed_max_m_s=float((amount-seed_norm)[active].clamp_min(0).max())))
            rows.append(dict(query=index,active_rows=len(selected),supervised_rows=int(supervised.sum()),
                seed_tangent_speed_m_s=float(tangent_part(seed_relative)[active].norm(dim=-1).mean()),
                teacher_tangent_speed_m_s=float(tangent_part(teacher)[supervised].norm(dim=-1).mean()) if supervised.any() else None,
                trials=trials))
    report=dict(status='DIAGNOSTIC_ONLY',checkpoint=str(a.checkpoint),data=str(a.data),queries=rows,
        least_squares_relative_svd_cutoff=1e-3,scope='Truncated minimum-norm A1-slip direction, independent of Native targets, through existing bounded contact map. Dense least-squares is CPU diagnostic only, not added to task inference or saved weights. Frozen-seed Jacobian errors are conditional, not full-task quality.',native_calls=0)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

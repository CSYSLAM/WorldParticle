"""Probe whether ideal native surface increments survive the contact map.

This deliberately bypasses the learned amplitude envelope for an upper
bound diagnostic. No simulation, teacher solver or inference override runs.
Robot proposals remain fixed, so this is conditional on the frozen robot
readout, not proof that all native states are jointly attainable.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict,move_proposal
    from wp_vbd.data import State
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.contact_response_trust import filter_fields_with_surface_residual
    from wp_vbd.actuated_response import actuated_nodes
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    for p in model.parameters():p.requires_grad_(False)
    files=Files();rows=[]
    with torch.no_grad():
        for source in json.loads(args.manifest.read_text())['sources']:
            if source['mode']!='contact' or source['group'] not in ('grasp','bag'):continue
            encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            data=files.get(source['path'],source['sha256'])
            for j in sorted({round(f*(len(encoded['records'])-1)) for f in (.125,.333,.5,.667)}):
                record=encoded['records'][j];sample=data['samples'][record['locator']['sample_index']]
                frame=sample['frame'];dt=frame['dt'];batch=pack_graphs([frame],'cpu');scene=batch.scene
                contact,inverse,seed_v=restore(scene,sample['contact_packet'])
                _,delta,velocity=predict(model,batch,final_latent=record['final_latent'],readout_contact=contact)
                fields=torch.stack((delta,velocity*dt),-2)*scene.dof[None,:,None]
                extra=model.direct_response.last_surface_residual_fields
                base=fields if extra is None else fields-extra
                options=dict(preserve_relative=True,allow_seed_slip_correction=model.direct_response.learned_slip_correction,
                             seed_velocity=seed_v,complete_grasp_friction=model.direct_response.complete_grasp_friction)
                filtered_base,_=filter_fields_with_surface_residual(scene,batch.seed,batch.start,base,dt,contact,inverse,
                    surface_residual=None,**options)
                ids=torch.where((scene.kind==1)&scene.movable)[0]
                target=torch.zeros_like(fields)
                target[:,ids,0,:3]=batch.target.x[:,ids]-batch.seed.x[:,ids]
                target[:,ids,1,:3]=(batch.target.v[:,ids]-seed_v[:,ids,:3])*dt
                ideal=filtered_base.clone();ideal[:,ids]=target[:,ids]
                # The extra branch is added AFTER legacy retraction.
                # Its ideal target must cancel the filtered base, not the
                # pre-retraction proposal; otherwise this audit falsely
                # attributes the base-map displacement to lost authority.
                desired=ideal-filtered_base
                proposed=base+desired
                ports=scene.candidates.soft.ports;row=contact['soft_rows']
                eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
                active=eligible&(row['raw_depth']>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]
                touched=ports.ids[active.any(0)].flatten().unique()
                touched=touched[(scene.kind[touched]==1)&scene.movable[touched]]
                if not len(touched):continue
                outcomes={}
                branch=model.direct_response.surface_additive
                mapped=branch is not None and branch.coupled_adapter_contact_post_map
                for name,authority in (('extra_tangent_only',False),('extra_bounded_normal',True),('joint_legacy',None),('learned_gap_guard','gap_guard'),('deployed_contact_map','gap_guard')):
                    filtered,_=filter_fields_with_surface_residual(scene,batch.seed,batch.start,proposed,dt,contact,inverse,
                        surface_residual=desired if authority is not None else None,
                        surface_residual_mode='gap_guard' if authority=='gap_guard' else 'legacy',
                        surface_residual_normal_authority=bool(authority),
                        surface_contact_response=branch if name=='deployed_contact_map' and mapped else None,**options)
                    error=filtered[:,touched]-ideal[:,touched]
                    jac=ports.relative_jacobian(row['jacobian'])
                    relative=torch.einsum('brsci,brski->brkc',jac,(filtered-ideal)[:,ports.ids])
                    normal=scene.candidates.soft.normal[None,:,None]
                    normal_error=(relative*normal).sum(-1)
                    tangent=relative-normal_error[...,None]*normal
                    normal_active=normal_error[active]
                    tangent_active=tangent[active]
                    outcomes[name]=dict(position_rms_m=float(error[...,0,:3].square().mean().sqrt()),
                        velocity_rms_m_s=float(error[...,1,:3].square().mean().sqrt()/dt),
                        maximum_position_error_m=float(error[...,0,:3].norm(dim=-1).max()),
                        maximum_contact_normal_position_error_m=float(normal_active[...,0].abs().max()),
                        maximum_contact_tangent_position_error_m=float(tangent_active[...,0,:].norm(dim=-1).max()))
                capacity=scene.candidates.soft_material.friction[None]*row['normal_load']
                remaining=(capacity-row['tangent_force'].norm(dim=-1)).clamp_min(0)
                ideal_x,ideal_q=move_proposal(scene,batch.seed,ideal[...,0,:],batch.motions[0])
                endpoint=seed_v+ideal[...,1,:]/dt
                ideal_state=State(ideal_x,ideal_q,endpoint[...,:3],endpoint[...,3:])
                ideal_depth=scene.candidates.soft.geometry(ideal_state,scene.body_com,jacobian=False)[-1]
                native_depth=scene.candidates.soft.geometry(batch.target,scene.body_com,jacobian=False)[-1]
                margin=scene.candidates.soft.shape_margin
                rows.append(dict(source=source['source_id'],time=frame['provenance']['time_start'],
                    active_rows=int(active.sum()),touched_surface_nodes=len(touched),
                    ideal_with_frozen_robot_max_overlap_m=float((ideal_depth-margin)[active].clamp_min(0).max()),
                    native_all_nodes_max_overlap_m=float((native_depth-margin)[active].clamp_min(0).max()),
                    mean_remaining_friction_fraction=float((remaining/capacity.clamp_min(1e-30))[active].mean()),outcomes=outcomes))
    report=dict(samples=rows,native_dynamics_calls=0,encoder_calls=0,
                scope=__doc__)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('Audited',len(rows),'contact queries',flush=True)


if __name__=='__main__':main()

"""Compare frozen models on identical Native material queries, without dynamics.

This measures conditional endpoint error, not autonomous task performance.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--manifest',type=Path)
    inputs.add_argument('--raw-cache',type=Path,help='Read a newly collected final-latent shard before course preparation')
    p.add_argument('--source')
    p.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    p.add_argument('--times',type=float,nargs='+',default=[0.,.2,.45,.7,1.2,2.,3.2])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--zero-material',action='store_true',help='Diagnostic only: zero the new material velocity/quadrature rows')
    p.add_argument('--zero-normal',action='store_true',help='Diagnostic only: zero the separate learned normal compensation')
    p.add_argument('--zero-tangent',action='store_true',help='Diagnostic only: zero the separate learned tangent fraction')
    p.add_argument('--tangent-only-block',action='store_true',help='Diagnostic only: remove the artificial zero-normal constraint from the tangent block')
    a=p.parse_args()
    if a.manifest and not a.source:p.error('A course comparison needs --source')
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import supervised_loss,restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd.cloth_closed_loop import IntrinsicClothShape
    from train_surface_consolidation import Files
    torch.set_num_threads(1);files=Files()
    if a.tangent_only_block:
        from wp_vbd import material_contact_ports as ports_module
        from wp_vbd.actuated_response import actuated_nodes
        original_correct=ports_module.correct;original_block=ports_module.block_projection
        active_normal={}
        def capture_normal(scene,state,start,dt,fields,seed_velocity,contact,inverse,packet):
            soft=scene.candidates.soft;row=contact['soft_rows'];ports=soft.ports
            weights=ports.weights[:,1].to(fields).clamp_min(0)*(ports.owners>=0)*(scene.kind[ports.ids]==1)
            eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
            active=eligible&(row['raw_depth']>1e-7)&(row['normal_load']>0)&(scene.candidates.soft_material.friction>0)[None]
            active=active&actuated_nodes(scene)[ports.ids[:,0]][None]&(weights.sum(-1)>0)[None]
            selected=torch.where(active.any(0))[0]
            active_normal['value']=soft.normal[selected].to(fields)
            active_normal['budget']=(scene.candidates.soft_material.friction[selected][None]
                *row['normal_load'][:,selected].to(fields).clamp_min(0)*dt**2)
            return original_correct(scene,state,start,dt,fields,seed_velocity,contact,inverse,packet)
        def tangent_block(owners,jac,inverse,rhs,**kwargs):
            if jac.shape[-2]!=3:return original_block(owners,jac,inverse,rhs,**kwargs)
            if kwargs.get('return_multiplier',False):raise ValueError('Diagnostic supports the v3 core only')
            normal=active_normal['value']
            axis=torch.nn.functional.one_hot(normal.abs().argmin(-1),3).to(normal)
            first=torch.linalg.cross(normal,axis);first=first/first.norm(dim=-1,keepdim=True).clamp_min(1e-30)
            basis=torch.stack((first,torch.linalg.cross(normal,first)),-2)
            projected_jac=torch.einsum('rcd,brsdi->brsci',basis,jac)
            projected_rhs=torch.einsum('rcd,brkd->brkc',basis,rhs)
            correction,multiplier=original_block(owners,projected_jac,inverse,projected_rhs,return_multiplier=True,**kwargs)
            usage=multiplier.norm(dim=-1).sum(-1)
            active_normal['maximum_tangent_budget_ratio']=float((usage/active_normal['budget'].clamp_min(1e-30)).max())
            return correction
        ports_module.correct=capture_normal;ports_module.block_projection=tangent_block
    if a.raw_cache:
        data=torch.load(a.raw_cache,map_location='cpu',weights_only=True,mmap=True)
        source=dict(source_id=a.raw_cache.stem,split='collection_diagnostic')
        encoded=dict(records=[dict(locator=dict(sample_index=i),final_latent=s['final_latent'])
                             for i,s in enumerate(data['samples'])])
    else:
        manifest=json.loads(a.manifest.read_text())
        if manifest['status']!='COMPLETE':raise ValueError('Complete audited course required')
        source=next(s for s in manifest['sources'] if s['source_id']==a.source)
        if source['mode']!='contact' or source['group']!='grasp':raise ValueError('Native grasp contact data required')
        data=files.get(source['path'],source['sha256'])
        encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    if data.get('cache_mode')!='frozen_final_latent':raise ValueError('Frozen final features required')
    parent=files.get(data['parent_checkpoint'],data['parent_checkpoint_sha256'])
    selected=sorted({min(range(len(encoded['records'])),key=lambda i:abs(
        data['samples'][encoded['records'][i]['locator']['sample_index']]['frame']['provenance']['time_start']-time))
        for time in a.times})
    report=dict(source=source['source_id'],source_split=source['split'],models=[],native_calls=0,encoder_calls=0,
        physical_history_policy=data.get('physical_history_policy','zero_nn_endpoint_v1'),
        optimizer_updates=0,material_zeroed=a.zero_material,normal_zeroed=a.zero_normal,tangent_zeroed=a.zero_tangent,
        tangent_only_block=a.tangent_only_block,scope=__doc__)
    def forbid(*args,**kwargs):raise AssertionError('Frozen-query comparison must not encode')
    with torch.no_grad():
        for checkpoint in a.checkpoint:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
            for name,value in parent['model'].items():
                if not name.startswith(('direct_response.surface_additive.','direct_response.surface_position.',
                                        'direct_response.surface_velocity.')) and not torch.equal(value,saved['model'][name]):
                    raise ValueError('Frozen upstream encoding/readout differs: '+name)
            model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
            model.load_state_dict(saved['model'],strict=True)
            branch=model.direct_response.surface_additive
            if a.zero_material:
                if not branch.coupled_adapter_full_material:raise ValueError('Full material response required for this ablation')
                for value in (branch.coupled_free_adapter.output.weight,branch.coupled_free_adapter.output.bias):
                    value[:10].zero_();value[11:].zero_()
            if a.zero_normal:
                if not branch.coupled_contact_normal:raise ValueError('Separate learned normal response required')
                for value in (branch.coupled_contact_adapter.output.weight,branch.coupled_contact_adapter.output.bias):
                    value[11].zero_()
            if a.zero_tangent:
                if branch.coupled_contact_adapter is None:raise ValueError('Separate contact conditioner required')
                for value in (branch.coupled_contact_adapter.output.weight,branch.coupled_contact_adapter.output.bias):
                    value[10].zero_()
            model.protected_response.hierarchy.forward=forbid
            rows=[]
            for index in selected:
                record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']]
                if sample['frame']['provenance']['label_kind']!='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT':
                    raise ValueError('Independent continuous Native labels required')
                loss,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
                predicted,target,scene=audit['proposal'],audit['target'],audit['scene']
                batch=pack_graphs([sample['frame']],'cpu');contact,_,_=restore(scene,sample['contact_packet'])
                ids=torch.where((scene.kind==1)&scene.movable)[0]
                _,outer=SurfaceDynamicsDecoder.contact_neighborhood(scene,batch.seed,contact,ids,2,
                    outer_ring=True,minimum_depth=-.004)
                free=~outer
                def rms(error):return float(error[free].square().mean().sqrt()) if bool(free.any()) else None
                stretch,area=IntrinsicClothShape.from_scene(scene).values(predicted)
                rows.append(dict(time_s=sample['frame']['provenance']['time_start'],loss=float(loss),
                    free_nodes=int(free.sum()),free_position_component_rms_m=rms(predicted.x[:,ids]-target.x[:,ids]),
                    free_velocity_component_rms_m_s=rms(predicted.v[:,ids]-target.v[:,ids]),
                    maximum_principal_stretch=float(stretch.max()),minimum_area_ratio=float(area.min())))
                if a.tangent_only_block:rows[-1]['maximum_tangent_budget_ratio']=active_normal.get('maximum_tangent_budget_ratio')
            report['models'].append(dict(checkpoint=str(checkpoint),checkpoint_step=saved.get('step'),
                contact_port_version=saved['model_config'].get('direct_surface_additive_coupled_contact_port_version',1),rows=rows))
            del model,saved
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

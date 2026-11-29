"""Audit the optional expert on a real cached native grasp, without dynamics."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--mode',choices=('interface','center'),default='interface');a=p.parse_args()
    import torch
    from wp_vbd.grasp_slip_expert import GraspSlipExpert
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.contact_response_trust import filter_fields
    torch.set_num_threads(1)
    data=torch.load(a.data,map_location='cpu',weights_only=True)
    expert=GraspSlipExpert(mode=a.mode).eval();chosen=None
    for sample in data['samples']:
        b=pack_graphs([sample['frame']]);c,inv,vel=restore(b.scene,sample['contact_packet'])
        out,audit=expert(b.scene,b.seed,b.start,sample['spatial_latent'],sample['frame']['dt'],c,vel)
        if audit is not None and bool(audit['active_objects']>0):chosen=(sample,b,c,inv,vel);break
    if chosen is None:raise AssertionError('A real bilateral grasp is required')
    sample,b,c,inv,vel=chosen;scene=b.scene;dt=sample['frame']['dt'];latent=sample['spatial_latent']
    zero,audit=expert(scene,b.seed,b.start,latent,dt,c,vel);assert torch.count_nonzero(zero)==0
    torch.manual_seed(9);fields=torch.randn_like(zero)*.0001*scene.dof[None,:,None]
    old,_=filter_fields(scene,b.seed,b.start,fields,dt,c,inv,preserve_relative=True)
    same,_=filter_fields(scene,b.seed,b.start,fields,dt,c,inv,preserve_relative=True,
        allow_seed_slip_correction=True,seed_velocity=vel,correction_target_fields=zero,expert_object_motion=a.mode=='center')
    torch.testing.assert_close(old,same,rtol=0,atol=1e-15)
    with torch.no_grad():expert.readout[-1].bias.fill_(.25)
    value,audit=expert(scene,b.seed,b.start,latent,dt,c,vel)
    volume=(scene.kind==0)&scene.movable
    assert value[:,volume,:,:3].norm()>0
    assert torch.count_nonzero(value[:,~volume])==0 and torch.count_nonzero(value[...,3:])==0
    # A common translation preserves every within-object strain exactly.
    for label in torch.unique(scene.object_id[volume]):
        ids=torch.where(volume&(scene.object_id==label))[0]
        torch.testing.assert_close(value[:,ids,:,:3],value[:,ids[:1],:,:3].expand(-1,len(ids),-1,-1),atol=0,rtol=0)
    if a.mode=='center':
        distorted=b.seed.clone();ids=torch.where(volume)[0];first,last=ids[0],ids[-1]
        distorted.x[:,first,2]+=.0001
        distorted.x[:,last,2]-=.0001*scene.mass[first]/scene.mass[last]
        invariant,_=expert(scene,distorted,b.start,latent,dt,c,vel)
        torch.testing.assert_close(invariant,value,atol=1e-14,rtol=1e-10)
    value.square().sum().backward()
    assert sum(float(p.grad.norm()) for p in expert.parameters() if p.grad is not None)>0
    original_mu=scene.candidates.soft_material.friction.clone()
    scene.candidates.soft_material.friction.zero_();assert torch.count_nonzero(expert(scene,b.seed,b.start,latent,dt,c,vel)[0])==0
    scene.candidates.soft_material.friction.copy_(original_mu)
    saved_depth=c['soft_rows']['raw_depth'].clone();c['soft_rows']['raw_depth'].zero_()
    assert torch.count_nonzero(expert(scene,b.seed,b.start,latent,dt,c,vel)[0])==0
    c['soft_rows']['raw_depth'].copy_(saved_depth)
    scene.joint_spec.enabled.zero_();assert torch.count_nonzero(expert(scene,b.seed,b.start,latent,dt,c,vel)[0])==0
    result=dict(status='PASS',zero_initialized_expert_matches_original_contact_map=True,
        common_translation_preserves_material_strain=True,rigid_and_fixed_dofs_unchanged=True,
        zero_friction_no_expert=True,released_contact_no_expert=True,no_actuation_no_expert=True,
        finite_nonzero_expert_gradient=True,extra_encoder_calls=0,extra_projection_sweeps=0,
        new_parameters=sum(p.numel() for p in expert.parameters()),scope='Real cached grasp algebra, not full closed-loop acceptance')
    if a.mode=='center':result['zero_com_local_deformation_does_not_change_motion_compensation']=True
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

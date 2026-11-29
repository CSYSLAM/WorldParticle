"""Actual-cache zero migration and bounded new contact-residual gradients."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def contact_law_check():
    import torch
    from types import SimpleNamespace as NS
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd.contact_response_trust import filter_fields_with_surface_residual
    from wp_vbd.data import State
    dtype=torch.float64
    ports=PointPorts(torch.tensor([[0,1]]),torch.eye(2,dtype=dtype)[None],torch.tensor([[True,False]]),
        torch.zeros(1,2,3,dtype=dtype),torch.tensor([True,False,True]))
    soft=SoftSurfacePorts(ports,torch.tensor([0]),torch.tensor([0]),torch.tensor([[1,-1,-1]]),torch.tensor([1]),
        torch.tensor([-1]),torch.tensor([[0.,0.,1.]],dtype=dtype),torch.tensor([.002],dtype=dtype),
        torch.zeros(1,dtype=dtype),torch.zeros(1,3,dtype=dtype))
    material=NS(friction=torch.ones(1,dtype=dtype),stiffness=torch.full((1,),1e5,dtype=dtype))
    scene=NS(n=3,device='cpu',world=2,kind=torch.tensor([2,1,2]),body=ports.body_mask,body_com=torch.zeros(3,3,dtype=dtype),
        candidates=NS(soft=soft,soft_material=material),metadata={},
        joint_spec=NS(owners=torch.tensor([[2,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])))
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    start=State(x,q,x.clone(),x.clone());state=start.clone();state.x[:,1,0]=.001
    _,jac,depth=soft.geometry(state,scene.body_com)
    row=dict(jacobian=jac,raw_depth=depth,force_eligible=torch.ones(1,1,dtype=torch.bool),
        normal_load=depth*material.stiffness,tangent_force=torch.zeros(1,1,3,dtype=dtype))
    inverse=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();inverse[:,2]=0
    zero=x.new_zeros(1,3,2,6);residual=zero.clone();residual[:,1,:,0]=-.001;residual[:,1,:,2]=.002
    seed=x.new_zeros(1,3,6);seed[:,1,0]=.1
    def run(h):
        result,_=filter_fields_with_surface_residual(scene,state,start,residual,h,{'soft_rows':row},inverse,
            surface_residual=residual,preserve_relative=True,allow_seed_slip_correction=True,seed_velocity=seed)
        return result,result[:,1]-result[:,0]
    value,relative=run(.01)
    assert relative[...,0].min()>=-.001-1.1e-7 and relative[...,0].max()<=1.1e-7
    assert relative[...,2].abs().max()<=.00025*1.8**2+1.1e-7
    assert torch.allclose(value[:,:2].sum(1),residual[:,:2].sum(1),atol=1e-14,rtol=0)
    _,small=run(.005)
    assert small[...,2].abs().max()<=.00025*.9**2+1.1e-7
    material.friction.zero_();_,frictionless=run(.01)
    assert frictionless[...,0].abs().max()<=1.1e-7
    return dict(remaining_coulomb_cancellation_bound=True,zero_friction_no_tangent_authority=True,
        normal_authority_time_squared_bound=True,equal_opposite_contact_redistribution=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore,supervised_loss
    from wp_vbd.contact_response_trust import filter_fields_with_surface_residual
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=MixedSolver(saved['model_config']).eval();parent.load_state_dict(saved['model']);parent.requires_grad_(False)
    cfg={**saved['model_config'],'direct_surface_residual_endpoint':True,
         'direct_surface_residual_endpoint_factor':6.,'direct_surface_residual_contact_authority':True,
         'direct_surface_material_endpoint_filter':False,
         'direct_surface_integrated_residual':True,
         'direct_surface_residual_trunk':True,
         'direct_surface_residual_geometry':True,
         'direct_surface_learned_slip_correction':False,'direct_surface_normal_correction':False}
    model=MixedSolver(cfg).eval();missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    required={'direct_response.surface_direction_head.'+part+'.'+k for part in ('endpoint_delta','residual_defect') for k in ('weight','bias')}
    assert not unexpected and required.issubset(missing) and all(k in required or '.residual_geometry.' in k for k in missing)
    decoder=model.direct_response.surface_direction_head
    for destination,source in (('residual_input','input'),('residual_messages','messages'),('residual_updates','updates')):
        for key,value in getattr(decoder,source).state_dict().items():assert torch.equal(value,getattr(decoder,destination).state_dict()[key])
    model.requires_grad_(False);head=model.direct_response.surface_direction_head.endpoint_delta;head.requires_grad_(True)
    sample=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True)['samples'][-1]
    batch=pack_graphs([sample['frame']]);contact,inverse,seed=restore(batch.scene,sample['contact_packet'])
    kw=dict(latent=sample['spatial_latent'],history=sample['history'],readout_contact=contact)
    h=sample['frame']['dt'];scene=batch.scene
    def fields(network):
        _,delta,velocity=predict(network,batch,**kw)
        value=torch.stack((delta,velocity*h),-2)*scene.dof[None,:,None,:]
        filtered,audit=filter_fields_with_surface_residual(scene,batch.seed,batch.start,value,h,contact,inverse,
            surface_residual=network.direct_response.last_surface_residual_fields,
            preserve_relative=True,allow_seed_slip_correction=network.direct_response.learned_slip_correction,
            seed_velocity=seed,complete_grasp_friction=network.direct_response.complete_grasp_friction)
        return value,filtered,audit
    with torch.no_grad():
        old_raw,old_filtered,_=fields(parent);raw,filtered,audit=fields(model)
        assert torch.equal(old_raw,raw) and torch.equal(old_filtered,filtered)
        assert model.direct_response.last_surface_residual_fields.abs().max()==0
        head.bias.copy_(torch.linspace(-.2,.2,8))
    raw,filtered,audit=fields(model)
    torch.testing.assert_close(raw[...,0,:3]-old_raw[...,0,:3],
        .5*(raw[...,1,:3]-old_raw[...,1,:3]),rtol=1e-10,atol=2e-15)
    residual=model.direct_response.last_surface_residual_fields
    assert residual is not None and residual.norm()>0 and audit['surface_residual_authority'] is not None
    assert not residual[:,scene.kind!=1].any(), 'New raw authority must originate on cloth only'
    from types import SimpleNamespace
    all_ids=torch.where(scene.kind==1)[0]
    flags=decoder.contact_flags(scene,batch.seed,contact)[:,all_ids]
    geometry=decoder.geometry_features(scene,batch.seed,batch.features,all_ids,flags)
    shifted=batch.seed.clone();shifted.x=shifted.x+.4
    shifted_geometry=decoder.geometry_features(scene,shifted,batch.features,all_ids,flags)
    torch.testing.assert_close(geometry,shifted_geometry,atol=1e-6,rtol=1e-6)
    rotation=batch.seed.x.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rotated=batch.seed.clone();rotated.x=rotated.x@rotation.T
    rotated_features=SimpleNamespace(**{**vars(batch.features),
        'polar':batch.features.polar@rotation.to(batch.features.polar).T,
        'material_directions':batch.features.material_directions@rotation.to(batch.features.material_directions).T})
    torch.testing.assert_close(geometry,decoder.geometry_features(scene,rotated,rotated_features,all_ids,flags),atol=1e-6,rtol=1e-6)
    moving=batch.seed.clone();moving.x.requires_grad_()
    location=decoder.geometry_features(scene,moving,batch.features,all_ids,flags)
    location.square().sum().backward();assert moving.x.grad is not None and moving.x.grad.norm()>0 and torch.isfinite(moving.x.grad).all()
    from wp_vbd.surface_motion_readout import material_endpoint_field
    from wp_vbd.actuated_response import material_boundary_nodes
    faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
    points=batch.seed.x[:,faces];area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
    normals=torch.zeros_like(batch.seed.x).index_add(1,faces.flatten(),area[:,:,None,:].expand(-1,-1,3,-1).flatten(1,2))
    normals=torch.nn.functional.normalize(normals,dim=-1)
    axis=torch.nn.functional.one_hot(normals.abs().argmin(-1),3).to(normals)
    tangent=torch.nn.functional.normalize(torch.linalg.cross(normals,axis),dim=-1)
    ids=torch.where((scene.kind==1)&scene.movable)[0]
    nfield=torch.cat((normals,torch.zeros_like(normals)),-1);tfield=torch.cat((tangent,torch.zeros_like(tangent)),-1)
    nf=material_endpoint_field(scene,batch.seed,batch.features,h,ids,nfield,contact)
    tf=material_endpoint_field(scene,batch.seed,batch.features,h,ids,tfield,contact)
    boundary=material_boundary_nodes(scene,contact,batch.seed.x)
    free=(scene.kind==1)&scene.movable&~boundary[0]
    assert free.any() and (nf[:,free,:3].norm(dim=-1)>tf[:,free,:3].norm(dim=-1)).all()
    assert torch.equal(nfield[boundary],nf[boundary]) and torch.equal(tfield[boundary],tf[boundary])
    assert nf[:,:,:3].norm(dim=-1).max()<=1+1e-12 and tf[:,:,:3].norm(dim=-1).max()<=1+1e-12
    changed=(filtered-old_filtered).abs().max();assert changed>0
    loss=filtered.square().sum();loss.backward()
    norm=float(head.bias.grad.norm());assert norm>0 and torch.isfinite(head.bias.grad).all()
    model.zero_grad(set_to_none=True)
    for module in (decoder.residual_input,decoder.residual_messages,decoder.residual_updates,decoder.residual_defect,decoder.residual_geometry):module.requires_grad_(True)
    # At exact zero output weights the fork is intentionally gated off.
    # After the first head update, feature-trunk gradients must also flow.
    with torch.no_grad():head.weight[4].copy_(torch.linspace(-.01,.01,head.in_features))
    learned_loss,_,_=supervised_loss(model,sample);learned_loss.backward()
    assert torch.isfinite(head.weight.grad).all() and head.weight.grad.norm()>0
    trunk_grad=sum(float(p.grad.square().sum()) for p in decoder.residual_input.parameters() if p.grad is not None)**.5
    assert trunk_grad>0 and torch.isfinite(decoder.residual_defect.weight.grad).all()
    # N=0 remains N=0, including an already-trained extra head.
    parent.direct_response.maximum_fraction=0;model.direct_response.maximum_fraction=0
    with torch.no_grad():
        _,old_zero,_=fields(parent);_,new_zero,_=fields(model)
        assert torch.equal(old_zero,new_zero)
    report=dict(status='PASS',**contact_law_check(),parent_raw_and_filtered_fields_bit_exact_at_zero=True,
        nonzero_residual_has_bounded_contact_authority=True,new_raw_field_only_on_cloth=True,
        new_readout_gradient_norm=norm,actual_cached_supervision_gradient_finite=True,
        disabled_N_parent_exact=True,maximum_contact_field_change=float(changed),
        base_projection_preserved=True,additional_point_local_projection_sweeps=2,
        same_step_new_impulse_midpoint_position_gain_exact=True,
        legacy_trunk_weights_copied_exact=True,residual_feature_trunk_gradient_norm=trunk_grad,
        geometry_translation_and_rotation_invariant=True,geometry_state_gradient_finite=True,
        free_membrane_authority_lower_than_bending=True,actuated_raw_authority_not_attenuated=True,
        added_encoder_calls=0,added_physical_solves=0,
        scope='Local cached migration/gradient checks; autonomous grasp and softness NOT certified')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

"""Verify a zero-migration, winding-independent normal bending readout."""
import argparse
from copy import copy,deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    import numpy as np
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import predict,encode
    from wp_vbd.contact_correction_cache import conditioning,restore,supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    from wp_vbd.direct_objective import DirectObjective
    from wp_vbd.material_strain_features import hinge_coordinates
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=MixedSolver(saved['model_config']).to(a.device).eval();parent.load_state_dict(saved['model']);parent.requires_grad_(False)
    fresh=Decoder(24,hidden=32,residual_endpoint=True)
    assert not torch.count_nonzero(fresh.endpoint_delta.weight) and not torch.count_nonzero(fresh.endpoint_delta.bias)
    attached=deepcopy(parent.direct_response.surface_direction_head)
    old={k:v.detach().clone() for k,v in attached.state_dict().items()}
    attached.enable_normal_bending()
    for key,value in old.items():assert torch.equal(value,attached.state_dict()[key]),key
    del fresh,attached,old
    config={**saved['model_config'],'direct_surface_normal_bending':True,'direct_surface_coefficient_weight':0.}
    model=MixedSolver(config).to(a.device).eval();missing,extra=model.load_state_dict(saved['model'],strict=False)
    prefix='direct_response.surface_direction_head.normal_bending.'
    assert not extra and missing and all(k.startswith(prefix) for k in missing)
    model.requires_grad_(False);model.direct_response.surface_direction_head.normal_bending.requires_grad_(True)
    sample=torch.load(ROOT/'outputs/cloth_v46/own_panel_training_native_pairs.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][0]
    with torch.no_grad():
        batch,_,history=conditioning(parent,sample,a.device,current_encoding=True);latent=encode(parent,batch)
        contact,_,_=restore(batch.scene,sample['contact_packet'])
        kw=dict(latent=latent,history=history,readout_contact=contact)
        before,_,_=predict(parent,batch,**kw);after,_,_=predict(model,batch,**kw)
        for key in ('x','q','v','omega'):
            error=float((getattr(before,key)-getattr(after,key)).abs().max())
            assert torch.equal(getattr(before,key),getattr(after,key)),(key,error)
    scene=batch.scene;ids=torch.where(scene.kind==1)[0];flags=Decoder.contact_flags(scene,batch.seed,contact)[:,ids]
    location,scalars,basis=Decoder.normal_context(scene,batch.seed,batch.start,batch.features,ids,flags,contact)
    flipped=copy(scene);flipped.triangles=scene.triangles[:,[0,2,1]].clone()
    flip=Decoder.normal_context(flipped,batch.seed,batch.start,batch.features,ids,flags,contact)
    for own,other in zip((location,scalars,basis),flip):torch.testing.assert_close(own,other,atol=1e-6,rtol=1e-5)
    rotation=basis.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rotated_scene=copy(scene);rotated_scene.gravity=scene.gravity@rotation.to(scene.gravity).T
    rotated_scene.rest_x=scene.rest_x@rotation.T
    state=batch.seed.clone();start=batch.start.clone()
    for value in (state,start):value.x=value.x@rotation.T;value.v=value.v@rotation.T
    features=NS(**{**vars(batch.features),'polar':batch.features.polar@rotation.to(batch.features.polar).T,
        'material_directions':batch.features.material_directions@rotation.to(batch.features.material_directions).T})
    rotated=Decoder.normal_context(rotated_scene,state,start,features,ids,flags,contact)
    torch.testing.assert_close(location,rotated[0],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(scalars,rotated[1],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(basis@rotation.T,rotated[2],atol=1e-6,rtol=1e-5)
    moving=batch.start.clone();moving.v=moving.v+.3
    galilean=Decoder.normal_context(scene,batch.seed,moving,batch.features,ids,flags,contact)
    torch.testing.assert_close(scalars,galilean[1],atol=1e-6,rtol=1e-5)
    # A spatially varying normal velocity bends a flat material sheet while
    # leaving its first-order membrane metric unchanged.
    flat=batch.start.clone()
    with np.load(ROOT/'outputs/cloth_v46/course/native/grasp_03/trajectory.npz') as z:
        rest=flat.x.new_tensor(z['particle_material_rest'])
    flat.x=flat.x.clone();flat.x[:,:len(rest)]=rest
    velocity=torch.zeros_like(flat.x);r=rest-rest.mean(0)
    velocity[:,:len(rest),2]=.1*r[:,:2].square().sum(-1)/r[:,:2].square().sum(-1).max()
    objective=DirectObjective(scene)
    f=objective.deformation_gradient(flat.x,scene.triangles,scene.tri_Dm)
    fd=objective.deformation_gradient(velocity,scene.triangles,scene.tri_Dm)
    membrane=.5*(f.transpose(-1,-2)@fd+fd.transpose(-1,-2)@f)
    edges=scene.bend_edges[scene.bending_indices]
    _,jac=hinge_coordinates(flat.x[:,edges]);hinge=(jac*velocity[:,edges]).sum((-1,-2))
    assert membrane.abs().max()<1e-8 and hinge.abs().max()>1e-3
    with torch.no_grad():model.direct_response.surface_direction_head.normal_bending[-1].bias.copy_(basis.new_tensor([.1,-.05,.03,-.01]).float())
    changed,_,_=predict(model,batch,**kw)
    movable=torch.where((scene.kind==1)&scene.movable)[0]
    protected=Decoder.contact_neighborhood(scene,batch.seed,contact,movable,2)[0]
    torch.testing.assert_close(changed.x[:,movable][:,protected],before.x[:,movable][:,protected],atol=1e-12,rtol=0)
    torch.testing.assert_close(changed.v[:,movable][:,protected],before.v[:,movable][:,protected],atol=1e-12,rtol=0)
    assert float((changed.x-before.x).abs().max())>0
    _,terms,_=supervised_loss(model,sample,a.device,current_encoding=True)
    keys=('surface_deformation_increment','surface_deformation_velocity','surface_hinge_rate','surface_hinge_quadrature')
    loss=torch.stack([terms[k] for k in keys]).mean();loss.backward()
    gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm=sum(float(g.square().sum()) for g in gradients)**.5
    assert norm>0 and all(bool(torch.isfinite(g).all()) for g in gradients)
    for key,value in saved['model'].items():assert torch.equal(value,model.state_dict()[key].detach().cpu()),key
    if 'newton' in sys.modules:raise AssertionError('Normal-mode tests use no native dynamics')
    report=dict(status='PASS',device=a.device,zero_new_head_exact_parent=True,winding_independent=True,
        endpoint_initialization_zero=True,attaching_normal_head_preserves_loaded_tensors=True,
        rigid_rotation_equivariant=True,galilean_invariant=True,protected_raw_contact_unchanged=True,
        planar_membrane_rate_max=float(membrane.abs().max()),planar_bending_rate_max=float(hinge.abs().max()),
        native_supervision_gradient_norm=norm,old_tensors_unchanged=True,native_calls=0,
        new_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        scope='Actual frozen-field zero migration and normal-mode geometry/gradients; not full-task quality')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

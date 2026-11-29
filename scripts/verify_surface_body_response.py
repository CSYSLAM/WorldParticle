"""Real-cache body-coupling gradients and rigid-frame/activation contracts."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from types import SimpleNamespace as NS
    from wp_vbd import math3d as so3
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import restore,supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    model.requires_grad_(False);head=model.direct_response.surface_additive.body_contact;head.requires_grad_(True)
    files=Files();source=next(s for s in json.loads(args.manifest.read_text())['sources'] if s['source_id']=='grasp_06')
    encoded=files.get(source['encoded_path'],source['encoded_sha256']);data=files.get(source['path'],source['sha256'])
    record=encoded['records'][len(encoded['records'])//4];sample=data['samples'][record['locator']['sample_index']]
    def forbid(*a,**k):raise AssertionError('Cached body calibration cannot execute the frozen encoder')
    model.protected_response.hierarchy.forward=forbid
    model.config['direct_surface_body_supervision_weight']=1.
    loss,terms,_=supervised_loss(model,sample,final_latent=record['final_latent'])
    loss.backward();norm=sum(float(p.grad.norm()) for p in head.parameters() if p.grad is not None)
    assert norm>0 and all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('direct_response.surface_additive.body_contact.'))
    batch=pack_graphs([sample['frame']],'cpu');scene=batch.scene;contact,inverse,seed=restore(scene,sample['contact_packet'])
    ids=torch.where(scene.kind==1)[0]
    context=SurfaceDynamicsDecoder.contact_context(scene,batch.seed,batch.start,sample['frame']['dt'],batch.features,ids,contact,seed)
    linear=batch.seed.x.new_full((1,scene.n,1),.1);angular=linear*2
    with torch.no_grad():
        head.output[-1].bias.copy_(torch.linspace(-.06,.06,12))
        first=head(scene,batch.seed,.005,batch.features,record['final_latent'],contact,ids,context,linear,angular,6.)
        assert first[0].norm()>0
        assert not first[0][:,~scene.body].any()
        rotation=so3.exp(batch.seed.x.new_tensor([[.2,-.3,.4]]))
        matrix=so3.matrix(rotation)[0]
        moved=batch.seed.clone();moved.x=moved.x@matrix.T;moved.v=moved.v@matrix.T;moved.omega=moved.omega@matrix.T
        moved.q=so3.multiply(rotation[:,None],moved.q)
        features=NS(**{**vars(batch.features),'polar':batch.features.polar@matrix.to(batch.features.polar).T,
            'axial':batch.features.axial@matrix.to(batch.features.axial).T})
        second=head(scene,moved,.005,features,record['final_latent'],contact,ids,context,linear,angular,6.)
        for a,b in zip(first,second):
            torch.testing.assert_close(b[...,:3],a[...,:3]@matrix.T,atol=2e-9,rtol=2e-6)
            torch.testing.assert_close(b[...,3:],a[...,3:]@matrix.T,atol=2e-9,rtol=2e-6)
        inactive={**contact,'soft_rows':{**contact['soft_rows'],'force_eligible':torch.zeros_like(contact['soft_rows']['force_eligible'])}}
        none=head(scene,batch.seed,.005,batch.features,record['final_latent'],inactive,ids,context,linear,angular,6.)
        assert all(not value.any() for value in none)
    result=dict(status='PASS',weighted_body_gradient_norm=norm,
        body_position_term=float(terms['coupled_body_position'].detach()),
        body_velocity_term=float(terms['coupled_body_velocity'].detach()),
        driven_body_outputs_only=True,inactive_candidates_zero=True,rigid_rotation_equivariant=True,
        frozen_encoder_calls=0,native_dynamics_calls=0,
        scope='Real cached physical inputs and geometric/gradient contracts; autonomous coupled-task validation still required')
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':main()

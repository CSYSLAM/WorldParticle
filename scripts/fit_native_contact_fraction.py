"""Fit one contact-slip output row from complete VBD motion observations.

All forward inputs are unchanged frozen causal samples. Future Native poses
are used only to form velocity labels; no pose target is used at inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--radius',type=int,default=2)
    p.add_argument('--ridge',type=float,default=.01)
    p.add_argument('--bag-weight',type=float,default=20.)
    p.add_argument('--transport',action='store_true',help='Fit one shared fraction against both endpoint velocity and exact Native interval transport')
    p.add_argument('--post-map',action='store_true',help='Observe the mapped parent proposal, before the existing residual gap guard')
    p.add_argument('--native-bag-transport',action='store_true',help='Fit bag contacts to actual Native interval motion, instead of preserving the old zero-fraction response')
    a=p.parse_args()
    if not 1<=a.radius<=6 or a.ridge<=0 or a.bag_weight<=0:p.error('Positive bounded observation and regularization settings required')
    if a.post_map and not a.transport:p.error('Post-map fitting requires interval transport')
    if a.native_bag_transport and not a.post_map:p.error('Native bag transport requires mapped interval observations')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import numpy as np
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd.native_motion_targets import motion_targets
    from train_surface_consolidation import Files,digest
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True,exist_ok=False)
    hashes={}
    for source in [*sorted((ROOT/'src/wp_vbd').glob('*.py')),Path(__file__).resolve(),
                   ROOT/'scripts/checkpoint_storage.py',ROOT/'scripts/train_surface_consolidation.py']:
        relative=source.relative_to(ROOT);target=a.output/'implementation_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        hashes[str(relative)]=digest(source)
    (a.output/'implementation_snapshot.json').write_text(json.dumps(hashes,indent=2)+'\n')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config={**saved['model_config'],'direct_surface_additive_coupled_adapter_integrated':True,
            'direct_surface_additive_coupled_adapter_contact_slip':True}
    if a.transport:config['direct_surface_additive_coupled_adapter_contact_transport']=True
    if a.post_map:config['direct_surface_additive_coupled_adapter_contact_post_map']=True
    model=MixedSolver(config).to(a.device).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    def forbid(*args,**kwargs):raise AssertionError('No encoder in frozen Native contact fitting')
    model.protected_response.hierarchy.forward=forbid
    branch=model.direct_response.surface_additive
    contact_adapter=branch.coupled_contact_adapter if branch.coupled_contact_adapter is not None else branch.coupled_free_adapter
    head=contact_adapter.output
    with torch.no_grad():head.weight[10].zero_();head.bias[10].zero_()
    captured={}
    feature_hook=head.register_forward_pre_hook(lambda module,args:captured.__setitem__('features',args[0].detach()))
    field_hook=branch.register_forward_pre_hook(lambda module,args:captured.__setitem__('args',args))
    files=Files();manifest=json.loads(a.manifest.read_text());references={}
    width=head.in_features+1
    gram=torch.zeros(width,width,device=a.device,dtype=torch.float64)
    rhs=torch.zeros(width,device=a.device,dtype=torch.float64)
    measurements=[];source_rows={};queries=0
    with torch.no_grad():
        for source in manifest['sources']:
            if source['group'] not in ('grasp','bag') or source['mode']!='contact':continue
            data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            for record in encoded['records']:
                if record['split']!='training':continue
                sample=data['samples'][record['locator']['sample_index']]
                captured.clear()
                _,_,audit=supervised_loss(model,sample,a.device,final_latent=record['final_latent'].to(a.device),return_proposal=True)
                meta=branch.last_adapter_contact
                if meta is None:continue
                args=captured['args'];scene,state,start,h,features=args[:5];contact=args[6];output_ids=args[7]
                tangent=meta['tangent'].detach();speed2=tangent.square().sum(-1)
                if a.transport:speed2=speed2+meta['motion_tangent'].detach().square().sum(-1)
                active=speed2>1e-12
                if not bool(active.any()):continue
                if source['group']=='grasp':
                    reference=Path(source['reference'])
                    if str(reference) not in references:
                        with np.load(reference/'trajectory.npz') as z:arrays={key:z[key].copy() for key in z.files}
                        n=arrays['particle_position'].shape[1];b=arrays['body_pose'].shape[1]
                        observed=motion_targets(arrays,scene.body_com[n:n+b].cpu().numpy(),a.radius)
                        references[str(reference)]=(arrays,observed,n,b)
                    arrays,observed,n,b=references[str(reference)]
                    index=sample['frame']['provenance']['native_index']+1
                    target_velocity=torch.zeros_like(meta['proposal_velocity'])
                    target_velocity[:,:n,:3]=torch.as_tensor(observed['particle_velocity'][index],device=a.device)[None]
                    target_velocity[:,n:n+b]=torch.as_tensor(observed['body_velocity'][index],device=a.device)[None]
                    ids,_,_,_,_,outputs=SurfaceDynamicsDecoder.graph(scene,output_ids)
                    if a.transport:
                        from wp_vbd import math3d as so3
                        endpoint=audit['target']
                        desired_motion=torch.cat(((endpoint.x-start.x)/h,
                            so3.log(so3.multiply(endpoint.q,so3.conjugate(start.q)))/h),-1)
                        _,target_tangent,target_transport=SurfaceDynamicsDecoder.contact_context(
                            scene,state,start,h,features,ids,contact,target_velocity,
                            return_tangent=True,friction_only=True,paired_velocity=desired_motion)
                        product=(target_tangent[:,outputs]*tangent).sum(-1)+(
                            target_transport[:,outputs]*meta['motion_tangent']).sum(-1)
                    else:
                        _,target_tangent=SurfaceDynamicsDecoder.contact_context(scene,state,start,h,features,ids,contact,
                            target_velocity,return_tangent=True,friction_only=True)
                        product=(target_tangent[:,outputs]*tangent).sum(-1)
                    fraction=(1-product/speed2.clamp_min(1e-20)).clamp(0,.98)
                    weight=(speed2/.02**2).clamp_max(100.)
                else:
                    if a.native_bag_transport:
                        from wp_vbd import math3d as so3
                        endpoint=audit['target']
                        desired_motion=torch.cat(((endpoint.x-start.x)/h,
                            so3.log(so3.multiply(endpoint.q,so3.conjugate(start.q)))/h),-1)
                        ids,_,_,_,_,outputs=SurfaceDynamicsDecoder.graph(scene,output_ids)
                        _,_,target_transport=SurfaceDynamicsDecoder.contact_context(scene,state,start,h,features,
                            ids,contact,torch.cat((endpoint.v,endpoint.omega),-1),return_tangent=True,
                            friction_only=True,paired_velocity=desired_motion)
                        movement=meta['motion_tangent']
                        product=(target_transport[:,outputs]*movement).sum(-1)
                        fraction=(1-product/movement.square().sum(-1).clamp_min(1e-20)).clamp(0,.98)
                        weight=a.bag_weight*(speed2/.02**2).clamp(1.,100.)
                    else:
                        fraction=torch.zeros_like(speed2)
                        weight=torch.full_like(speed2,a.bag_weight)
                hidden=captured['features']
                design=torch.cat((hidden,torch.ones_like(hidden[...,:1])),-1).double()[active]
                target=torch.atanh(fraction[active].double())
                weight=weight[active].double()
                gram+=design.T@(design*weight[:,None]);rhs+=design.T@(target*weight)
                source_rows[source['source_id']]=source_rows.get(source['source_id'],0)+len(design)
                measurements.append((design.cpu(),fraction[active].cpu(),weight.cpu(),source['group']))
                queries+=1
                if queries%120==0:print('CONTACT_FIT_QUERIES',queries,'rows',sum(source_rows.values()),flush=True)
        regularization=a.ridge*gram.diagonal().mean().clamp_min(1e-12)
        solution=torch.linalg.solve(gram+regularization*torch.eye(width,device=a.device,dtype=torch.float64),rhs)
        if not bool(torch.isfinite(solution).all()):raise ValueError('Nonfinite contact readout')
        head.weight[10].copy_(solution[:-1].to(head.weight));head.bias[10].copy_(solution[-1].to(head.bias))
    feature_hook.remove();field_hook.remove()
    statistics={}
    for design,target,weight,group in measurements:
        predicted=(design@solution.cpu()).tanh().clamp(0,1)
        row=statistics.setdefault(group,dict(rows=0,weighted_error2=0.,weight=0.,mean_fraction_sum=0.))
        row['rows']+=len(target);row['weighted_error2']+=float(((predicted-target).square()*weight).sum())
        row['weight']+=float(weight.sum());row['mean_fraction_sum']+=float(predicted.sum())
    for row in statistics.values():
        row['weighted_fraction_rmse']=(row.pop('weighted_error2')/row['weight'])**.5
        row['mean_fitted_fraction']=row.pop('mean_fraction_sum')/row['rows']
    state={key:value.detach().cpu() for key,value in model.state_dict().items()}
    prefix=('direct_response.surface_additive.coupled_contact_adapter.output.' if branch.coupled_contact_adapter is not None
            else 'direct_response.surface_additive.coupled_free_adapter.output.')
    for key,value in saved['model'].items():
        if not key.startswith(prefix):assert torch.equal(value,state[key]),key
        else:
            keep=torch.arange(len(value))!=10
            assert torch.equal(value[keep],state[key][keep]),key
    report=dict(status='FIT_COMPLETE_PENDING_AUTONOMOUS_TASKS',checkpoint=str(a.checkpoint),checkpoint_sha256=digest(a.checkpoint),
        manifest_sha256=digest(a.manifest),radius=a.radius,queries=queries,source_rows=source_rows,statistics=statistics,
        learned_parameters=width,ridge=a.ridge,bag_weight=a.bag_weight,encoder_calls=0,native_calls=0,
        shared_endpoint_and_interval_transport_supervision=a.transport,
        learned_contact_after_mapped_parent=a.post_map,
        native_bag_interval_transport_supervision=a.native_bag_transport,
        implementation_snapshot_sha256=digest(a.output/'implementation_snapshot.json'),
        fit_scope='Only new contact fraction output row; bulk/free/legacy/shared/body parameters unchanged',qualified=False)
    atomic_save(dict(model=state,model_config=config,step=saved.get('step',0),qualified=False,report=report,
        fit_state=dict(gram=gram.cpu(),rhs=rhs.cpu(),regularization=float(regularization),solution=solution.cpu())),a.output/'candidate.pt')
    (a.output/'fit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

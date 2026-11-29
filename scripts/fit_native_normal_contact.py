"""Fit the shared normal-transport contact coefficient from Native VBD data.

Only the unused contact output row11 is fitted. Material, tangent contact,
body and encoder weights remain fixed. Additional release windows require
separate Native hold/release audits; future poses are loss labels only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--release-cache',type=Path,action='append',default=[])
    parser.add_argument('--ridge',type=float,default=.01)
    parser.add_argument('--release-weight',type=float,default=10.)
    parser.add_argument('--radius',type=int,default=2)
    parser.add_argument('--opening-only',action='store_true',
                        help='Version3: learn excess separation; leave all A1 compression unchanged')
    args=parser.parse_args()
    if args.ridge<=0 or args.release_weight<=0 or not 1<=args.radius<=6:
        parser.error('Positive regularization/weight and radius1..6 are required')
    sys.modules['newton']=sys.modules['warp']=None
    import numpy as np
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss,restore
    from wp_vbd.native_motion_targets import motion_targets
    from wp_vbd.actuated_response import actuated_nodes
    from wp_vbd import math3d as so3
    from train_surface_consolidation import Files
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    branch=model.direct_response.surface_additive
    if branch is None or not branch.coupled_contact_normal:
        raise ValueError('Initialize the explicit bounded normal-contact architecture first')
    if args.opening_only != (branch.coupled_contact_normal_version>=3):
        raise ValueError('Opening-only labels and response version must agree')
    head=branch.coupled_contact_adapter.output
    with torch.no_grad():head.weight[11].zero_();head.bias[11].zero_()
    captured={}
    hook=head.register_forward_pre_hook(lambda module,inputs:captured.__setitem__('hidden',inputs[0].detach()))
    capture=branch.register_forward_pre_hook(lambda module,inputs:captured.__setitem__('inputs',inputs))
    def forbid(*a,**kw):raise AssertionError('Frozen causal encoding only; no encoder call')
    model.protected_response.hierarchy.forward=forbid
    manifest=json.loads(args.manifest.read_text())
    if manifest['status']!='COMPLETE':raise ValueError('A complete existing course is required')
    files=Files();sources=[];additional=[];references={}
    for source in manifest['sources']:
        if source['group'] in ('grasp','bag') and source['mode']=='contact':
            data=files.get(source['path'],source['sha256'])
            encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            sources.append((source,data,encoded['records']))
    for path in args.release_cache:
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        reference=Path(data['reference']);run=json.loads((reference/'run.json').read_text())
        hold=json.loads((reference/'hold_matched_audit.json').read_text())
        release=json.loads((reference/'release_response_audit.json').read_text())
        if (not data['valid_for_training'] or data.get('cache_mode')!='frozen_final_latent'
                or run['mode']!='continuous_pure_vbd_teacher' or run['status']!='COMPLETE'
                or not run['endpoint_audit']['valid'] or hold['status']!='PASS' or release['status']!='PASS'):
            raise ValueError('Passing independent Native hold and release data required')
        parent=torch.load(data['parent_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
        if digest(data['parent_checkpoint'])!=data['parent_checkpoint_sha256']:
            raise ValueError('Release feature source changed')
        for name,value in parent['model'].items():
            if not name.startswith(('direct_response.surface_additive.','direct_response.surface_position.',
                                    'direct_response.surface_velocity.')) and not torch.equal(value,saved['model'][name]):
                raise ValueError('Release encoding upstream differs: '+name)
        source=dict(source_id=path.stem,group='grasp',reference=str(reference.resolve()),
                    normal_contact_release=True)
        records=[dict(locator=dict(sample_index=i),split='training',final_latent=s['final_latent'])
                 for i,s in enumerate(data['samples'])]
        sources.append((source,data,records))
        additional.append(dict(path=str(path.resolve()),sha256=digest(path),queries=len(records),
            hold_audit_sha256=digest(reference/'hold_matched_audit.json'),
            release_audit_sha256=digest(reference/'release_response_audit.json')))
    args.output.mkdir(parents=True,exist_ok=False)
    width=head.in_features+1
    gram=torch.zeros(width,width,dtype=torch.float64);rhs=torch.zeros(width,dtype=torch.float64)
    measures=[];counts={};queries=0
    with torch.no_grad():
        for source,data,records in sources:
            for record in records:
                sample=data['samples'][record['locator']['sample_index']]
                if sample['frame']['provenance']['label_kind']!='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT':
                    if source['group']=='grasp':raise ValueError('Continuous Native grasp reference required')
                captured.clear()
                _,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
                if 'hidden' not in captured:continue
                scene,state,start,h,features,_,contact,ids=captured['inputs'][:8]
                _,_,seed_velocity=restore(scene,sample['contact_packet'])
                soft=scene.candidates.soft;ports=soft.ports;row=contact['soft_rows'];owners=ports.ids
                weights=ports.weights[:,1].to(state.x).clamp_min(0)*(ports.owners>=0)*(scene.kind[owners]==1)
                active=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
                active=active&(row['raw_depth']>1e-7)&(row['normal_load']>0)&(scene.candidates.soft_material.friction>0)[None]
                active=active&actuated_nodes(scene)[owners[:,0]][None]&(weights.sum(-1)>0)[None]
                normal=soft.normal.to(state.x)[None]
                previous=soft.geometry(start,scene.body_com,jacobian=False)[0]
                current=soft.geometry(state,scene.body_com,jacobian=False)[0]
                surface=so3.rotate(start.q[:,owners[:,0]],soft.body_local_velocity[None])*h
                jac=ports.relative_jacobian(row['jacobian'])
                seed_motion=current[:,:,1]-current[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
                seed_v=torch.einsum('brsci,brsi->brc',jac,seed_velocity[:,owners])*h+surface
                endpoint=audit['target'];future=soft.geometry(endpoint,scene.body_com,jacobian=False)[0]
                native_motion=future[:,:,1]-future[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
                target_velocity=torch.cat((endpoint.v,endpoint.omega),-1)
                if source['group']=='grasp':
                    key=source['reference']
                    if key not in references:
                        with np.load(Path(key)/'trajectory.npz') as z:arrays={k:z[k].copy() for k in z.files}
                        n=arrays['particle_position'].shape[1];b=arrays['body_pose'].shape[1]
                        references[key]=(motion_targets(arrays,scene.body_com[n:n+b].numpy(),args.radius),n,b)
                    observed,n,b=references[key];index=sample['frame']['provenance']['native_index']+1
                    target_velocity=torch.zeros_like(target_velocity)
                    target_velocity[:,:n,:3]=torch.as_tensor(observed['particle_velocity'][index])[None]
                    target_velocity[:,n:n+b]=torch.as_tensor(observed['body_velocity'][index])[None]
                    native_v=torch.einsum('brsci,brsi->brc',jac,target_velocity[:,owners])*h+surface
                else:
                    # Bag references also supervise actual transport, without
                    # treating high-frequency fine-step endpoint noise as slip.
                    native_v=native_motion
                seed_normal=torch.stack(((seed_motion*normal).sum(-1),(seed_v*normal).sum(-1)),-1)
                target_normal=torch.stack(((native_motion*normal).sum(-1),(native_v*normal).sum(-1)),-1)
                if args.opening_only:
                    seed_normal=seed_normal.clamp_min(0);target_normal=target_normal.clamp_min(0)
                speed2=seed_normal.square().sum(-1)
                active=active&(speed2>(h*1e-5)**2)
                if not bool(active.any()):continue
                fraction=(1-(seed_normal*target_normal).sum(-1)/speed2.clamp_min(1e-30)).clamp(
                    0. if args.opening_only else -.98,.98)
                hidden=captured['hidden'];full=hidden.new_zeros(len(hidden),scene.n,hidden.shape[-1]).index_copy(1,ids,hidden)
                point=(full[:,owners]*weights[None,:,:,None]).sum(-2)/weights.sum(-1).clamp_min(1e-30)[None,:,None]
                design=torch.cat((point,torch.ones_like(point[...,:1])),-1).double()[active]
                weight=(speed2/(h*.005)**2).clamp_max(100.)[active]
                if source.get('normal_contact_release'):weight=weight*args.release_weight
                target=fraction[active];split=record['split']
                if split=='training':
                    gram+=design.T@(design*weight[:,None]);rhs+=design.T@(torch.atanh(target)*weight)
                measures.append((design,target,weight,split,source['source_id']))
                counts[source['source_id']]=counts.get(source['source_id'],0)+len(design);queries+=1
                if queries%120==0:print('NORMAL_FIT',queries,'rows',sum(counts.values()),flush=True)
        ridge=args.ridge*gram.diagonal().mean().clamp_min(1e-12)
        solution=torch.linalg.solve(gram+ridge*torch.eye(width,dtype=torch.float64),rhs)
        if not bool(torch.isfinite(solution).all()):raise ValueError('Nonfinite normal contact coefficients')
        head.weight[11].copy_(solution[:-1].to(head.weight));head.bias[11].copy_(solution[-1].to(head.bias))
    hook.remove();capture.remove()
    updated=model.state_dict();prefix='direct_response.surface_additive.coupled_contact_adapter.output.'
    for name,value in saved['model'].items():
        if name in (prefix+'weight',prefix+'bias'):
            keep=torch.arange(len(value))!=11
            if not torch.equal(value[keep],updated[name][keep]):raise AssertionError('Another contact row changed')
        elif not torch.equal(value,updated[name]):raise AssertionError('Frozen tensor changed: '+name)
    statistics={}
    for design,target,weight,split,source in measures:
        prediction=(design@solution).tanh()
        if args.opening_only:prediction=prediction.clamp_min(0)
        item=statistics.setdefault(split,dict(weight=0.,squared_error=0.,rows=0))
        item['weight']+=float(weight.sum());item['squared_error']+=float(((prediction-target).square()*weight).sum());item['rows']+=len(target)
    for item in statistics.values():item['weighted_fraction_rmse']=(item.pop('squared_error')/item['weight'])**.5
    snapshot={}
    for path in [*sorted((ROOT/'src/wp_vbd').glob('*.py')),Path(__file__).resolve()]:
        rel=path.relative_to(ROOT);out=args.output/'implementation_snapshot'/rel;out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,out);snapshot[str(rel)]=digest(path)
    report=dict(status='FIT_COMPLETE_TASKS_PENDING',source_checkpoint=str(args.checkpoint.resolve()),
        source_sha256=digest(args.checkpoint),manifest_sha256=digest(args.manifest),additional_release_caches=additional,
        learned_parameters=width,opening_only=args.opening_only,source_rows=counts,statistics=statistics,encoder_calls=0,native_calls=0,
        approximation='Ridge fits the point-averaged logit; actual runtime averages node tanh gains and applies an impulse budget.',
        scope='Offline normal-contact calibration only; full grasp, release, bag and twist checks still required')
    (args.output/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'implementation_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    atomic_save(dict(gram=gram,rhs=rhs,regularization=ridge,solution=solution,report=report),args.output/'fit_recovery.pt')
    result=dict(saved,model={k:v.detach().cpu() for k,v in updated.items()},qualified=False,
        stage='native_normal_contact_fit_v56',normal_contact_fit=report)
    atomic_save(result,args.output/'candidate.pt')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

"""ONE-query decoder diagnosis; outputs are never an accepted task model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample',type=int,default=-1)
    p.add_argument('--updates',type=int,default=100)
    p.add_argument('--geometry',action='store_true')
    p.add_argument('--object-scale',action='store_true')
    p.add_argument('--oracle',action='store_true',help='Independent per-node outputs for capacity diagnosis; never saved as a model')
    p.add_argument('--material-filter',action='store_true',help='Reproduce the rejected extra anisotropic attenuation')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict,device_values,cpu
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    data=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True);sample=data['samples'][a.sample]
    if sample['frame']['provenance']['label_kind'] not in ('PURE_NATIVE_VBD_SAME_OWN_START','PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT'):
        raise ValueError('Independent native endpoint required')
    source=torch.load(data['parent_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    if hashlib.file_digest(Path(data['parent_checkpoint']).open('rb'),'sha256').hexdigest()!=data['parent_checkpoint_sha256']:
        raise ValueError('Cache parent changed')
    for key,value in source['model'].items():
        if key not in saved['model'] or not torch.equal(value,saved['model'][key]):
            raise ValueError('Fixed A1/encoder/old response no longer matches own-state cache: '+key)
    config={**saved['model_config'],'direct_surface_residual_endpoint':True,
        'direct_surface_residual_contact_authority':True,'direct_surface_integrated_residual':True,
        'direct_surface_residual_trunk':True,'direct_surface_residual_geometry':a.geometry,
        'direct_surface_residual_object_scale':a.object_scale,
        'direct_surface_material_endpoint_filter':a.material_filter,
        'direct_surface_learned_slip_correction':False,'direct_surface_normal_correction':False}
    model=MixedSolver(config).to(a.device).eval();missing,extra=model.load_state_dict(saved['model'],strict=False)
    allowed=('direct_response.surface_direction_head.endpoint_delta.','direct_response.surface_direction_head.residual_defect.',
        'direct_response.surface_direction_head.residual_geometry.')
    if extra or not all(k.startswith(allowed) for k in missing):raise ValueError('Unexpected migration')
    groups={'trunk':[],'head':[]}
    for name,parameter in model.named_parameters():
        train=not a.oracle and name.startswith(('direct_response.surface_direction_head.residual_','direct_response.surface_direction_head.endpoint_delta.'))
        parameter.requires_grad_(train)
        if train:groups['head' if any(part in name for part in ('endpoint_delta.','residual_defect.')) else 'trunk'].append(parameter)
    batch=pack_graphs([sample['frame']],a.device);contact,_,_=restore(batch.scene,sample['contact_packet'])
    decoder=model.direct_response.surface_direction_head
    ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
    free=ids[~decoder.contact_neighborhood(batch.scene,batch.seed,contact,ids,2)[0]]
    if not len(free):raise ValueError('Free cloth nodes required')
    kw=dict(latent=sample['spatial_latent'].to(a.device),history=device_values(sample['history'],a.device),readout_contact=contact)
    # All variants share EXACTLY this zero-new-residual parent normalizer,
    # regardless of the source checkpoint's already-trained extra heads.
    backup={name:cpu(getattr(decoder,name).state_dict()) for name in ('endpoint_delta','residual_defect')}
    with torch.no_grad():
        for name in backup:
            getattr(decoder,name).weight.zero_();getattr(decoder,name).bias.zero_()
        parent,_,_=predict(model,batch,**kw)
        for name,state in backup.items():getattr(decoder,name).load_state_dict(state)
    vscale=(parent.v-batch.target.v)[:,free].square().mean().clamp_min(1e-12)
    xscale=(parent.x-batch.target.x)[:,free].square().mean().clamp_min(1e-14)
    hooks=[]
    if a.oracle:
        oracle_velocity=torch.nn.Parameter(torch.zeros(1,len(ids),8,device=a.device))
        oracle_position=torch.nn.Parameter(torch.zeros_like(oracle_velocity))
        hooks=[decoder.endpoint_delta.register_forward_hook(lambda module,args,result:oracle_velocity),
            decoder.residual_defect.register_forward_hook(lambda module,args,result:oracle_position)]
        parameters=[oracle_velocity,oracle_position];optimizer=torch.optim.Adam(parameters,lr=.03)
    else:
        parameters=[parameter for group in groups.values() for parameter in group]
        optimizer=torch.optim.AdamW([dict(params=groups['trunk'],lr=.0003),dict(params=groups['head'],lr=.001)],weight_decay=.001)
    a.output.mkdir(parents=True,exist_ok=False);budget=GpuBudget(a.device,12.);began=time.perf_counter();rows=[]
    for update in range(a.updates+1):
        optimizer.zero_grad(set_to_none=True);prediction,_,_=predict(model,batch,**kw)
        velocity=(prediction.v-batch.target.v)[:,free].square().mean()/vscale
        position=(prediction.x-batch.target.x)[:,free].square().mean()/xscale
        value=velocity+position
        if not torch.isfinite(value):raise ValueError('Nonfinite diagnostic loss')
        if update%10==0 or update==a.updates:
            row=dict(update=update,velocity_error_ratio=float(velocity.detach()),position_error_ratio=float(position.detach()))
            rows.append(row);print(json.dumps(row),flush=True)
        if update<a.updates:
            value.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,10.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite diagnostic gradient')
            optimizer.step();budget.observe()
    for hook in hooks:hook.remove()
    if 'newton' in sys.modules:raise AssertionError('Native solver must not be imported')
    report=dict(scope='One TRAINING endpoint, pre-contact free nodes only; NOT an autonomous task model or independent benchmark',
        checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest(),
        data=str(a.data),sample=a.sample,provenance=sample['frame']['provenance'],
        oracle=a.oracle,geometry=a.geometry,object_rest_scale=a.object_scale,material_filter=a.material_filter,steps=rows,free_nodes=len(free),
        normalization='Zero-new-residual parent mean square error, common to all variants',
        velocity_mse_normalizer=float(vscale),position_mse_normalizer=float(xscale),
        wall_seconds=time.perf_counter()-began,gpu=budget.report(),native_solver_calls=0,task_pass=False)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not a.oracle:
        atomic_save(dict(model=cpu(model.state_dict()),model_config=config,optimizer=cpu(optimizer.state_dict()),
            step=a.updates,report=report,rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else []),a.output/'diagnostic.pt')


if __name__=='__main__':main()

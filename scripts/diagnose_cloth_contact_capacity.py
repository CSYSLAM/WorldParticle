"""Single-query capacity diagnosis; no trained task weights are saved."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--sample',type=int,default=64);p.add_argument('--updates',type=int,default=80);p.add_argument('--contact-version',type=int,choices=(1,2,3),default=1);a=p.parse_args()
 import torch
 from wp_vbd.mixed_solver import MixedSolver
 from wp_vbd.contact_correction_cache import supervised_loss
 torch.set_num_threads(1);torch.manual_seed(20261124)
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True);data=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True);sample=data['samples'][a.sample]
 assert data['valid_for_training']
 # Cached latent/history proof; no state/target is retargeted.
 source=torch.load(data['parent_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
 for k,v in source['model'].items():
  if k.startswith(('protected_response.hierarchy.','direct_response.temporal.','direct_response.adapter.','direct_response.strain_node_adapter.','direct_response.volume_node_adapter.','direct_response.volume_relation_adapter.')) or k=='direct_response.strain_relation_gain':assert torch.equal(v,saved['model'][k]),k
 cases=[]
 for normal in (True,False):
  for mode in ({1:'shared_linear_readout',2:'shared_contextual_mlp_v2',3:'shared_slip_gate_v3'}[a.contact_version],'independent_node_logits_oracle'):
   torch.manual_seed(20261124)
   cfg={**saved['model_config'],'direct_surface_contact_response':True,'direct_surface_contact_feature_source':'legacy','direct_surface_contact_bounded_targets':True,'direct_surface_residual_normal_authority':normal,'direct_surface_contact_response_version':a.contact_version}
   model=MixedSolver(cfg).eval();missing,extra=model.load_state_dict(saved['model'],strict=False)
   assert not extra and set(missing)=={'direct_response.surface_direction_head.contact_response.'+k for k in model.direct_response.surface_direction_head.contact_response.state_dict()}
   model.requires_grad_(False);head=model.direct_response.surface_direction_head.contact_response;hook=None
   if mode.startswith('shared_'):head.requires_grad_(True);params=list(head.parameters())
   else:
    values=sample['frame']['scene']['values'];n=int(((values['kind']==1)&values['movable']).sum())
    logits=torch.nn.Parameter(torch.zeros(1,n,2 if a.contact_version==3 else 16));params=[logits]
    hook=head.register_forward_hook(lambda module,args,result:logits)
   rate=.03 if a.contact_version==3 and mode=='independent_node_logits_oracle' else .003
   optimizer=torch.optim.Adam(params,lr=rate);history=[]
   for step in range(a.updates+1):
    optimizer.zero_grad(set_to_none=True)
    _,terms,_=supervised_loss(model,sample,current_encoding=False)
    value=terms['surface_contact_bounded_objective']+.25*terms['contact_tangent_velocity']
    if not torch.isfinite(value):raise ValueError('Nonfinite diagnostic')
    if step%10==0 or step==a.updates:
     row=dict(update=step,objective=float(value.detach()),raw_pose=float(terms['surface_contact_bounded_pose'].detach()),raw_velocity=float(terms['surface_contact_bounded_velocity'].detach()),filtered_native_tangent=float(terms['contact_tangent_velocity'].detach()))
     history.append(row);print(normal,mode,json.dumps(row),flush=True)
    if step==a.updates:break
    value.backward();norm=torch.nn.utils.clip_grad_norm_(params,10.)
    if not torch.isfinite(norm):raise ValueError('Nonfinite diagnostic gradient')
    optimizer.step()
   if hook is not None:hook.remove()
   for k,v in saved['model'].items():assert torch.equal(v,model.state_dict()[k].detach().cpu()),k
   cases.append(dict(normal_authority=normal,mode=mode,learning_rate=rate,history=history,initial_objective=history[0]['objective'],best_objective=min(x['objective'] for x in history)))
 report=dict(status='DIAGNOSTIC_ONLY_NOT_A_TASK_MODEL',checkpoint=str(a.checkpoint),data=str(a.data),sample=a.sample,contact_version=a.contact_version,native_calls=0,cases=cases,weights_saved=False,scope='Fits one genuine same-start Native query to separate readout capacity from coupled admissibility. Oracle has per-node free outputs and cannot generalize; no rollout success is implied.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

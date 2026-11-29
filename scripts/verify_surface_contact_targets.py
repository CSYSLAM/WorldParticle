"""Check no invented correction at the seed and actual Native loss gradients."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import torch
 from wp_vbd.mixed_solver import MixedSolver
 from wp_vbd.contact_correction_cache import conditioning,restore,supervised_loss
 from wp_vbd.surface_contact_targets import bounded_native_residual
 torch.set_num_threads(1)
 c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg={**c['model_config'],'direct_surface_contact_response':True,'direct_surface_contact_feature_source':'legacy','direct_surface_contact_bounded_targets':True}
 m=MixedSolver(cfg).eval();missing,extra=m.load_state_dict(c['model'],strict=False)
 assert not extra and len(missing)==2 and all('.contact_response.' in k for k in missing)
 m.requires_grad_(False);m.direct_response.surface_direction_head.contact_response.requires_grad_(True)
 d=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True);s=d['samples'][len(d['samples'])//2]
 b,_,_=conditioning(m,s,current_encoding=True);contact,inverse,seed_v=restore(b.scene,s['contact_packet'])
 zero=seed_v.new_zeros((*seed_v.shape[:-1],2,6),requires_grad=True)
 target=b.seed.clone();target.v=seed_v[...,:3];target.omega=seed_v[...,3:]
 loss,terms=bounded_native_residual(b.scene,b.seed,b.start,target,s['frame']['dt'],contact,inverse,seed_v,zero,torch.zeros_like(zero))
 assert float(loss.detach())<1e-12,float(loss.detach())
 value,native_terms,_=supervised_loss(m,s,current_encoding=True)
 objective=native_terms['surface_contact_bounded_objective']+.25*native_terms['contact_tangent_velocity'];objective.backward()
 grads=[p.grad for p in m.parameters() if p.requires_grad];norm=sum(float(g.square().sum()) for g in grads if g is not None)**.5
 assert norm>0 and all(g is None or torch.isfinite(g).all() for g in grads)
 assert float(native_terms['surface_contact_target_normal_max_m'])<1e-12
 for k,v in c['model'].items():assert torch.equal(v,m.state_dict()[k].detach().cpu()),k
 report=dict(status='PASS',native_calls=0,unchanged_seed_target_loss=float(loss.detach()),native_gradient_norm=norm,old_tensors_unchanged=True,
  terms={k:float(v.detach()) for k,v in native_terms.items() if k.startswith('surface_contact_')},
  scope='Training-only per-row bounds; no claim of global contact feasibility or task improvement.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

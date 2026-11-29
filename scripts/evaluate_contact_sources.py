"""Decompose a stopped contact course by its exact fixed validation sources."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-report',type=Path,required=True);p.add_argument('--checkpoint',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--material-objective',action='store_true');a=p.parse_args()
 from wp_vbd.gpu_ownership import claim_cuda
 ownership=claim_cuda(a.device,ROOT)
 import torch
 from wp_vbd.mixed_solver import MixedSolver
 from wp_vbd.contact_correction_cache import supervised_loss
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 training=json.load(open(a.training_report));count=training['validation_samples_per_source'];sources=[r for r in training['sources'] if r['split']=='validation'];rows=[]
 with torch.no_grad():
  for path in a.checkpoint:
   c=torch.load(path,map_location='cpu',weights_only=True);m=MixedSolver(c['model_config']).to(a.device).eval();m.load_state_dict(c['model']);m.requires_grad_(False)
   results=[]
   for source in sources:
    d=torch.load(source['path'],map_location='cpu',weights_only=True,mmap=True);samples=d['samples'];n=min(count,len(samples)) if count else len(samples)
    indices=sorted({round(i*(len(samples)-1)/(n-1)) for i in range(n)}) if n>1 else [len(samples)//2]
    values=[];active=[];native=[];pose=[];velocity=[];full_values=[];intrinsic_values=[]
    for i in indices:
     full,terms,_=supervised_loss(m,samples[i],a.device,current_encoding=True)
     v=terms['surface_contact_bounded_objective']+.25*terms['contact_tangent_velocity']
     if a.material_objective:
      keys=('surface_metric_rate','surface_worst_metric','surface_hinge_rate','surface_hinge_quadrature','surface_deformation_increment','surface_deformation_velocity')
      intrinsic=torch.stack([terms[k] for k in keys]).mean();v=intrinsic+.05*full
      full_values.append(float(full));intrinsic_values.append(float(intrinsic))
     values.append(float(v));active.append(float(terms['surface_contact_target_active_rows']));native.append(float(terms['contact_tangent_velocity']));pose.append(float(terms['surface_contact_bounded_pose']));velocity.append(float(terms['surface_contact_bounded_velocity']))
    r=dict(source=source['path'],label_kinds=source['label_kinds'],queries=n,objective=sum(values)/n,raw_bounded_pose=sum(pose)/n,raw_bounded_velocity=sum(velocity)/n,filtered_native_tangent=sum(native)/n,mean_active_rows=sum(active)/n)
    if a.material_objective:r.update(full_native_objective=sum(full_values)/n,intrinsic_material_objective=sum(intrinsic_values)/n)
    results.append(r);print(path.parent.name,path.stem,source['path'],r['objective'],flush=True)
   rows.append(dict(checkpoint=str(path),trained_step=c['step'],sources=results,overall=sum(r['objective']*r['queries'] for r in results)/sum(r['queries'] for r in results)))
   del m,c
 report=dict(status='EVALUATED_NOT_PROMOTED',device=a.device,material_objective=a.material_objective,training_report=str(a.training_report),models=rows,native_calls=0,scope='Exact fixed heldout indices with current raw-context encoder. Best0 and last-step recovery compared explicitly; no checkpoint selection or rollout qualification is changed.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

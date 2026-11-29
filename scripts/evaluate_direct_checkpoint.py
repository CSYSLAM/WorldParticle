"""Compare direct checkpoints on identical fixed real-endpoint dev windows."""
import argparse
import functools
import gc
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--replay-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--all-development',action='store_true')
    p.add_argument('--compare-zero-correction',action='store_true',
                   help='Also run the same analytic seed with zero learned position/velocity correction; network still executes')
    a=p.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select
    from wp_vbd.augmentation_data import FAMILIES,load_reference as load_aug,advance as advance_aug
    from wp_vbd.multirate_data import load_reference,advance
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.direct_objective import DirectObjective
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    # Rebuilders preserve source signatures but cannot construct/step solvers.
    def forbidden(*args,**kwargs):raise AssertionError('Native dynamics forbidden in direct validation')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=functools.wraps(cls.__init__)(lambda *args,**kw:forbidden())
        cls.step=forbidden
    rows=[r for r in json.loads(a.collection.read_text())['scenes'] if r['split']=='development']
    if not a.all_development:rows=[next(r for r in rows if r['family']==name) for name in FAMILIES]
    rows+=json.loads(a.replay_manifest.read_text()).get('development',[])
    report={'status':'RUNNING','scope':'Fixed development endpoints; no full-task or FPS claim','candidates':[]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    candidates=[(path,mode) for path in a.checkpoints for mode in
                (('learned','zero_correction') if a.compare_zero_correction else ('learned',))]
    for checkpoint,mode in candidates:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        cfg=saved['model_config']
        model=MixedSolver(cfg).to(a.device).eval()
        model.load_state_dict(saved['model'],strict=True)
        if model.direct_response is None:raise ValueError('Direct-response checkpoint required')
        if mode=='zero_correction':model.direct_response.maximum_fraction=0.
        result={'checkpoint':str(checkpoint),'step':saved['step'],'variant':mode,'windows':[]}
        scales=[]
        del saved
        with torch.no_grad():
            for row in rows:
                if row['loader']=='augmentation':scene,states=load_aug(row['path'],wp,newton,a.device,state_device=a.device)
                else:
                    scene,states=load_reference(row,wp,newton,a.device)
                    states={k:v.to(a.device) for k,v in states.items()}
                scene.metadata.update(compact_numerical_diagnostics=True,elastic_shape_response=True)
                if scene.metadata.get('contract')=='elastic_surface_joint_contact_v38':
                    scene.metadata['joint_tree_coarse_modes']='scalar_tree_twelve_columns_v307'
                objective=DirectObjective(scene,
                    contact_retention_weight=cfg.get('direct_contact_retention_weight',0.),
                    contact_slip_weight=cfg.get('direct_contact_slip_weight',0.),
                    state_regret_weight=cfg.get('direct_state_regret_weight',0.),
                    volume_worst_weight=cfg.get('direct_volume_worst_weight',0.))
                dt=row.get('reference_dt',scene.metadata['dt'])
                stride=(1 if row['loader']=='robot_regression' else (1,2,3)[row.get('seed',0)%3] if row['loader']=='augmentation' else 4)
                count=len(states['x']);start=int(row.get('fixed_start',max(0,min(count-2*stride-1,count//2))));begin=start
                warm_stride=max(1,round((1/180)/dt))
                if scene.metadata.get('surface_tangent_memory',False):
                    begin=max(0,start-8*warm_stride);begin=start-((start-begin)//warm_stride)*warm_stride
                current=select(states,slice(begin,begin+1));values=[];valid=True
                def step(current,index,length):
                    actions=inputs_for_span(states,index,length,durations=[dt]*length)
                    if row['loader']=='augmentation':out=advance_aug(model,scene,current,actions,length*dt,wp)
                    else:out=advance(model,row,scene,current,actions,length*dt,wp)
                    scales.extend(out[1]['direct_response_work']['correction_scale'].flatten().tolist())
                    return out
                for index in range(begin,start,warm_stride):
                    current,info=step(current,index,warm_stride)
                    if not bool(info['accepted'].all()):valid=False;break
                if valid:
                    path=[current];targets=[select(states,slice(start,start+1))];durations=[]
                    for hop in range(2):
                        index=start+hop*stride
                        previous=current
                        current,info=step(current,index,stride)
                        if not bool(info['accepted'].all()):valid=False;break
                        target=select(states,slice(index+stride,index+stride+1))
                        value,_,_=objective(current,target,info)
                        path.append(current);targets.append(target);durations.append(stride*dt)
                        weight=cfg.get('direct_surface_curvature_weight',0.)
                        if weight and len(path)>=3:value=value+weight*objective.surface_curvature(path[-3:],targets[-3:],durations[-2:])
                        weight=cfg.get('direct_material_curvature_weight',0.)
                        if weight and len(path)>=3:value=value+weight*objective.surface_curvature(path[-3:],targets[-3:],durations[-2:],include_volume=True)
                        weight=cfg.get('direct_temporal_consistency_weight',0.)
                        if weight:value=value+weight*objective.temporal_consistency(current,target,previous,select(states,slice(index,index+1)),stride*dt)
                        values.append(float(value))
                result['windows'].append(dict(dataset=row['dataset_id'],accepted=valid,
                    loss=sum(values)/2 if valid else None,start=start,stride=stride,dt=stride*dt))
                del scene,states,objective,current
                gc.collect()
        result['rejected']=sum(not r['accepted'] for r in result['windows'])
        result['correction_selection']={'physical_attempts':len(scales),
            'full':sum(v==1 for v in scales),'quarter':sum(v==.25 for v in scales),
            'zero':sum(v==0 for v in scales),
            'scope':'Includes causal burn-in; selected fraction alone does not measure correction magnitude or benefit'}
        result['mean_loss']=sum(r['loss'] for r in result['windows'])/len(rows) if not result['rejected'] else None
        report['candidates'].append(result)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='windows'}),flush=True)
        del model
    report['status']='COMPLETE';a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

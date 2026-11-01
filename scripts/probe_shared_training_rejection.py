"""Replay an exact rejected two-step mixed training input across checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True);p.add_argument('--index',type=int,default=155)
    p.add_argument('--retain-accepted-iterate',action='store_true')
    a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs
    from wp_vbd.mixed_contact_data import load_reference,apply_pin_input,query
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    path=ROOT/'.local/mixed_bag_v36/soft_rigid_mix_authored.npz';results=[]
    episodes=[(checkpoint,*load_reference(path,wp,newton,'cpu')) for checkpoint in a.checkpoints]
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in rejection probes')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    for checkpoint,scene,states in episodes:
        stored=torch.load(checkpoint,weights_only=True,map_location='cpu');configuration=dict(stored['config']['model'])
        if a.retain_accepted_iterate:configuration['retain_accepted_primal_iterate']=True
        model=MixedSolver(configuration).train();model.load_state_dict(stored['model'])
        for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.coarse_response.'))
        current=select(states,slice(a.index,a.index+1));steps=[]
        for offset in range(2):
            current=apply_pin_input(scene,current,states,a.index+offset);query(scene,current,wp)
            output,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(a.index+offset,a.index+offset+1)))
            iterations=[{key:value for key,value in row.items() if key!='selected'}|{'selected_entities':sum(row['selected'][0])} for row in d['iterations']]
            steps.append({'index':a.index+offset,'accepted':bool(d['accepted'].all()),'finite':d['finite'],'min_alpha':d['min_alpha'].tolist(),
                          'rejected_entities':int(d['rejected_entities'].sum()),'numerical_root_entities':int(d['numerical_root_entities'].sum()),
                          'dual_only_entities':int(d['dual_only_iterations'].sum()),'iterations':iterations,
                          'retained_accepted_iterate_entities':int(d.get('retained_accepted_iterate_entities',torch.zeros(1)).sum()),
                          'maximum_output_displacement_m':float((output.x-current.x).norm(dim=-1).max())})
            current=output
            if not bool(d['accepted'].all()):break
        results.append({'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'steps':steps})
        print(json.dumps(results[-1]),flush=True)
    result={'status':'EXACT_REJECTION_PROBE_COMPLETED','results':results,'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'runtime_model_config_overrides':{'retain_accepted_primal_iterate':True} if a.retain_accepted_iterate else {},
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Exact same teacher start and two predicted steps, with native pin input, queried geometry and training gradient mode. No resampling, altered tolerance, VBD fallback or selected training.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

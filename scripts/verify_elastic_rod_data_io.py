"""Refuse incomplete or altered actual mixed reference files before prediction."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--short-data',type=Path,required=True)
    parser.add_argument('--allow-definition-mismatch-probe',action='store_true')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_data import load_reference
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0,'shape_query':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in data refusal checks')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in data refusal checks')
    def forbidden_query(*unused,**kwargs):calls['shape_query']+=1;raise AssertionError('No geometry queries in data refusal checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    newton.CollisionPipeline.collide=forbidden_query
    original_hash=hashlib.sha256(args.data.read_bytes()).hexdigest()
    with np.load(args.data,allow_pickle=False) as archive:source={k:archive[k].copy() for k in archive.files}
    folder=ROOT/'.local/elastic_rod_io_v226'/str(time.time_ns());folder.mkdir(parents=True)
    checks=[]
    def refuse(label,path):
        try:load_reference(path,wp,newton,allow_definition_mismatch_probe=args.allow_definition_mismatch_probe)
        except ValueError as error:checks.append({'case':label,'failure':str(error)})
        else:raise AssertionError('Malformed actual reference accepted: '+label)
    refuse('actual_short_reference_is_not_normal_course',args.short_data)
    cases=('missing_rod_history','future_teacher_input_channel','unknown_history_channel',
           'wrong_force_horizon','nonfinite_pose','wrong_physical_friction','inconsistent_accepted_pose_history',
           'external_solver_ownership')
    for label in cases:
        values=source.copy();metadata=json.loads(str(values['metadata']))
        if label=='missing_rod_history':values.pop('history__rod_dual')
        elif label=='future_teacher_input_channel':values['input_future_body_q']=values['q'][1:]
        elif label=='unknown_history_channel':values['history__future_hint']=np.zeros(len(values['x']))
        elif label=='wrong_force_horizon':values['input_force']=values['input_force'][:-1]
        elif label=='nonfinite_pose':
            values['x']=values['x'].copy();values['x'][0,0,0]=float('nan')
        elif label=='wrong_physical_friction':metadata['physical_parameters']['friction']+=.1
        elif label=='inconsistent_accepted_pose_history':values['history__rod_previous_x']=values['history__rod_previous_x']+.01
        elif label=='external_solver_ownership':metadata['solver_configuration']['integrate_with_external_rigid_solver']=True
        values['metadata']=np.asarray(json.dumps(metadata))
        path=folder/(label+'.npz');np.savez_compressed(path,**values);refuse(label,path)
    assert calls=={'construct':0,'step':0,'shape_query':0}
    assert hashlib.sha256(args.data.read_bytes()).hexdigest()==original_hash
    result={'status':'ACTUAL_MIXED_REFERENCE_NINE_REFUSALS_CPU_PASS','checks':checks,
        'original_dataset_unchanged_sha256':original_hash,'full_solver_and_geometry_calls':calls,
        'new_optimizer_updates':0,'new_training_admissions':0,
        'module_sha256':hashlib.sha256((ROOT/'src/wp_vbd/elastic_rod_data.py').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Real qualified reference plus explicit malformed-file canaries; no prediction, GPU or training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

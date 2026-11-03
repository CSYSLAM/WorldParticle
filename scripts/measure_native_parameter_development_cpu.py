"""Run every declared new material window with real32/648 CPU comparisons."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path,default=ROOT/'reports/native_asset_training_v254/next_course_candidates.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.elastic_rod_runtime import ElasticRodCollisionOracle
    from wp_vbd.development_cases import validation_rows,case_key,comparison_metric,object_errors,verify_case_metrics,equal_dataset_score
    from wp_vbd.development_baseline import PHYSICAL_KEYS,recorded_policies
    from wp_vbd.training_window import transfer_window
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in development comparisons')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in development comparisons')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    candidates=json.loads(args.candidates.read_text())['candidate_rows'];rows=[{**r,'development_windows':r['validation_starts']} for r in candidates]
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    configuration=json.loads((ROOT/candidates[0]['cpu_only_preflight']).read_text())['effective_model_config']
    network=MixedSolver(configuration).eval();network.load_state_dict(stored['model'])
    baseline_path=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt';old=torch.load(baseline_path,weights_only=True,map_location='cpu')
    policy={key:True for key in PHYSICAL_KEYS if configuration.get(key,False)}
    baseline=MixedSolver({**old['config']['model'],**policy}).eval();baseline.load_state_dict(old['model'])
    networks={'old32':baseline,'new648':network};metrics=[];evidence=[];reads=0
    for row in validation_rows(rows):
        index=row['validation_starts'][0];path=ROOT/row['path'];assert digest(path)==row['sha256']
        answers={}
        for order in (('old32','new648'),('new648','old32')):
            scene,reference=load_reference(path,wp,newton);reads+=1
            scene.metadata['self_contact_broad_phase']='kdtree'
            scene.geometry_oracle=ElasticRodCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
            window=transfer_window(reference,index,2,'cpu');predictions={}
            with torch.no_grad():
                for label in order:
                    current=select(window,slice(0,1))
                    for offset in range(2):
                        current,diagnostic=step(networks[label],scene,current,window,offset,wp)
                        if not bool(diagnostic['accepted'].all()):raise RuntimeError(f'{case_key(row)} rejected by {label}')
                    predictions[label]=current
            assert scene.geometry_oracle.queries==4
            if answers:
                for label in networks:
                    assert all(torch.equal(getattr(answers[label],key),getattr(predictions[label],key)) for key in ('x','q','v','omega'))
                    assert all(torch.equal(v,predictions[label].history[k]) for k,v in answers[label].history.items())
            else:answers=predictions
        target=select(window,slice(2,3));objects=object_errors(scene,[answers['old32'],answers['new648']],target)
        metrics.append(comparison_metric(row,index,objects,policy))
        evidence.append({'development_case':case_key(row),'dataset_sha256':digest(path),
            'baseline_first_and_new_first_predictions_and_histories_bitexact':True,'actual_two_hop_predictions':4})
        print(json.dumps({'case':case_key(row),'mobile_objects':len(objects),'all_within_cap':all(o['within_cap'] for o in objects)}),flush=True)
    verify_case_metrics(rows,metrics)
    policies=recorded_policies(metrics,{})
    assert set(policies)=={case_key(row) for row in validation_rows(rows)}
    assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
    assert all(torch.equal(v,baseline.state_dict()[k]) for k,v in old['model'].items())
    assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_PARAMETER_DEVELOPMENT_WINDOWS_CPU_MEASURED','metrics':metrics,'evidence':evidence,
        'all_mobile_objects_within_existing_caps':all(o['within_cap'] for row in metrics for o in row['objects']),
        'equal_dataset_score':equal_dataset_score(metrics),'actual_distinct_parameter_datasets':len(rows),
        'actual_development_windows':len(metrics),'offline_qualified_reference_reads':reads,
        'checkpoint_sha256':digest(args.checkpoint),'checkpoint_step':stored['step'],
        'baseline_checkpoint_sha256':digest(baseline_path),'all_model_weights_unchanged':True,
        'full_vbd_prediction_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual two-hop CPU comparisons on all four declared material development windows with the existing832 inference checkpoint, including evaluation-order controls. Qualified references supply initial states and labels for this offline comparison, not full native rollouts. No selected42-parent, CUDA/course admission, training, unseen-material/topology or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

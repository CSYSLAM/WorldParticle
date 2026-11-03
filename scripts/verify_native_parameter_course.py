"""Real candidate qualification and refusals; never fabricate a CUDA parent."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.native_parameter_course import qualified_candidate,selected_mixed_parent,verify_parameter_preflight
    from wp_vbd.native_mixed_course import verify_interaction_exposure
    from wp_vbd.training_scope import load_scope
    candidates=json.loads((ROOT/'reports/native_asset_training_v254/next_course_candidates.json').read_text())['candidate_rows'];accepted=[];refused=[]
    def reject(label,call):
        try:call()
        except ValueError as error:refused.append({'case':label,'failure':str(error)})
        else:raise AssertionError('Unqualified course accepted: '+label)
    for row in candidates:
        metadata=qualified_candidate(row,ROOT,'25298aea1691e060c86f95e8d2b773c898c006d3')
        proof=json.loads((ROOT/row['cpu_only_preflight']).read_text())
        assert verify_interaction_exposure(proof['cases'],episode=True)
        reject('actual_CPU_proof_is_not_CUDA_admission_'+row['dataset_id'],lambda proof=proof:verify_parameter_preflight(proof,
            configuration=proof['effective_model_config'],checkpoint_sha256=proof['checkpoint_sha256'],
            data_sha256=proof['data_sha256'],implementation_sha256=proof['implementation_sha256']))
        bad=deepcopy(row);bad['physical_parameters']['mu_Pa']+=1
        reject('wrong_declared_material_'+row['dataset_id'],lambda bad=bad:qualified_candidate(bad,ROOT,metadata['newton_sha']))
        bad=deepcopy(row);bad['qualification']=candidates[1 if row is candidates[0] else 0]['qualification'];bad['qualification_sha256']=candidates[1 if row is candidates[0] else 0]['qualification_sha256']
        reject('other_dataset_qualification_'+row['dataset_id'],lambda bad=bad:qualified_candidate(bad,ROOT,metadata['newton_sha']))
        accepted.append({'dataset_id':row['dataset_id'],'physical_steps':metadata['teacher_substeps'],
            'all_original_trace_chunks_checked':True,'CPU_only_actual_episode_interaction_coverage':True})
    for stage in ('shared_normal_648_v161','shared_normal_648_v211'):
        parent=ROOT/'reports'/stage;producer=json.loads((parent/'training.json').read_text());rows=json.loads((parent/'data_manifest.json').read_text())['scenes']
        reject('actual_incomplete_parent_'+stage,lambda producer=producer,rows=rows:selected_mixed_parent(producer,rows,load_scope(ROOT)))
    # Exposure canaries only alter actual CPU records; this does not turn them into GPU proofs.
    proof=json.loads((ROOT/candidates[0]['cpu_only_preflight']).read_text());missing=deepcopy(proof['cases'])
    for row in missing:
        for hop in row['actual_evaluated_rows']:hop['active_soft_cloth_self_rows']=0
    reject('missing_actual_soft_cloth_interaction_in_episode',lambda:verify_interaction_exposure(missing,episode=True))
    reject('initial_freefall_does_not_satisfy_old_loaded_fixture_rule',lambda:verify_interaction_exposure(proof['cases']))
    result={'status':'REAL_PARAMETER_DATA_BINDINGS_AND_UNQUALIFIED_COURSE_REFUSALS_CPU_VERIFIED',
        'actual_candidates':accepted,'refusals':refused,'synthetic_positive_cuda_certificate_created':False,
        'new_optimizer_updates':0,'new_training_admissions':0,'new_gpu_jobs':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('native_parameter_course.py','native_mixed_course.py')},
        'scope':'Real complete data/trace provenance and actual CPU exposure evidence; real incomplete-parent/CPU-proof refusals. No selected42+mixed parent or positive CUDA preflight exists here, so full course preparation and training remain unproven.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

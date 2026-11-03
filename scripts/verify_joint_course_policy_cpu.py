"""Reject unqualified combined-course inputs using real CPU-only proofs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.joint_course import verify_joint_training_policy,digest
    from wp_vbd.native_mixed_course import MIXED_POLICY
    parent_path=ROOT/'reports/shared_normal_648_v220/data_manifest.json';parent=json.loads(parent_path.read_text())
    exported=json.loads((ROOT/'reports/shared_normal_648_v220/inference_checkpoint_step_000963.json').read_text())
    producer=json.loads((ROOT/'reports/shared_normal_648_v220/training_export_step_000963_snapshot.json').read_text())
    candidates=json.loads((ROOT/'reports/native_asset_training_v254/next_course_candidates.json').read_text())['candidate_rows']
    # These are deliberate negative admission inputs, never a saved training manifest.
    mixed={'dataset_id':'native_five_families_train_default','demo':'research.native_five_families','loader':'elastic_rod',
           'custom_vbd_contract':'elastic_rod_surface_joint_self_contact_v222','path':'.local/elastic_rod_definition_v234/default300_authored.npz'}
    mixed['sha256']=digest(ROOT/mixed['path']);rows=[mixed,*candidates,*parent['scenes']]
    cpu_path=ROOT/candidates[0]['cpu_only_preflight'];policy={'kind':'joint_authored_course_deferred_full_development_v282',
        'user_requested_combined_training':True,'full_development_at_end':True,'pretraining_full_suite_skipped':True,'epochs':4,
        'inherited_manifest':str(parent_path.relative_to(ROOT)),'inherited_manifest_sha256':digest(parent_path),
        'parent_inference_sha256':exported['checkpoint_sha256'],
        'cuda_admissions':{r['dataset_id']:{'path':str(cpu_path),'sha256':digest(cpu_path)} for r in rows[:3]}}
    manifest={'scenes':rows,'joint_course_policy':policy};config={**producer['config'],**MIXED_POLICY};refusals=[]
    def reject(name,value,updates=1239):
        try:verify_joint_training_policy(value,ROOT,config,{'valid_updates_recovered':963},updates,276,69)
        except ValueError as error:refusals.append({'case':name,'reason':str(error)})
        else:raise AssertionError('Unqualified combined course accepted: '+name)
    reject('actual_CPU_only_proof_cannot_admit_GPU_training',manifest)
    bad=deepcopy(manifest);bad['joint_course_policy']['user_requested_combined_training']=False;reject('missing_explicit_joint_policy',bad)
    bad=deepcopy(manifest);bad['joint_course_policy']['full_development_at_end']=False;reject('silently_drop_final_full_development',bad)
    reject('incorrect_optimizer_prefix_budget',manifest,1240)
    bad=deepcopy(manifest);bad['scenes'][-1]={**bad['scenes'][-1],'validation_starts':[999999]};reject('changed_inherited_window',bad)
    bad=deepcopy(manifest);bad['joint_course_policy']['inherited_manifest_sha256']='0'*64;reject('changed_parent_manifest',bad)
    result={'status':'JOINT_COURSE_REAL_CPU_PROOF_AND_REPLAY_POLICY_REFUSALS_VERIFIED','negative_input_canaries':refusals,
        'new_optimizer_updates':0,'new_training_admissions':0,'new_GPU_jobs':0,
        'synthetic_positive_GPU_certificate_created':False,'script_sha256':digest(Path(__file__)),
        'scope':'Input-validator negative canaries from real parent rows and actual CPU proof. No positive combined manifest, CUDA admission or training result is fabricated.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

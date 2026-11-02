"""Merge independently verified original-asset CUDA windows, without training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports',type=Path,nargs='+',required=True)
    parser.add_argument('--indices',type=int,nargs='+',required=True)
    parser.add_argument('--qualification',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Keep earlier proof evidence')
    if len(set(p.resolve() for p in args.reports))!=len(args.reports):raise ValueError('Repeated input proof')
    if len(set(args.indices))!=len(args.indices):raise ValueError('Repeated requested window')
    qualification=json.loads(args.qualification.read_text())
    assert qualification['status']=='ROD_CONTACT_TEACHER_DATA_QUALIFIED'
    assert qualification['original_source_final_check']=='PASS'
    documents=[json.loads(p.read_text()) for p in args.reports];first=documents[0]
    variable={'results','gpu_resource_budget','source_window_proofs','aggregation_script_sha256'}
    common={k:v for k,v in first.items() if k not in variable}
    results=[]
    for document in documents:
        assert {k:v for k,v in document.items() if k not in variable}==common,'Window implementations, data or execution policies differ'
        assert document['status']=='PASS' and document['failure'] is None and document['device']=='cuda:0'
        assert document['data_sha256']==qualification['sha256']
        assert document['effective_trainable_parameters']==46882811 and document['full_shared_backbone_gradients_enabled']
        assert document['adam_moments_resident_during_forward_backward'] and document['parameter_versions_unchanged']
        assert document['new_optimizer_updates']==document['new_training_admissions']==document['full_vbd_prediction_calls']==0
        assert document['duty_cycle']==.25
        budget=document['gpu_resource_budget']
        assert budget['enabled'] and budget['process_budget_gib']==12 and budget['torch_allocator_cap_gib']==10 and budget['native_reserve_gib']==2
        assert budget['observed_process_max_mib']<=12*1024
        for row in document['results']:
            assert row['two_hop_accepted'] and not row['optimizer_step_executed'] and row['nonfinite_gradient_entries']==0
            assert row['shared_head_gradient_norm']>0 and all(v>0 for v in row['backbone_gradient_norms'].values())
            assert row['backward_geometry_queries']==0 and row['accepted_history_versions_unchanged_by_backward']
            assert len(row['actual_evaluated_rows'])==2
            assert all(step['rod_rows_with_nonzero_wrench']>0 for step in row['actual_evaluated_rows'])
            results.append(row)
    assert sorted(r['index'] for r in results)==sorted(args.indices),'Expected independent windows exactly once'
    merged=copy.deepcopy(first);merged['results']=sorted(results,key=lambda r:r['index'])
    budget=merged['gpu_resource_budget']
    for name in ('observed_process_max_mib','peak_torch_allocated_bytes','peak_torch_reserved_bytes'):
        budget[name]=max(d['gpu_resource_budget'][name] for d in documents)
    budget['process_observations']=sum(d['gpu_resource_budget']['process_observations'] for d in documents)
    budget['aggregation_scope']='Maximum observed across separate sequential owned processes; not a simultaneous-process or instantaneous native allocation bound.'
    merged['source_window_proofs']=[{'path':str(p),'sha256':sha(p)} for p in args.reports]
    merged['data_qualification']={'path':str(args.qualification),'sha256':sha(args.qualification)}
    merged['aggregation_script_sha256']=sha(Path(__file__))
    merged['aggregation_scope']='Only merge existing verified windows from one unchanged original asset/checkpoint/implementation/policy. No inference, optimization, selected model or full autonomous task is added by aggregation.'
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(merged,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':merged['status'],'indices':args.indices,'source_proofs':len(documents),
        'maximum_observed_gpu_mib':budget['observed_process_max_mib'],'output':str(args.output),'new_optimizer_updates':0},indent=2))


if __name__=='__main__':main()

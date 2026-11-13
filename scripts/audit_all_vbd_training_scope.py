"""Read actual checkpoint sampling against the complete fixed51-demo target."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--training-report',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    import torch
    from wp_vbd.training_scope import load_scope,changed_weight_coverage,validate_rows
    torch.set_num_threads(1)
    scope=load_scope(ROOT,relative_path='configs/all_vbd_demo_scope.json')
    checkpoint=torch.load(args.checkpoint,weights_only=True,map_location='cpu',mmap=True)
    producer=json.loads(args.training_report.read_text());manifest=json.loads(args.manifest.read_text())
    step=checkpoint['step'];raw=args.manifest.read_bytes()
    if checkpoint['data_manifest_sha256']!=hashlib.sha256(raw).hexdigest() or checkpoint['model_config']!=producer['config']:
        raise ValueError('The actual model prefix, producer and manifest must match')
    samples=[row for row in producer['optimization_samples'] if row['update']<=step]
    if [row['update'] for row in samples]!=list(range(1,step+1)) or sum(checkpoint['sampled_updates'].values())!=step:
        raise ValueError('A complete recorded optimizer prefix is required')
    for dataset,count in checkpoint['sampled_updates'].items():
        if sum(row['dataset']==dataset for row in samples)!=count:raise ValueError('Recorded checkpoint counters differ')
    coverage=changed_weight_coverage(samples,scope,selected_step=step);admitted=validate_rows(manifest['scenes'],scope)
    counts={demo:sum(row.get('demo')==demo and row['gradient_norm_before_clip']>0 and row['actual_max_gradient_scalar_changed'] for row in samples) for demo in scope['target_demos']}
    result={'status':'ACTUAL_CHECKPOINT_COVERAGE_AGAINST_ALL51_TARGETS','target_demo_count':51,
        'checkpoint_step':step,'producer_recorded_updates_at_read':producer['completed_updates'],
        'checkpoint_prefix_selected':step==producer['selected_step'],
        'actually_trained_official_demo_count':len(coverage['official_demos']),
        'actual_changed_weight_samples_by_demo':counts,'pending_official_demos':[key for key,value in counts.items() if not value],
        'current_manifest_official_demo_count':admitted['scheduled_official_demo_count'],
        'all51_actually_trained':all(counts.values()),'all51_native_inference_accepted':False,
        'all51_realtime_accepted':False,
        'scope':'Read-only evidence from one real shared checkpoint. Scope/registration, raw traces and runtime interface tests are separate from actual optimizer training and native quality.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='actual_changed_weight_samples_by_demo'},indent=2))


if __name__=='__main__':main()

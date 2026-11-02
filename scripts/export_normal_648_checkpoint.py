"""Export a terminal selected648-wide trial for existing native viewers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='shared_normal_648_v84')
    args=parser.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    directory=ROOT/'reports'/args.stage;checkpoints=ROOT/'checkpoints'/args.stage
    report_path=directory/'training.json';report=json.loads(report_path.read_text())
    if report['status']!='TRAINING_COMPLETED' or report['selected_step']<=0:
        raise ValueError('A terminal trial with a selected trained prefix is required')
    manifest_path=directory/'data_manifest.json';manifest=json.loads(manifest_path.read_text())
    source=checkpoints/'shared_candidate.pt';stored=torch.load(source,weights_only=True,map_location='cpu')
    assert stored['step']==report['selected_step'] and stored['data_manifest_sha256']==digest(manifest_path)
    assert any(row['update']==stored['step'] and row['eligible'] for row in report['validation_history'])
    samples=[s for s in report['optimization_samples'] if s['update']<=stored['step']]
    assert len(samples)==stored['step']
    for label,count in stored['sampled_updates'].items():assert sum(s['dataset']==label for s in samples)==count
    active={}
    for s in samples:
        if s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']:
            active[s['dataset']]=active.get(s['dataset'],0)+1
    demos=sorted({s['demo'] for s in samples if s.get('demo') and s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']})
    assert demos==manifest['current_course_official_demos']
    config={'name':args.stage,'model':stored['model_config'],'loss_reference_dt':1/120,
            'newton_sha':manifest['newton_sha'],'report_dir':str(directory),'checkpoint_dir':str(checkpoints)}
    model=MixedSolver(config['model']);model.load_state_dict(stored['model'])
    assert model.protected_response.width==648
    assert sum(p.numel() for p in model.protected_response.parameters())==46882811
    target=checkpoints/'shared_strict.pt'
    if target.exists():raise FileExistsError('Keep the frozen inference artifact immutable')
    torch.save({'architecture':stored['architecture'],'config':config,'model':stored['model'],
                'step':stored['step'],'sampled_updates':stored['sampled_updates'],
                'active_weight_optimizer_samples':{**active,'capacity_probe/mixed08':manifest['initial_probe_updates']},
                'initial_checkpoint_sha256':stored['initial_checkpoint_sha256'],
                'source_training_report_sha256':digest(report_path),'source_training_checkpoint_sha256':digest(source),
                'data_manifest_sha256':digest(manifest_path),'trained_official_demos':demos},target)
    evidence={'status':'SELECTED_648_CHECKPOINT_EXPORTED_FOR_NATIVE_TASK_CHECKS','checkpoint':str(target.relative_to(ROOT)),
              'checkpoint_sha256':digest(target),'source_trial_checkpoint':str(source.relative_to(ROOT)),
              'source_trial_checkpoint_sha256':digest(source),'source_training_report_sha256':digest(report_path),
              'selected_updates':stored['step'],'completed_updates':report['completed_updates'],
              'trained_official_demo_count':len(demos),'trained_official_demos':demos,
              'selected_positive_changed_weight_samples':sum(active.values()),'initial_nonofficial_probe_updates':manifest['initial_probe_updates'],
              'old32_demo_coverage_inherited':0,'active_neural_parameters':46882811,
              'source_producer_commit':report['source_git_commit'],'optimizer_state_in_inference_artifact':False,
              'resumed_valid_prefix':report.get('resume_evidence'),
              'inference_bytes':target.stat().st_size,'full_vbd_prediction_calls':0,
              'scope':'Selected actual changed-weight training prefix of one648-wide shared model, exported in the existing native-viewer schema. Full native behavior, independent material/topology tests, remaining51 targets and realtime are still required.'}
    (directory/'inference_checkpoint.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':main()

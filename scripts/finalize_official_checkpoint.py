"""Freeze trained weights with stricter numerical-root acceptance guards."""
import hashlib
import argparse
import io
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'configs/shared_official_transport_v8.json');parser.add_argument('--output-config',type=Path);args=parser.parse_args()
    config=json.loads(args.config.read_text());directory=ROOT/config['checkpoint_dir'];source=directory/'shared.pt'
    raw=source.read_bytes();checkpoint=torch.load(io.BytesIO(raw),weights_only=True)
    report=json.loads((ROOT/config['report_dir']/'training.json').read_text())
    inherited=report.get('initialization_checkpoint_step',0)>0 and not config.get('initialize_reset_coarse_head',False)
    if report['status']!='COMPLETED' or checkpoint['step']<=0 and not inherited:raise RuntimeError('A completed run and a validation-selected trained checkpoint are required')
    if config['model'].get('joint_history') and checkpoint['step']<=0:raise RuntimeError('New history capability requires a selected checkpoint after actual shared updates')
    checkpoint['training_provenance']={'selected_stage_update':checkpoint['step'],'parent_checkpoint_step':report.get('initialization_checkpoint_step'),'parent_checkpoint_sha256':report.get('initialization_checkpoint_sha256'),'selected_initialization':checkpoint['step']==0}
    checkpoint['config']['model']['require_coarse_root']=True
    checkpoint['post_training_guards']={'require_coarse_root':True,'training_checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'weights_changed':False,'requires_new_rollout_verification':True}
    if config['model'].get('joint_history'):
        checkpoint['post_training_guards'].update(rod_merit_geometry_precision='float64',rod_merit_roundoff='sum_measured_per_channel_fp32_geometry_energy_errors',rod_endpoint_material_tangent_cosine_min=-.9)
    path=directory/'shared_strict.pt';torch.save(checkpoint,path)
    validation_config=checkpoint['config']
    destination=args.output_config or ROOT/'configs/shared_official_validated_candidate.json'
    destination.write_text(json.dumps(validation_config,indent=2)+'\n')
    print(path,hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':main()

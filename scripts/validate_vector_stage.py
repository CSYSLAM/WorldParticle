"""Serial frozen-model evaluation: both physical controls, tests and window."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'reports/shared_vector_v19'

def main():
    checkpoint=ROOT/'checkpoints/shared_vector_v19/shared_strict.pt';config=ROOT/'configs/shared_vector_candidate.json';py=sys.executable
    candidate=json.loads((DIRECTORY/'candidate.json').read_text());digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert candidate['checkpoint_sha256']==digest
    runtime=json.loads((DIRECTORY/'runtime_trained.json').read_text());assert runtime['status']=='PASS' and runtime['checkpoint_sha256']==digest
    reference=json.loads((ROOT/'reports/vector_holdout_v19/fresh133_episode.json').read_text());assert reference['within_refinement_limits']
    receipt=DIRECTORY/'test_receipt.json'
    if receipt.exists():raise FileExistsError('Keep first model test evidence')
    receipt.write_text(json.dumps({'status':'WEIGHTS_FROZEN_BEFORE_TEST','checkpoint_sha256':digest,'selected_update':candidate['selected_update'],
        'fresh_material':1.33,'frozen_before_first_optimizer_attempt':True,'earlier_material117_is_development':True,
        'reference_episode':reference,'no_test_based_weight_selection':True},indent=2)+'\n')
    tasks=[]
    for group,data in (('mixed',['.local/coupling_v3/data/mixed_09.npz','.local/mixed_response_v1/data/mixed_09.npz']),
                       ('fresh133',['.local/vector_holdout_v19/fresh133_cpu256.npz'])):
        for mode in ('physical','physical_vector','learned'):
            command=[py,'scripts/evaluate_official.py','--config',str(config),'--checkpoint',str(checkpoint),'--data',*data,
                '--report',str(DIRECTORY/f'{group}_{mode}/evaluation.json'),'--save']
            if mode=='physical':command.append('--disable-learning')
            elif mode=='physical_vector':command.append('--physical-vector')
            tasks.append((f'{group}_{mode}',command))
    tasks.append(('mixed_live',[py,'scripts/run_live.py','--asset','assets/live/mixed_attached.json','--checkpoint',str(checkpoint),'--frames','240','--no-loop',
        '--report',str(DIRECTORY/'mixed_live.json'),'--screenshot',str(DIRECTORY/'mixed_live.png')]))
    tasks.append(('native',[py,'scripts/verify_history_native.py','--checkpoint',str(checkpoint),'--only',
        'vbd.example_cable_twist_transfer','vbd.example_cable_torsion_material_mapping','vbd.example_cable_michell_threshold','--reports',str(DIRECTORY/'native')]))
    audit={'status':'RUNNING','checkpoint_sha256':digest,'tasks':[],'scope':'Execution audit; physical/learned quality failures are recorded and do not imply all-demo acceptance.'}
    start=time.perf_counter()
    for name,command in tasks:
        print('start',name,flush=True)
        with (DIRECTORY/f'{name}_task.log').open('w') as log:result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        audit['tasks'].append({'name':name,'returncode':result.returncode,'elapsed_total_seconds':time.perf_counter()-start,'command':command})
        (DIRECTORY/'evaluation_jobs.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('finished',name,result.returncode,flush=True);assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    audit['status']='TASKS_FINISHED_WITH_RECORDED_EXIT_CODES';(DIRECTORY/'evaluation_jobs.json').write_text(json.dumps(audit,indent=2)+'\n')
    subprocess.run([py,'scripts/audit_training_coverage.py','--training-report',str(DIRECTORY/'training.json'),'--output-prefix',str(DIRECTORY/'training_coverage')],cwd=ROOT,check=True)
    subprocess.run([py,'scripts/run_vector_stage.py','summarize'],cwd=ROOT,check=True)

def validation_audit():
    """Post-selection metric diagnosis, never another selection pass."""
    checkpoint=ROOT/'checkpoints/shared_vector_v19/shared_strict.pt';config=ROOT/'configs/shared_vector_candidate.json';py=sys.executable
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest();rows=[]
    for mode in ('physical','physical_vector','learned'):
        command=[py,'scripts/evaluate_official.py','--config',str(config),'--checkpoint',str(checkpoint),'--data',
            '.local/coupling_v3/data/mixed_08.npz','.local/mixed_response_v1/data/mixed_08.npz',
            '--report',str(DIRECTORY/f'validation_full_{mode}/evaluation.json')]
        if mode=='physical':command.append('--disable-learning')
        elif mode=='physical_vector':command.append('--physical-vector')
        with (DIRECTORY/f'validation_full_{mode}.log').open('w') as log:r=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        rows.append({'mode':mode,'returncode':r.returncode});assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
        print('validation trajectory diagnostic',mode,r.returncode,flush=True)
    report={'status':'POST_SELECTION_DIAGNOSTIC','checkpoint_sha256':digest,'jobs':rows,
        'scope':'Full-trajectory errors on the existing validation episodes, after immutable weight selection. Diagnoses endpoint-versus-trajectory regression; does not change selected weights, caps, or claim a fresh test.'}
    (DIRECTORY/'validation_trajectory_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    command=[py,'scripts/run_official_live.py','--demo','vbd.example_cable_michell_threshold','--checkpoint',str(checkpoint),
        '--headless','--frames','360','--test-final','--physical-vector','--report',str(DIRECTORY/'michell_physical_vector.json')]
    with (DIRECTORY/'michell_physical_vector.log').open('w') as log:r=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    print('closed-ring physical vector control',r.returncode,flush=True)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation-audit',action='store_true');args=p.parse_args()
    validation_audit() if args.validation_audit else main()

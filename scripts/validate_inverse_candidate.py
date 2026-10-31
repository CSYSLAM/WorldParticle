"""Run the frozen v18 candidate checks serially, retaining quality failures."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'reports/shared_inverse_v18'

def main():
    checkpoint=ROOT/'checkpoints/shared_inverse_v18/shared_strict.pt';config=ROOT/'configs/shared_inverse_candidate.json'
    selected=json.loads((DIRECTORY/'candidate.json').read_text());digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert selected['checkpoint_sha256']==digest
    initial=json.loads((DIRECTORY/'runtime_trained.json').read_text());assert initial['status']=='PASS' and initial['checkpoint_sha256']==digest
    py=sys.executable;tasks=[]
    for name,data in (('mixed',['.local/coupling_v3/data/mixed_09.npz','.local/mixed_response_v1/data/mixed_09.npz']),
                      ('fresh_holdout',['.local/shared_protected_v17/holdout117_cpu256.npz'])):
        for mode in ('physical','learned'):
            report=DIRECTORY/f'{name}_{mode}/evaluation.json'
            command=[py,'scripts/evaluate_official.py','--config',str(config),'--checkpoint',str(checkpoint),'--data',*data,'--report',str(report),'--save']
            if mode=='physical':command.append('--disable-learning')
            tasks.append((f'{name}_{mode}',command))
    tasks.append(('mixed_live',[py,'scripts/run_live.py','--asset','assets/live/mixed_attached.json','--checkpoint',str(checkpoint),'--frames','240','--no-loop',
        '--report',str(DIRECTORY/'mixed_live.json'),'--screenshot',str(DIRECTORY/'mixed_live.png')]))
    tasks.append(('native',[py,'scripts/verify_history_native.py','--checkpoint',str(checkpoint),'--only',
        'vbd.example_cable_twist_transfer','vbd.example_cable_torsion_material_mapping','vbd.example_cable_michell_threshold','--reports',str(DIRECTORY/'native')]))
    for name,demo,frames in (('curve_physical','vbd.example_cable_twist_transfer',390),('michell_physical','vbd.example_cable_michell_threshold',360)):
        tasks.append((name,[py,'scripts/run_official_live.py','--demo',demo,'--checkpoint',str(checkpoint),'--headless','--frames',str(frames),
            '--test-final','--disable-learning','--report',str(DIRECTORY/f'{name}.json')]))
    receipt={'status':'SELECTED_CHECKPOINT_FROZEN_BEFORE_TEST','checkpoint_sha256':digest,'selected_update':selected['selected_update'],
        'test_reference_sha256':hashlib.sha256((ROOT/'.local/shared_protected_v17/holdout117_cpu256.npz').read_bytes()).hexdigest(),
        'parameter_protocol':'configs/protected_v17_holdout.json','source_refinement':'reports/shared_protected_v17/holdout_refinement.json',
        'test_protocol_note':'Material 1.17 frozen during v17, before v18 architecture/training; no v17 model rollout on this material. This is the first model evaluation, after v18 validation selection.',
        'no_test_based_weight_selection':True}
    if (DIRECTORY/'test_receipt.json').exists():raise FileExistsError('Do not overwrite the first test receipt')
    (DIRECTORY/'test_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    audit={'status':'RUNNING','checkpoint_sha256':digest,'tasks':[],'scope':'Serial evaluation record, not a quality acceptance certificate.'}
    start=time.perf_counter()
    for name,command in tasks:
        print('start',name,flush=True)
        with (DIRECTORY/f'{name}_task.log').open('w') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        audit['tasks'].append({'name':name,'command':command,'returncode':result.returncode,'elapsed_total_seconds':time.perf_counter()-start})
        (DIRECTORY/'evaluation_jobs.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('finished',name,'returncode',result.returncode,flush=True)
        # Keep independent task failures, but do not run on an accidentally
        # replaced checkpoint or select another weight after seeing test data.
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    audit['status']='TASKS_FINISHED_WITH_RECORDED_EXIT_CODES'
    (DIRECTORY/'evaluation_jobs.json').write_text(json.dumps(audit,indent=2)+'\n')
    subprocess.run([py,'scripts/summarize_inverse_stage.py'],cwd=ROOT,check=True)

if __name__=='__main__':main()

"""Behavioral task evidence; pointwise VBD differences remain diagnostics."""
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/'reports/rigid_contact_integration_v21'
    run=json.loads((directory/'native_300_trajectory.json').read_text())
    paths=[ROOT/'.local/rigid_contact_v21'/f'rigid_contact_{n}.npz' for n in (128,256)]
    with np.load(directory/'native_300_trajectory.npz') as a:pred={k:a[k].copy() for k in a.files}
    teachers=[]
    for path in paths:
        with np.load(path) as a:teachers.append({k:a[k].copy() for k in a.files})
    low,high=teachers;length=float(low['reference_length'])
    names=('mesh','cone','sphere','box','capsule','cylinder')
    error=np.linalg.norm(pred['x']-low['x'],axis=-1)/length
    refinement=np.linalg.norm(low['x']-high['x'],axis=-1)/length
    rows=[]
    for i,name in enumerate(names):
        rows.append({'shape':name,'model_com_rms_over_L':float(np.sqrt(np.mean(error[:,i]**2))),'model_final_com_error_over_L':float(error[-1,i]),'model_max_com_error_over_L':float(error[:,i].max()),'teacher128_256_max_com_difference_over_L':float(refinement[:,i].max()),'model_final_speed_m_per_s':float(np.linalg.norm(pred['v'][-1,i]))})
    finite=all(np.isfinite(value).all() for value in pred.values())
    settled=float(np.linalg.norm(pred['v'][-1],axis=-1).max())<.05*length
    complete=run['frames']==300 and run['physical_substeps']==1500
    task=run['test_final']=='PASS' and complete and finite and settled
    report={'status':'TASK_BEHAVIOR_PASS_WITH_LIMITS' if task else 'FAIL','checkpoint_sha256':run['checkpoint_sha256'],'complete_5_second_original_task':complete,'original_terminal_assertion':run['test_final'],'finite_trajectory':bool(finite),'bounded_final_translation_speed_check':bool(settled),'minimum_recorded_contact_normal_physical_separation_m':min(r['minimum_separation'] for r in run['trace'] if r['minimum_separation'] is not None),'full_vbd_inference_calls':run['full_vbd_calls'],'trajectory_files_read_during_inference':run['trajectory_files_read'],'physical_seconds_per_wall_second':5/run['seconds'],'shape_diagnostics':rows,'reference_terminal_checks':[json.loads(str(v['metadata']))['reference_final_check'] for v in teachers],'teacher_paths_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'source_run':str((directory/'native_300_trajectory.json').relative_to(ROOT)),'training_admission_granted_by_this_report':False,'limits':['The user requests comparable behavior, not identical VBD poses. COM errors and budget refinement are diagnostics, not exact-trajectory gates.','This report is default-parameter development evidence for one rigid-only stateless contact scene, not all 51 demos or parameter generalization.','The contact-normal separation uses the frozen collision manifold. Finite stiffness permits penetration; no exact mesh-distance, global nonpenetration or CCD certificate is claimed.','CPU throughput is below physical real time. A visible native window and GPU runtime require separate checks.','The baseline checkpoint has no new contact training. Shared head migration and training are reported separately.']}
    (directory/'behavior_baseline.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

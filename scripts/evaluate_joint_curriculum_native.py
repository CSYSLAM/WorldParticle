"""Run full affected rigid/joint native tasks on one frozen shared artifact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',default='shared_mimic_v27');p.add_argument('--skip-urdf',action='store_true',help='Run prior tasks separately while the full 100-world URDF task runs in its own immutable checkout');p.add_argument('--skip-mixed',action='store_true',help='Record the complete mixed-contact task as separately pending');p.add_argument('--skip-surface',action='store_true',help='Run complete gripper tasks separately');p.add_argument('--skip-rod',action='store_true',help='Record complete rod tasks as separately pending');args=p.parse_args()
    directory=ROOT/'reports'/args.stage;frozen=json.loads((directory/'checkpoint.json').read_text());checkpoint=ROOT/frozen['checkpoint']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    cases=[('rigid_300','run_rigid_contact_live.py','vbd.example_vbd_rigid_rigid_contact',300,[]),('basic_shapes_300','run_rigid_contact_live.py','basic.example_basic_shapes',300,[]),('bird_120','run_rigid_contact_live.py','contacts.example_balance_bird',120,[]),('domino_120','run_rigid_contact_live.py','contacts.example_domino_spiral',120,[]),('basic_joints_120','run_general_joint_live.py','basic.example_basic_joints',120,[]),('mimic_default_360','run_general_joint_live.py','basic.example_basic_mimic_joint',360,[]),('mimic_negative_360','run_general_joint_live.py','basic.example_basic_mimic_joint',360,['--pitch','-1.2'])]
    if 'contacts.example_newton_cradle' in frozen['trained_official_demos']:cases.append(('cradle_120','run_general_joint_live.py','contacts.example_newton_cradle',120,[]))
    if 'basic.example_basic_conveyor_forces' in frozen['trained_official_demos']:cases.append(('conveyor_forces_180','run_general_joint_live.py','basic.example_basic_conveyor_forces',180,[]))
    if 'basic.example_basic_conveyor' in frozen['trained_official_demos']:cases.append(('conveyor_120','run_general_joint_live.py','basic.example_basic_conveyor',120,[]))
    pending=[]
    if 'basic.example_basic_urdf' in frozen['trained_official_demos']:
        if args.skip_urdf:pending.append('basic.example_basic_urdf')
        else:cases.append(('urdf_600','run_general_joint_live.py','basic.example_basic_urdf',600,[]))
    if 'vbd.example_vbd_soft_rigid_contact' in frozen['trained_official_demos']:
        if args.skip_mixed:pending.append('vbd.example_vbd_soft_rigid_contact')
        else:cases.append(('mixed_contact_300','run_mixed_contact_live.py','vbd.example_vbd_soft_rigid_contact',300,[]))
    if 'vbd.example_vbd_soft_rigid_mix_contact' in frozen['trained_official_demos']:
        if args.skip_mixed:pending.append('vbd.example_vbd_soft_rigid_mix_contact')
        else:cases.append(('mixed_bag_300','run_mixed_contact_live.py','vbd.example_vbd_soft_rigid_mix_contact',300,[]))
    for name,demo in (('gripper_triangle_360','vbd.example_vbd_gripper_soft_triangle'),('gripper_grid_360','vbd.example_vbd_gripper_soft_grid')):
        if demo not in frozen['trained_official_demos']:continue
        if args.skip_surface:pending.append(demo)
        else:cases.append((name,'run_mixed_contact_live.py',demo,360,['--surface-joints']))
    for name,demo,frames in (('rod_initial_rest_360','cable.example_cable_initial_rest_pose',360),('rod_y_junction_180','cable.example_cable_y_junction',180),('rod_twist_360','cable.example_cable_twist',360),('rod_bundle_360','cable.example_cable_bundle_hysteresis',360)):
        if demo not in frozen['trained_official_demos']:continue
        if args.skip_rod:pending.append(demo)
        else:cases.append((name,'run_rod_contact_live.py',demo,frames,[]))
    separately_pending=pending.copy()
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1'};running=[];begin=time.monotonic()
    for name,script,demo,frames,extra in cases:
        path=directory/(name+'.json')
        if path.exists():raise FileExistsError(path)
        command=[sys.executable,'-u',str(ROOT/'scripts'/script),'--checkpoint',str(checkpoint),'--demo',demo,'--device','cpu','--headless','--frames',str(frames),'--test-final','--report',str(path),*extra]
        log=(directory/(name+'.log')).open('w');process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=environment)
        running.append((name,process,log,path));print('started '+name,flush=True)
    results=[]
    while running:
        pending=[]
        for name,process,log,path in running:
            if process.poll() is None:pending.append((name,process,log,path));continue
            log.close();report=json.loads(path.read_text()) if path.exists() else {}
            check=report.get('test_final',report.get('original_test_final'))
            passed=process.returncode==0 and report.get('status')=='INFERENCE_EXECUTED' and check=='PASS'
            assert report.get('checkpoint_sha256')==frozen['checkpoint_sha256']
            assert report.get('full_vbd_calls',report.get('full_vbd_prediction_calls'))==0
            assert report.get('trajectory_files_read',report.get('teacher_trajectory_reads'))==0
            results.append({'name':name,'demo':report.get('demo'),'passed':passed,'frames':report.get('frames'),'physical_substeps':report.get('physical_substeps'),'physical_seconds':report.get('physical_seconds'),'original_test_final':check,'failure':report.get('failure')})
            print('completed '+name+' '+str(passed),flush=True)
        running=pending
        if running:time.sleep(5)
    result={'status':'ALL_AFFECTED_NATIVE_TASKS_PASS' if all(r['passed'] for r in results) else 'NATIVE_TASK_FAILURE','checkpoint_sha256':frozen['checkpoint_sha256'],'actual_trained_official_demos':frozen['trained_official_demo_count'],'cases':results,'seconds':time.monotonic()-begin,'full_vbd_prediction_calls':0,'teacher_trajectory_reads_during_prediction':0,'timing_conditions':'Concurrent single-thread CPU native tasks; other desktop/graphics activity is not isolated. No matched-baseline performance claim.','scope':'Requested native tasks on the same trained weights; negative pitch is an additional parameter probe. Does not certify all 51, general D6 mimic or realtime.'}
    result['separately_pending_native_tasks']=separately_pending
    if separately_pending and result['status']=='ALL_AFFECTED_NATIVE_TASKS_PASS':result['status']='ALL_REQUESTED_PRIOR_NATIVE_TASKS_PASS_URDF_PENDING' if separately_pending==['basic.example_basic_urdf'] else 'ALL_REQUESTED_PRIOR_NATIVE_TASKS_PASS_LONG_TASKS_PENDING'
    (directory/'affected_native_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
    if not all(row['passed'] for row in results):sys.exit(1)


if __name__=='__main__':main()

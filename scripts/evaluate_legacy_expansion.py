"""Execute new material demos serially with one frozen shared checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
CASES=[('mapping','vbd.example_cable_torsion_material_mapping',510),('michell','vbd.example_cable_michell_threshold',360),('bend','vbd.example_cable_bend_stiffness',480),('dahl','vbd.example_cable_dahl_hysteresis',840),('stretch','vbd.example_cloth_stiff_material_stretch',360)]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',default='shared_legacy_suite_v25');args=parser.parse_args()
    directory=ROOT/'reports'/args.stage;frozen=json.loads((directory/'checkpoint.json').read_text());checkpoint=ROOT/frozen['checkpoint']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    native=directory/'native';native.mkdir(parents=True,exist_ok=True)
    summary={'status':'RUNNING','checkpoint_sha256':frozen['checkpoint_sha256'],'cases':[],'all_51_acceptance':False}
    for label,demo,frames in CASES:
        assert demo in frozen['trained_official_demos']
        report=native/(label+'.json');trajectory=native/(label+'.npz')
        if report.exists() or trajectory.exists():raise FileExistsError(f'Native evidence already exists: {label}')
        command=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/run_official_live.py'),'--checkpoint',str(checkpoint),'--demo',demo,'--frames',str(frames),'--headless','--test-final','--report',str(report),'--trajectory-output',str(trajectory)]
        runner_sha_at_launch=hashlib.sha256((ROOT/'scripts/run_official_live.py').read_bytes()).hexdigest()
        print(f'Starting {demo}, {frames} native frames',flush=True)
        with (native/(label+'.log')).open('w') as stream:process=subprocess.run(command,cwd=ROOT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=subprocess.STDOUT)
        if report.exists():
            result=json.loads(report.read_text());assert result['checkpoint_sha256']==frozen['checkpoint_sha256']
            assert result['full_vbd_calls']==result['trajectory_files_read']==0
            row={key:result.get(key) for key in ('demo','status','failure','frames','physical_substeps','physical_seconds','test_final','original_task_metrics','simulation_to_wall_ratio','trajectory_output')}
            row['requested_frames']=frames;row['completed_requested_physics']=result['frames']==frames and result['failure'] is None
        else:row={'demo':demo,'status':'PROCESS_FAILED_BEFORE_REPORT','completed_requested_physics':False,'requested_frames':frames}
        row.update(return_code=process.returncode,runner_sha256=result.get('runner_source_sha256_at_start',runner_sha_at_launch) if report.exists() else runner_sha_at_launch);summary['cases'].append(row)
        (directory/'native_expansion_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(f'Finished {demo}: {row["status"]}, final={row.get("test_final")}',flush=True)
    summary.update(status='REQUESTED_NATIVE_RUNS_COMPLETED',completed_requested_physics=sum(r['completed_requested_physics'] for r in summary['cases']),strict_original_assertions_passed=sum(r.get('test_final')=='PASS' for r in summary['cases']),scope='Full requested physics and original strict assertions are separate from comparable-behavior review. No exact trajectory matching gate, no all-demo or realtime claim.')
    (directory/'native_expansion_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

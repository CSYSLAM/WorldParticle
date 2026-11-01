"""Run full authored tasks through the native shared learned solver wrapper."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FRAMES={
    'softbody.example_softbody_hanging':120,
    'vbd.example_cloth_stiff_material_hanging':120,
    'basic.example_basic_dzhanibekov':480,
    'vbd.example_cable_bend_stiffness':480,
    'vbd.example_cable_bend_twist_analytic':390,
    'vbd.example_cable_dahl_hysteresis':840,
    'vbd.example_cable_michell_threshold':360,
    'vbd.example_cable_torsion_material_mapping':510,
    'vbd.example_cable_twist_transfer':390,
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt')
    parser.add_argument('--only',nargs='+',choices=FRAMES,default=list(FRAMES))
    parser.add_argument('--reports',type=Path,default=ROOT/'reports/rod_cycle_v10/native')
    args=parser.parse_args();directory=args.reports;directory.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest();rows=[]
    implementation={name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('rod_solver.py','rod_rows.py','rod_chain.py','mixed_solver.py','runtime.py','official_inference.py','protected_response.py','inverse_response.py','vector_response.py','vector_ports.py','heterogeneous_backbone.py','hierarchical_response.py','vector_transport.py','unified_graph.py')}
    for identifier in args.only:
        path=directory/(identifier+'.json');report=json.loads(path.read_text()) if path.exists() else {}
        if report.get('checkpoint_sha256')!=digest or report.get('frames')!=FRAMES[identifier] or report.get('implementation_sha256')!=implementation or report.get('learning_enabled') is not True:
            command=[sys.executable,'-B',str(ROOT/'scripts/run_official_live.py'),'--demo',identifier,'--checkpoint',str(args.checkpoint),'--headless','--frames',str(FRAMES[identifier]),'--test-final','--report',str(path)]
            with path.with_suffix('.log').open('w') as log:result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if not path.exists():
                rows.append({'demo':identifier,'completed':False,'returncode':result.returncode,'report_missing':True})
                continue
            report=json.loads(path.read_text())
        assert report['checkpoint_sha256']==digest
        completed=report['frames']==FRAMES[identifier] and report['failure'] is None
        rows.append({'demo':identifier,'completed':completed,'frames':report['frames'],'requested_frames':FRAMES[identifier],'physical_substeps':report['physical_substeps'],'test_final':report['test_final'],'failure':report['failure'],'simulation_to_wall_ratio':report['simulation_to_wall_ratio'],'full_vbd_calls':report['full_vbd_calls'],'trajectory_files_read':report['trajectory_files_read']})
        summary={'status':'RUNNING','checkpoint_sha256':digest,'same_checkpoint_all_cases':True,'cases':rows,'all_51_demo_acceptance':False}
        (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(identifier,'completed',completed,'test_final',report['test_final'],flush=True)
    summary={'status':'TASK_EXECUTION_COMPLETE' if all(row['completed'] for row in rows) else 'TASK_OR_REPORT_FAILURE_RECORDED','checkpoint_sha256':digest,'same_checkpoint_all_cases':True,'cases':rows,'original_final_checks_passed':sum(row.get('test_final')=='PASS' for row in rows),'all_51_demo_acceptance':False}
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()

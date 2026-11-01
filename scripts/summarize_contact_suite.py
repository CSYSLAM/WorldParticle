"""Audit same-weight native tasks and coarse domino propagation at equal time."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',default='shared_contact_suite_v23');parser.add_argument('--concurrent',action='store_true',help='Native scenarios ran concurrently; report times are observations, not isolated benchmarks');args=parser.parse_args()
    directory=ROOT/'reports'/args.stage;frozen=json.loads((directory/'checkpoint.json').read_text())
    path=ROOT/frozen['checkpoint'];assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    cases=[]
    for name in ('rigid_300','basic_shapes_300','bird_120','domino_120'):
        report=json.loads((directory/(name+'.json')).read_text())
        assert report['checkpoint_sha256']==frozen['checkpoint_sha256']
        assert report['full_vbd_calls']==report['trajectory_files_read']==0
        assert report['status']=='INFERENCE_EXECUTED' and report['failure'] is None and report['test_final']=='PASS'
        cases.append({**{key:report[key] for key in ('demo','frames','physical_substeps','physical_seconds','test_final','seconds')},'simulation_to_wall_ratio':report['physical_seconds']/report['seconds']})
    teacher=ROOT/'.local/rigid_contact_v21/domino_spiral_authored.npz'
    counts={}
    for name,path in [('model',directory/'domino_120.npz'),('finite_budget_vbd',teacher)]:
        with np.load(path,allow_pickle=False) as archive:
            q=archive['q'];assert len(q)==1201 and np.isfinite(q).all()
            axis_z=1-2*(q[...,0]**2+q[...,1]**2)
            toppled=axis_z<np.cos(np.pi/4)
            counts[name]={'final_toppled':int(toppled[-1].sum()),'ever_toppled':int(toppled.any(0).sum())}
    result={'status':'FOUR_NATIVE_TASK_CHECKS_PASS','checkpoint_sha256':frozen['checkpoint_sha256'],'actual_trained_official_demos':frozen['trained_official_demo_count'],'all_same_checkpoint':True,'full_vbd_prediction_calls':0,'trajectory_files_read_during_prediction':0,'native_tasks':cases,'domino_at_two_physical_seconds':counts,'teacher_sha256':hashlib.sha256(teacher.read_bytes()).hexdigest(),'scope':'Native final assertions and coarse propagation diagnostic at equal physical time. Reference is read only by this offline report. Does not certify all 51 demos, exact trajectory equality, contact-free interpenetration, held-out parameter generalization or physical realtime.'}
    result['timing_conditions']='Concurrent CPU native scenarios alongside serial GPU material scenarios; observational times only, no isolated or matched-baseline performance claim.' if args.concurrent else 'See individual native reports; no matched-baseline performance claim.'
    (directory/'native_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

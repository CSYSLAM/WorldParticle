"""Compare native inference before and after omitting unused joint Jacobians."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-jacobian',type=Path,required=True)
    parser.add_argument('--energy-only',type=Path,required=True)
    parser.add_argument('--reference-commit',default='555231a')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    records=[json.loads(p.read_text()) for p in (args.full_jacobian,args.energy_only)]
    before,after=records
    for key in ('demo','checkpoint_sha256','checkpoint_selected_update','frames','physical_substeps','dt','device','applied_parameters','execution_mode'):
        assert before[key]==after[key],key
    assert before['demo']=='basic.example_basic_joints' and before['device']=='cuda:0'
    assert all(r['status']=='INFERENCE_EXECUTED' and r['learning_enabled'] and not r['neural_graph_replay']['enabled']
               and r['full_vbd_calls']==r['trajectory_files_read']==0 for r in records)
    def old_hash(path):
        raw=subprocess.check_output(['git','show',f'{args.reference_commit}:{path}'],cwd=ROOT)
        return hashlib.sha256(raw).hexdigest()
    assert before['runner_source_sha256_at_start']==old_hash('scripts/run_official_live.py')
    assert after['runner_source_sha256_at_start']==digest(ROOT/'scripts/run_official_live.py')
    assert before['implementation_sha256'].keys()==after['implementation_sha256'].keys()
    changes={}
    for name,value in before['implementation_sha256'].items():
        path='src/wp_vbd/'+name
        assert value==old_hash(path) and after['implementation_sha256'][name]==digest(ROOT/path),name
        if value!=after['implementation_sha256'][name]:changes[name]={'full_jacobian':value,'energy_only':after['implementation_sha256'][name]}
    assert set(changes)<={'rigid_contact_system.py','general_joint_rows.py','general_joint_scene.py','general_joint_system.py','official.py'}
    # This shared coordinate helper is also changed, although the older
    # native runner did not list it separately in its module inventory.
    changes['joint_coordinates.py']={'full_jacobian':old_hash('src/wp_vbd/joint_coordinates.py'),
                                      'energy_only':digest(ROOT/'src/wp_vbd/joint_coordinates.py')}
    arrays=[]
    for record in records:
        path=Path(record['trajectory_output']['path'])
        assert digest(path)==record['trajectory_output']['sha256']
        with np.load(path,allow_pickle=False) as z:arrays.append({k:z[k].copy() for k in z.files if k!='metadata'})
    assert arrays[0].keys()==arrays[1].keys()
    exact=all(np.array_equal(v,arrays[1][k]) for k,v in arrays[0].items())
    report={'status':'NATIVE_JOINT_ENERGY_TRAJECTORIES_EXACT' if exact else 'NATIVE_JOINT_ENERGY_DIFFERENCES_MEASURED',
            'checkpoint_sha256':before['checkpoint_sha256'],'selected_update':before['checkpoint_selected_update'],
            'frames':before['frames'],'physical_substeps':before['physical_substeps'],
            'all_observed_poses_velocities_and_asset_constants_exact':exact,
            'maximum_differences':{k:float(np.max(np.abs(v.astype(float)-arrays[1][k].astype(float)),initial=0)) for k,v in arrays[0].items()},
            'reference_commit':args.reference_commit,'changed_source_sha256':changes,
            'full_jacobian_seconds':before['seconds'],'energy_only_seconds':after['seconds'],
            'paired_wall_time_ratio':before['seconds']/after['seconds'],
            'full_jacobian_authored_fps':before['authored_frames_per_second'],'energy_only_authored_fps':after['authored_frames_per_second'],
            'gpu_process_observed_mib':[r['gpu_resource_budget']['observed_process_max_mib'] for r in records],
            'native_reports_sha256':{str(p):digest(p) for p in (args.full_jacobian,args.energy_only)},
            'full_vbd_prediction_calls':0,'teacher_trajectory_reads':0,
            'scope':'Serial fresh-process same-checkpoint CUDA native runs. Immutable full-Jacobian source is verified against git; current modules against disk. Runtime includes cold neural calls and monitoring, excludes construction. Frame observations are compared; separate two-step tests cover all shared gradients. Short shared-GPU measurement, not stable throughput, VBD speedup, full-task quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not exact:raise SystemExit(1)


if __name__=='__main__':main()

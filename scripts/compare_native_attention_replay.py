"""Compare matching native runs with eager or replayed pure attention."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eager',type=Path,required=True)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    eager=json.loads(args.eager.read_text());replay=json.loads(args.replay.read_text())
    for key in ('demo','checkpoint_sha256','frames','physical_substeps','dt','applied_parameters','implementation_sha256'):
        assert eager[key]==replay[key],key
    assert eager['status']==replay['status']=='INFERENCE_EXECUTED'
    assert eager['full_vbd_calls']==replay['full_vbd_calls']==eager['trajectory_files_read']==replay['trajectory_files_read']==0
    assert not eager['neural_graph_replay']['enabled']
    assert replay['neural_graph_replay']['captures']>0 and replay['neural_graph_replay']['hits']>0
    arrays=[]
    for record in (eager,replay):
        path=Path(record['trajectory_output']['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['trajectory_output']['sha256']
        with np.load(path,allow_pickle=False) as archive:arrays.append({name:archive[name].copy() for name in archive.files if name!='metadata'})
    assert arrays[0].keys()==arrays[1].keys()
    differences={name:float(np.max(np.abs(arrays[0][name].astype(np.float64)-arrays[1][name].astype(np.float64)),initial=0)) for name in arrays[0]}
    exact=all(np.array_equal(arrays[0][name],arrays[1][name]) for name in arrays[0])
    report={'status':'NATIVE_ATTENTION_REPLAY_TRAJECTORIES_EXACT' if exact else 'NATIVE_ATTENTION_REPLAY_DIFFERENCES_MEASURED',
            'demo':eager['demo'],'checkpoint_sha256':eager['checkpoint_sha256'],'frames':eager['frames'],
            'physical_substeps':eager['physical_substeps'],'all_observed_poses_velocities_and_asset_constants_exact':exact,
            'maximum_differences':differences,'eager_seconds':eager['seconds'],'replay_seconds':replay['seconds'],
            'paired_wall_time_ratio':eager['seconds']/replay['seconds'],
            'eager_authored_fps':eager['authored_frames_per_second'],'replay_authored_fps':replay['authored_frames_per_second'],
            'replay':replay['neural_graph_replay'],'gpu_process_observed_mib':{key:record['gpu_resource_budget']['observed_process_max_mib'] for key,record in (('eager',eager),('replay',replay))},
            'native_reports_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.eager,args.replay)},
            'full_vbd_prediction_calls':0,'teacher_trajectory_reads':0,
            'scope':'Matched same-checkpoint native physical steps, controls, parameters and code. Frame observations, GPU monitoring and NN capture/warmup included; asset/model construction excluded. Short paired measurement on a shared GPU, not full-task quality, stable throughput, VBD speedup or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not exact:raise SystemExit(1)


if __name__=='__main__':main()

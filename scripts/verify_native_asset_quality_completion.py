"""Bind completed long native recordings to their frozen source and audits."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    from run_queued_cuda_probe import identity
    directory=ROOT/'reports/native_asset_quality_v256';launch=json.loads((directory/'launch_verified.json').read_text())
    worker=ROOT/'.local/native_asset_rollout_v251';commit='a463b732c428a2fd32710f09cb07dff11b3918ba'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==commit
    assert subprocess.run(['git','diff','--quiet'],cwd=worker).returncode==0
    modules={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')};results=[]
    for tag,label in (('stiff300','stiff'),('soft_bulk300','soft_bulk')):
        run_path=directory/(tag+'_neural_cpu.json');run=json.loads(run_path.read_text())
        profile_path=directory/(tag+'_neural_profile_cpu.json');profile=json.loads(profile_path.read_text())
        bound=next(r for r in launch['records'] if r['case']==label)
        for pid in (bound['profile_pid'],bound['actual_child_pid']):assert identity(pid) is None
        assert profile['child_pid']==bound['actual_child_pid'] and profile['child_argv']==bound['actual_child_argv'] and profile['child_exit_code']==0
        assert profile['interrupted_for_memory'] is False and profile['sampled_peak_rss_bytes']<8*2**30
        for path,expected in ((profile['log'],profile['log_sha256']),(profile['rss_samples_seconds_bytes_file'],profile['rss_samples_sha256'])):
            assert digest(path)==expected
        assert run['status']=='NATIVE_ASSET_INFERENCE_EXECUTED' and run['failure'] is None
        assert run['physical_substeps']==3000 and run['physical_seconds']==5. and run['neural_response_calls']==12000
        assert run['all_model_tensor_values_unchanged'] is True and run['checkpoint_selected_step']==832
        checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt';assert digest(checkpoint)==run['checkpoint_sha256']
        assert run['implementation_sha256']==modules and run['script_sha256']==digest(worker/'scripts/run_native_asset_live.py')
        assert run['full_vbd_prediction_calls']=={'construct':0,'step':0} and run['teacher_trajectory_reads']==run['new_optimizer_updates']==run['new_training_admissions']==0
        descriptor=Path(run['static_asset_descriptor']);trajectory=run_path.with_suffix('.npz')
        assert digest(descriptor)==run['static_asset_descriptor_sha256']
        data=ROOT/'.local/native_asset_training_v254'/(tag+'_authored.npz')
        with np.load(descriptor,allow_pickle=False) as captured,np.load(data,allow_pickle=False) as qualified:
            fields={k for k in captured.files if k.startswith('source__')}
            assert len(fields)==200 and fields=={k for k in qualified.files if k.startswith('source__')}-{'source__joint_target_q_start'}
            assert all(np.array_equal(captured[key],qualified[key]) for key in fields)
        with np.load(trajectory,allow_pickle=False) as states:
            assert np.array_equal(states['physical_substep'],np.arange(3001))
            assert all(states[key].shape[0]==3001 and np.isfinite(states[key]).all() for key in ('particle_q','body_q'))
            if tag=='stiff300':
                with np.load(ROOT/'reports/native_asset_material_v253/stiff_neural_cpu.npz',allow_pickle=False) as previous:
                    assert all(np.array_equal(states[key][:len(previous[key])],previous[key]) for key in previous.files)
        audits={}
        for suffix in ('geometry_cpu','pairs_cpu'):
            path=directory/(tag+'_'+suffix+'.json');audit=json.loads(path.read_text())
            assert audit['physical_substeps']==3000 and audit['physical_seconds']==5. and audit['quality_accepted'] is False
            for key,actual in (('run_report_sha256',digest(run_path)),('trajectory_sha256',digest(trajectory)),('descriptor_sha256',digest(descriptor))):assert audit[key]==actual
            audits[suffix]={'path':str(path.relative_to(ROOT)),'sha256':digest(path),'unchecked_geometry':audit['unchecked_geometry']}
        geometry=json.loads((directory/(tag+'_geometry_cpu.json')).read_text());pairs=json.loads((directory/(tag+'_pairs_cpu.json')).read_text())
        results.append({'case':label,'physical_substeps':3000,'physical_seconds':5.,'wall_seconds':run['seconds'],
            'neural_response_calls':12000,'checkpoint_selected_step':832,'checkpoint_sha256':run['checkpoint_sha256'],
            'run_report':str(run_path.relative_to(ROOT)),'run_report_sha256':digest(run_path),'trajectory_sha256':digest(trajectory),
            'descriptor_sha256':digest(descriptor),'qualified_data_sha256':digest(data),'static_numeric_fields_bitwise_equal':200,
            'profile_sha256':digest(profile_path),'sampled_peak_rss_bytes':profile['sampled_peak_rss_bytes'],
            'tet_deformation':geometry['tet_deformation'],'cloth_deformation':geometry['cloth_deformation'],
            'soft_volume_profile':pairs['soft_volume_profile'],'strict_transverse_triangle_crossings':geometry['strict_transverse_triangle_crossings'],
            'minimum_rigid_ground_surface_gap_m':min(row['minimum_recorded_surface_ground_separation_m'] for row in geometry['body_surface_ground_gaps']),
            'minimum_particle_radius_ground_gap_m':geometry['particle_radius_surface_ground_gap']['all_recorded_minimum_m'],
            'triangle_primitive_overlap_recorded_states':sum(row['recorded_steps_with_strict_overlap'] for row in pairs['shape_triangle_overlaps']),
            'non_direct_joint_rigid_overlap_recorded_states':sum(row['recorded_steps_with_strict_overlap'] for row in pairs['rigid_primitive_pairs'] if not row['direct_joint_connection']),
            'rigid_containment_witness_recorded_states':sum(row['recorded_steps_with_strict_interior_witnesses'] for row in pairs['rigid_witnesses_inside_soft_tets']),
            'deformable_containment_witness_recorded_states':pairs['deformable_vertices_inside_nonincident_tets']['recorded_steps_with_strict_interior_vertices'],
            'audits':audits})
    result={'status':'BOTH_FROZEN_FIVE_SECOND_NATIVE_RECORDINGS_COMPLETED_AND_PARTIAL_GEOMETRY_BOUND',
        'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'worker_commit':commit,'results':results,
        'stiff_first_600_substeps_bitwise_equal_to_previous_one_second_recording':True,
        'quality_accepted':False,'realtime_accepted':False,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),
        'scope':'Actual stopped producers, successful exit, source/checkpoint/profile/audit hashes and all200 static fields bound. Both are old832/40-official weights on new untrained material assets. Sampled geometry and5s stability do not certify continuous nonpenetration, generalization, final visual quality or realtime.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

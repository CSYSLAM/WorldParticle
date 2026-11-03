"""Bind coarse-step controls, including the retained failed physical prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    from wp_vbd.native_geometry_review import measure as geometry
    from wp_vbd.native_pair_geometry import measure as pairs
    directory=ROOT/'reports/native_timestep_v268';rows=[];first_source=None;first_checkpoint=None
    inputs=[('micro_neural',ROOT/'reports/native_asset_quality_v256/stiff300_neural_cpu.json'),
        ('dt60_neural',directory/'full5s/neural_dt60_300frames_cpu.json'),
        ('dt60_physical_failed',directory/'full5s/physical_dt60_300frames_cpu.json'),
        ('dt60_native_reference',directory/'full5s/reference_dt60_300frames_cpu.json'),
        ('dt120_neural',directory/'dt120_full5s/neural_dt120_300frames_cpu.json'),
        ('dt120_physical',directory/'dt120_full5s/physical_dt120_300frames_cpu.json'),
        ('dt120_native_reference',directory/'dt120_full5s/reference_dt120_300frames_cpu.json')]
    for label,path in inputs:
        run=json.loads(path.read_text());descriptor=Path(run['static_asset_descriptor']);trajectory=path.with_suffix('.npz')
        assert digest(descriptor)==run['static_asset_descriptor_sha256']
        with np.load(descriptor,allow_pickle=False) as archive:source={k[8:]:archive[k] for k in archive.files if k.startswith('source__')}
        assert len(source)==200
        if first_source is None:first_source=source
        else:assert source.keys()==first_source.keys() and all(np.array_equal(v,first_source[k]) for k,v in source.items())
        with np.load(trajectory,allow_pickle=False) as archive:
            points=archive['particle_q'].astype(float);pose=archive['body_q'].astype(float);steps=archive['physical_substep']
        assert len(points)==run['physical_substeps']+1 and np.array_equal(steps,np.arange(len(points)))
        assert np.isfinite(points).all() and np.isfinite(pose).all()
        assert np.array_equal(points[0],source['particle_q']) and np.array_equal(pose[0],source['body_q'])
        reference=run.get('reference_only') is True;failed=run['failure'] is not None
        if reference:
            assert run['status']=='OFFLINE_NATIVE_ASSET_REFERENCE_GENERATED' and run['offline_vbd_reference_calls']=={'construct':1,'step':run['physical_substeps']}
        else:
            assert run['full_vbd_prediction_calls']=={'construct':0,'step':0} and run['teacher_trajectory_reads']==0 and run['all_model_tensor_values_unchanged']
            if first_checkpoint is None:first_checkpoint=run['checkpoint_sha256']
            else:assert run['checkpoint_sha256']==first_checkpoint
            assert run['neural_response_calls']==(4*run['physical_substeps'] if run['learned_corrections_enabled'] else 0)
        assert failed==(label=='dt60_physical_failed')
        if not failed:assert run['physical_seconds']==5.
        else:assert run['status']=='NATIVE_ASSET_INFERENCE_INCOMPLETE' and run['physical_substeps']==204 and run['physical_seconds']==3.4
        # Observe an explicitly labeled prefix without admitting it as a
        # completed run to the normal complete-recording review entrypoints.
        g=geometry(source,points,pose,run['physical_dt']);p=pairs(source,points,pose)
        tets=source['tet_indices'];rest=source['particle_q'].astype(float)
        dm=(rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(0,2,1)
        j=np.linalg.det((points[:,tets[:,1:]]-points[:,tets[:,:1]]).transpose(0,1,3,2)@np.linalg.inv(dm))
        weight=np.abs(np.linalg.det(dm));volume=(j*weight).sum(-1)/weight.sum()
        rows.append({'case':label,'run_report':str(path.relative_to(ROOT)),'run_report_sha256':digest(path),'trajectory_sha256':digest(trajectory),
            'descriptor_sha256':digest(descriptor),'all200_static_fields_bitwise_equal':True,'failure':run['failure'],
            'prefix_only':failed,'physical_dt':run['physical_dt'],'physical_substeps':run['physical_substeps'],'physical_seconds':run['physical_seconds'],
            'wall_seconds':run['seconds'],'checkpoint_sha256':None if reference else run['checkpoint_sha256'],
            'neural_response_calls':None if reference else run['neural_response_calls'],'tet_deformation':g['tet_deformation'],
            'minimum_total_soft_volume_ratio':float(volume.min()),'final_total_soft_volume_ratio':float(volume[-1]),
            'cloth_deformation':g['cloth_deformation'],'strict_crossing_recorded_states':g['strict_transverse_triangle_crossings']['recorded_steps_with_crossings'],
            'minimum_rigid_ground_gap_m':min(r['minimum_recorded_surface_ground_separation_m'] for r in g['body_surface_ground_gaps']),
            'minimum_particle_radius_ground_gap_m':g['particle_radius_surface_ground_gap']['all_recorded_minimum_m'],
            'triangle_primitive_overlap_recorded_states':sum(r['recorded_steps_with_strict_overlap'] for r in p['shape_triangle_overlaps']),
            'non_direct_joint_rigid_overlap_recorded_states':sum(r['recorded_steps_with_strict_overlap'] for r in p['rigid_primitive_pairs'] if not r['direct_joint_connection']),
            'rigid_containment_witness_recorded_states':sum(r['recorded_steps_with_strict_interior_witnesses'] for r in p['rigid_witnesses_inside_soft_tets']),
            'deformable_containment_witness_recorded_states':p['deformable_vertices_inside_nonincident_tets']['recorded_steps_with_strict_interior_vertices'],
            'unchecked_geometry':p['unchecked_geometry']})
        if label in ('dt60_neural','dt60_physical_failed'):
            mode='neural' if label=='dt60_neural' else 'physical'
            with np.load(directory/(mode+'_dt60_60frames_cpu.npz'),allow_pickle=False) as previous:
                assert np.array_equal(points[:61],previous['particle_q']) and np.array_equal(pose[:61],previous['body_q'])
    diagnostic=directory/'full5s/physical_failure_diagnostics_cpu.json';replay=json.loads(diagnostic.read_text())
    assert replay['failure'] is not None and replay['physical_substeps']==204
    with np.load(diagnostic.with_suffix('.npz'),allow_pickle=False) as a,np.load(directory/'full5s/physical_dt60_300frames_cpu.npz',allow_pickle=False) as b:
        assert all(np.array_equal(a[k],b[k]) for k in b.files)
    window=directory/'window_dt60_cpu.json';visible=json.loads(window.read_text());assert not visible['headless'] and visible['software_rendering'] and visible['failure'] is None
    assert 'llvmpipe' in visible['renderer'].lower() and visible['neural_response_calls']==240 and visible['all_model_tensor_values_unchanged']
    result={'status':'SAME_PHYSICS_TIMESTEP_CONTROLS_AND_FAILED_PREFIX_BOUND_CPU','records':rows,
        'all200_static_numeric_fields_and_initial_native_states_bitwise_equal':True,'all_neural_weights_sha256':first_checkpoint,
        'dt60_full_and_failed_prefix_first_second_bitwise_equal_to_initial_controls':True,
        'failed_dt60_physical_replay_all_recorded_states_bitwise_equal':True,
        'failure_replay_report_sha256':digest(diagnostic),'failure_acceptance_diagnostic':replay['failure_acceptance_diagnostic'],
        'actual_native_window_report_sha256':digest(window),'native_window_seconds':visible['seconds'],'native_window_physical_seconds':visible['physical_seconds'],
        'quality_accepted':False,'realtime_accepted':False,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'measurement_sha256':{name:digest(ROOT/'src/wp_vbd'/name) for name in ('native_geometry_review.py','native_pair_geometry.py')},
        'scope':'Explicit same-material numerical-step study on old832/40 weights. Every full run and failed physical3.4s prefix retained separately; no teacher inference/fallback. Same-h native references are offline production10-iteration controls, not converged truth. Micro and coarse NN use different already-audited source revisions, so wall differences are not an isolated dt-only speedup. Sampled geometry omits continuous paths/complete containment; no macrostep training, all-asset quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':result['status'],'cases':len(rows),'failure_acceptance_diagnostic':result['failure_acceptance_diagnostic']},indent=2))


if __name__=='__main__':main()

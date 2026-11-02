"""Audit full authored cloth trace and actual closest-feature load coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tape',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    manifest_path=a.tape/'manifest.json';manifest=json.loads(manifest_path.read_text())
    assert manifest['status']=='PHYSICAL_SUBSTEP_TRACE_READY' and manifest['vbd_instances']==1
    assert manifest['source_sha']=='25298aea1691e060c86f95e8d2b773c898c006d3'
    assert manifest['solvers'][0]['body_count']==0
    static=a.tape/'static.npz';assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static) as data:
        triangles=data['solver0__model__tri_indices'];edges=data['solver0__model__edge_indices'][:,2:]
        mobile=(data['solver0__model__particle_inv_mass']>0)&((data['solver0__model__particle_flags']&int(newton.ParticleFlags.ACTIVE))!=0)
        material_kind=np.ones(len(mobile),dtype=np.int64)
        tets=data['solver0__model__tet_indices']
        if len(tets):material_kind[np.unique(tets)]=0
    from wp_vbd.self_contact_query import interaction_geometry
    cfg=manifest['solvers'][0]['configuration'];assert cfg['particle_enable_self_contact']
    margin,_=interaction_geometry(cfg)
    example,_,_=make_example(manifest['id'],reference=False,preserve_defaults=True)
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden during trace qualification audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    count=0;previous=None;peak={key:0 for key in ('VF','EE')};loaded={key:0 for key in peak};loaded_steps={key:0 for key in peak};zero_bound=0;sentinel_slots=0;maximum_velocity=0.;pin_command_changes=0
    cross_loaded={key:0 for key in peak};cross_steps={key:[] for key in peak}
    for values,timing in read_tape(a.tape):
        assert timing['sequence']==count and timing['solver_slot']==0
        incoming=values['input__particle_q'];out=values['output__particle_q'];velocity=values['output__particle_qd']
        if previous is not None:
            assert np.array_equal(incoming[mobile],previous[mobile])
            assert np.array_equal(values['input__particle_qd'][mobile],previous_velocity[mobile])
            pin_command_changes+=int(not np.array_equal(incoming[~mobile],previous[~mobile]))
        assert np.isfinite(out).all() and np.isfinite(velocity).all()
        positions=torch.from_numpy(out.astype(np.float64));maximum_velocity=max(maximum_velocity,float(np.linalg.norm(velocity,axis=-1).max()))
        for name,key,compute in (('VF','vertex_colliding_triangles',vertex_face),('EE','edge_colliding_edges',edge_edge)):
            pairs=values['self_contact_after__'+key]
            valid=(pairs>=0).all(-1);sentinel_slots+=int((~valid).sum());pairs=pairs[valid]
            if name=='VF':owners=np.concatenate((triangles[pairs[:,1]],pairs[:,:1]),-1)
            else:
                pairs=np.unique(np.sort(pairs,axis=-1),axis=0)
                owners=np.concatenate((edges[pairs[:,0]],edges[pairs[:,1]]),-1)
            geometry=compute(positions[owners]);active=geometry.distance<margin
            kinds=torch.from_numpy(material_kind[owners])
            participating=(geometry.weights>0).any(1)
            cross=((kinds==0)&participating).any(-1)&((kinds==1)&participating).any(-1)
            cross_active=active&cross
            cross_loaded[name]+=int(cross_active.sum())
            if bool(cross_active.any()):cross_steps[name].append(count)
            peak[name]=max(peak[name],len(pairs));loaded[name]+=int(active.sum());loaded_steps[name]+=int(active.any())
            zero_bound+=int((geometry.separation_lower_bound<=0).sum())
        previous=out;previous_velocity=velocity;last_velocity=velocity;count+=1
    assert count==manifest['physical_vbd_calls']
    example.state_0.particle_q.assign(previous);example.state_0.particle_qd.assign(last_velocity);example.sim_time=count*example.sim_dt
    failure=None
    try:example.test_final()
    except Exception as error:failure=repr(error)
    def ranges(indices):
        result=[]
        for index in indices:
            if result and index==result[-1][1]:result[-1][1]=index+1
            else:result.append([index,index+1])
        return result
    result={'status':'FULL_CLOTH_SOURCE_TRACE_AUDITED' if failure is None else 'SOURCE_FINAL_REVIEW_REQUIRED','source_final_failure':failure,
            'demo':manifest['id'],'frames':manifest['frames_completed'],'physical_substeps':count,'physical_seconds':count*example.sim_dt,
            'source_particle_count':len(previous),'source_material_and_control_budget_preserved':True,
            'accepted_dynamic_particle_continuity_bitexact':True,'source_final_check_after_full_trace':'PASS' if failure is None else 'FAIL',
            'prescribed_particle_count':int((~mobile).sum()),'prescribed_command_changes':pin_command_changes,
            'physical_self_contact_margin_m':margin,
            'peak_source_candidate_unique_pairs':peak,'F64_loaded_pairs_at_accepted_outputs':loaded,'steps_with_loaded_pairs':loaded_steps,
            'F64_loaded_soft_cloth_pairs_at_accepted_outputs':cross_loaded,
            'source_input_indices_with_soft_cloth_load_ranges':{key:ranges(values) for key,values in cross_steps.items()},
            'source_sentinel_slots_excluded_explicitly':sentinel_slots,'source_pairs_without_positive_output_separation_certificate':zero_bound,
            'maximum_recorded_particle_speed_m_s':maximum_velocity,
            'offline_collector_vbd_calls':count,'full_vbd_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
            'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Complete original-budget trace continuity, final task checks and independent closest-feature coverage on source-reported pairs. Source candidate buffers describe source refresh times; this is not a new-model candidate-completeness, convergence-teacher or training-admission result.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

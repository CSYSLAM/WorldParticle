"""Measure complete AABB witness capacity for the original4000-body pile."""
import argparse
import copy
import functools
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--query',action='store_true',help='Also execute one complete bounded native query on the original pile')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rigid_contact_memory import authored_policy
    from wp_vbd.analytic_contact_capacity import AnalyticAabbCapacity,overlapping_pair_count
    from wp_vbd.rigid_contact_capacity import capacity
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in capacity audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    # Independent scalar pair enumeration, including touching, empty and
    # degenerate boxes, tests the counter separately from native geometry.
    rng=np.random.default_rng(145);counts=[]
    for n in (0,1,7,129):
        lo=rng.normal(size=(n,3)).astype(np.float32);hi=lo+rng.uniform(0,2,size=(n,3)).astype(np.float32)
        if n>=7:lo[1]=hi[0];hi[1]=lo[1];lo[2]=hi[2]=0.
        expected=sum(bool(np.all(lo[i]<=hi[j]) and np.all(hi[i]>=lo[j])) for i in range(n) for j in range(i+1,n))
        assert all(overlapping_pair_count(lo,hi,chunk=c)==expected for c in (1,7,256))
        counts.append({'shapes':n,'scalar_pairs':expected})
    example,solvers,arguments=make_example('cable.example_cable_pile',reference=False,preserve_defaults=True)
    m=example.model;policy=authored_policy(example)
    scene=export_model(m,solvers[0][1],'cable.example_cable_pile',newton,example.sim_dt,'cpu',contact_policy=policy,
                       bounded_analytic_buffers=args.query)
    declared,declared_policy=capacity(m,scene,newton);budget=.05*scene.length
    query_model=copy.copy(m);query_model.shape_gap=wp.array(m.shape_gap.numpy()+budget/.85,dtype=wp.float32,device=m.device)
    counter=AnalyticAabbCapacity(query_model,wp,newton);state=m.state();begin=time.perf_counter()
    measured=counter.measure(state);seconds=time.perf_counter()-begin
    assert measured['primitive_witness_bound']<=declared
    query_result=None
    if args.query:
        from wp_vbd.rigid_contact_runtime import CollisionOracle
        initial=scene.initial_state(m,wp)
        assert initial.history['contact_match_keys'].shape[1]==1
        oracle=CollisionOracle(m,scene,wp,newton);start=time.perf_counter();packet=oracle.query(initial)
        broad_pairs=int(oracle.pipeline.broad_phase_pair_count.numpy()[0]);allocated=len(oracle.contacts.rigid_contact_shape0)
        assert len(packet.owners)==packet.source_count<=allocated
        assert broad_pairs<=oracle.maximum_aabb_pair_bound and packet.source_count<=2*broad_pairs
        query_result={'native_candidates_not_loads':packet.source_count,'native_broad_phase_pairs':broad_pairs,
            'complete_AABB_pairs_before_filters_on_projected_pose':oracle.maximum_aabb_pair_bound,
            'native_contact_capacity':allocated,'cold_history_prefix':1,
            'captured_complete_query_cache_rows':int(oracle.contact_history_proposal['contact_match_count'][0,0]),
            'allocation_records':oracle.capacity_reallocations,'CPU_query_seconds':time.perf_counter()-start,
            'all_native_slots_preserved':True,'matching_mode':packet.matching_mode}
    result={'status':'FULL_ORIGINAL_PILE_AABB_CAPACITY_COUNTED_CPU','demo':'cable.example_cable_pile',
        'body_count':m.body_count,'shape_count':m.shape_count,'rod_count':len(scene.rod.joints),
        'original_arguments':arguments,'matching_policy':policy,'surface_motion_budget_m':budget,
        'expanded_detection_gap_addition_m':budget/.85,'all_pair_witness_capacity':declared,
        'all_pair_capacity_policy':declared_policy,'measured_initial':measured,'CPU_count_seconds':seconds,
        'capacity_reduction_factor':declared/max(1,measured['primitive_witness_bound']),
        'actual_native_query':query_result,
        'scalar_counter_cases':counts,'full_vbd_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/analytic_contact_capacity.py').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Original4000-body authored pile and unchanged expanded motion envelope. Count uses exact pinned AABB geometry and ignores all filters conservatively. Optional native query checks all emitted rows; candidates are not loads. Full original-pile neural gradients, accepted dynamics, trajectory and GPU resource admission remain unproven.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

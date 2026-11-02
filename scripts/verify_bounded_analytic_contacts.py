"""Compare complete adaptive contact buffers with full all-pair buffers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_memory import initial_history as cache_history
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    _,solvers,_=make_example('cable.example_cable_initial_rest_pose',reference=False,preserve_defaults=True)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in adaptive buffer verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    configuration={**solvers[0][1],'rigid_contact_history':True}
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver(stored['config']['model']).eval();network.load_state_dict(stored['model'])
    builder=newton.ModelBuilder(gravity=(0.,0.,-9.81))
    ids,_=builder.add_rod(rod=newton.Rod([wp.vec3(i*.02,0.,.0029995) for i in range(37)],radius=.003),
        stretch_stiffness=1000.,bend_stiffness=10.,bend_damping=.05,body_frame_origin='start')
    pins=[int(ids[0]),int(ids[-1])]
    for body in pins:
        builder.body_mass[body]=builder.body_inv_mass[body]=0.
        builder.body_inertia[body]=builder.body_inv_inertia[body]=wp.mat33(0.)
    builder.add_ground_plane();builder.color();asset=builder.finalize();base=asset.body_q.numpy().copy()
    def native_copy(value):
        target=asset.state()
        for key in ('body_q','body_qd','body_f'):getattr(target,key).assign(getattr(value,key).numpy())
        return target
    def native_equal(a,b):return all(np.array_equal(getattr(a,k).numpy(),getattr(b,k).numpy()) for k in ('body_q','body_qd','body_f'))
    def history_equal(a,b):return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    results=[]
    for mode in ('latest','sticky'):
        policy={'mode':mode,'position_threshold':.0005,'normal_dot_threshold':.995}
        def runtime(native,bounded):
            scene=export_model(asset,configuration,'research.adaptive_contact_fixture',newton,.001,'cpu',
                contact_policy=policy,bounded_analytic_buffers=bounded)
            return RodContactExampleSolver(network,scene,native,.001,wp,newton,asset)
        def command(native,index):
            q=native.body_q.numpy();q[pins]=base[pins];q[pins,2]+=index*np.array([2e-7,4e-7]);native.body_q.assign(q)
            f=native.body_f.numpy();f[:,0]=1e-4;native.body_f.assign(f)
        old_native=asset.state();adaptive_native=asset.state()
        old=runtime(old_native,False);adaptive=runtime(adaptive_native,True)
        assert old.scene.metadata['contact_history_capacity']>1024
        assert old.history['contact_match_keys'].shape[1]>1 and adaptive.history['contact_match_keys'].shape[1]==1
        declared=old.scene.metadata['contact_history_capacity'];restart=None;loaded=[]
        for index in range(1,5):
            command(old_native,index);command(adaptive_native,index)
            a=asset.state();b=asset.state();old.step(old_native,a,asset.control(),None,.001);adaptive.step(adaptive_native,b,asset.control(),None,.001)
            assert native_equal(a,b) and history_equal(old.history,adaptive.history),(mode,index)
            loaded.append(adaptive.last_diagnostic['active_rigid_contact_rows'])
            old_native,adaptive_native=a,b
            if index==2:
                restart=(native_copy(b),{k:v.clone() for k,v in adaptive.history.items()})
                start=adaptive.read(b);before={k:v.clone() for k,v in start.history.items()}
                dense_x=start.x.clone();dense_x[:,:-1]=dense_x[:,0:1]
                dense=State(dense_x,start.q,start.v,start.omega,start.history)
                dense_contacts=adaptive.oracle.query(dense)
                assert len(dense_contacts.owners)>0 and adaptive.oracle.capacity_reallocations
                assert history_equal(start.history,before),'A scratch query cannot publish physical history'
        assert all(n>0 for n in loaded)
        # An older serialized cache may have more unused padding than the
        # newly allocated query. Every valid row must still restore exactly.
        restored=runtime(restart[0],True);restored.history=restart[1]
        state=restored.read(restart[0]);padding=cache_history(restored.scene,state,capacity=declared)
        for name,value in padding.items():
            incoming=restored.history[name]
            if value.shape==incoming.shape:value.copy_(incoming)
            else:value[:,:incoming.shape[1]].copy_(incoming)
            restored.history[name]=value
        for index in (3,4):
            command(restart[0],index);target=asset.state();restored.step(restart[0],target,asset.control(),None,.001);restart=(target,restart[1])
        assert native_equal(adaptive_native,restart[0]) and history_equal(adaptive.history,restored.history)
        before={k:v.clone() for k,v in adaptive.history.items()};steps=adaptive.steps
        bad=native_copy(adaptive_native);command(bad,5);q=bad.body_q.numpy();q[pins[0],0]+=2*adaptive.oracle.motion_budget;bad.body_q.assign(q)
        untouched=asset.state();untouched_before=native_copy(untouched)
        try:adaptive.step(bad,untouched,asset.control(),None,.001)
        except RuntimeError as e:assert 'rejected' in str(e)
        else:raise AssertionError('Oversized command must reject')
        assert adaptive.steps==steps and history_equal(adaptive.history,before) and native_equal(untouched,untouched_before)
        command(old_native,5);command(adaptive_native,5);a=asset.state();b=asset.state()
        old.step(old_native,a,asset.control(),None,.001);adaptive.step(adaptive_native,b,asset.control(),None,.001)
        assert native_equal(a,b) and history_equal(old.history,adaptive.history)
        results.append({'mode':mode,'body_count':asset.body_count,'declared_all_pair_witness_capacity':declared,
            'native_history_4_steps_bitexact_to_all_pair_buffers':True,'forced_dense_query_reallocations':adaptive.oracle.capacity_reallocations,
            'oversized_serialized_padding_restart_2_plus_2_bitexact':True,'scratch_query_does_not_commit':True,
            'rejected_native_output_history_counter_unchanged':True,'retry_bitexact_to_uninterrupted_all_pair_buffers':True,
            'actual_loaded_contact_rows':loaded,'maximum_allocated_contact_capacity':adaptive.oracle.maximum_allocated_contact_capacity})
        print(json.dumps(results[-1]),flush=True)
    result={'status':'BOUNDED_ANALYTIC_BUFFERS_NATIVE_HISTORY_EQUIVALENCE_CPU_PASS','results':results,
        'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
        'full_vbd_prediction_calls':0,'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Shared648 loaded native fixture, latest/sticky, complete AABB counts, capacity growth, sparse/padded restart and rejection. No original4000-body neural gradients, full pile trajectory or GPU resource admission claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

"""Restart Newton's native learned solver without ageing physical history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v96/shared_step_000525.pt')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.physical_loads import owner_loads
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,solvers,_=make_example('vbd.example_vbd_gripper_soft_triangle',reference=False,preserve_defaults=True)
    model=example.model;configuration=solvers[0][1];dt=example.sim_dt
    example._advance_waypoint()
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver(stored['config']['model']).eval();network.load_state_dict(stored['model'])
    scene=export_model(model,configuration,'research.coupling_history',newton,dt,'cpu')
    runtime=SurfaceJointExampleSolver(network,scene,dt,wp,newton,model,example.state_0)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in native learned coupling test')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    fields=('particle_q','particle_qd','body_q','body_qd')
    def snapshot(native):return {key:getattr(native,key).numpy().copy() for key in fields}
    def restored(value):
        native=model.state()
        for key in fields:getattr(native,key).assign(value[key])
        return native
    def hist():return {key:value.clone() for key,value in runtime.history.items()}
    def equal_history(left,right):return left.keys()==right.keys() and all(torch.equal(value,right[key]) for key,value in left.items())
    def advance(native,count):
        output=model.state()
        for _ in range(count):
            native.clear_forces();runtime.step(native,output,example.control,None,dt);native,output=output,native
        return native
    # Establish nonempty, initialized pin/winding history before the entry.
    initial=advance(restored(snapshot(example.state_0)),1)
    initial_value=snapshot(initial);baseline=hist();base_steps=runtime.steps
    entry_dt=3*dt
    runtime.coupling_notify_iteration_restarts(True)
    runtime.coupling_notify_input_state_update(initial,0,dt=entry_dt)
    first=advance(restored(initial_value),3);first_value=snapshot(first);first_history=hist()
    assert runtime._coupling_transaction.complete and runtime.steps==base_steps+3
    # A replay with physical readout enabled must have identical state/history.
    scene.request_physical_load_packets=True
    runtime.coupling_notify_input_state_update(restored(initial_value),0,iteration_restart=True,dt=entry_dt)
    assert runtime.steps==base_steps and equal_history(runtime.history,baseline)
    replay=advance(restored(initial_value),1)
    # Force/pose sync callbacks inside an outer iteration cannot rebase history.
    runtime.coupling_notify_input_state_update(replay,0,dt=entry_dt)
    assert runtime._coupling_transaction.baseline_steps==base_steps and runtime._coupling_transaction.substeps==1
    replay=advance(replay,2)
    assert all(np.array_equal(first_value[key],snapshot(replay)[key]) for key in fields)
    assert equal_history(first_history,runtime.history) and runtime.steps==base_steps+3
    packets=runtime.last_diagnostic['physical_load_packets']
    families=[packet.family for packet in packets]
    assert {'rigid_contact','surface_contact','joint'}<=set(families)
    assert all(bool(torch.isfinite(owner_loads(packet)).all()) for packet in packets)
    # Fail the second physical substep of another replay. Native output stays
    # untouched and all entry history/counters return to the pass-0 baseline.
    runtime.coupling_notify_input_state_update(restored(initial_value),0,iteration_restart=True,dt=entry_dt)
    partial=advance(restored(initial_value),1);output=model.state();saved_output=snapshot(output);incoming=snapshot(partial)
    wp.to_torch(partial.particle_f)[0,2]=1e8
    try:runtime.step(partial,output,example.control,None,dt)
    except RuntimeError as exc:failure=str(exc)
    else:raise AssertionError('Excessive force was accepted')
    assert runtime.steps==base_steps and equal_history(runtime.history,baseline)
    assert all(np.array_equal(saved_output[key],snapshot(output)[key]) for key in fields)
    assert all(np.array_equal(incoming[key],snapshot(partial)[key]) for key in fields)
    assert runtime._coupling_transaction.phase=='aborted'
    # A failed pass can then replay from the original native entry exactly.
    runtime.coupling_notify_input_state_update(restored(initial_value),0,iteration_restart=True,dt=entry_dt)
    recovered=advance(restored(initial_value),3)
    assert all(np.array_equal(first_value[key],snapshot(recovered)[key]) for key in fields)
    assert equal_history(first_history,runtime.history) and runtime.steps==base_steps+3
    # Next actual physical entry begins at the previous accepted pass, once.
    runtime.coupling_notify_input_state_update(recovered,0,dt=dt)
    assert runtime._coupling_transaction.baseline_steps==base_steps+3
    advance(recovered,1)
    result={'status':'NATIVE_COUPLED_HISTORY_RESTART_AND_ATOMIC_REJECTION_PASS','device':'cpu',
        'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'demo':'vbd.example_vbd_gripper_soft_triangle','entry_substeps':3,
        'readout_enabled_replay_state_and_history_bitexact':True,
        'force_only_notification_does_not_rebase_entry':True,
        'rejected_partial_entry_restores_initial_history_and_counter':True,
        'rejected_native_output_and_input_pose_velocity_unchanged':True,
        'replay_after_rejection_bitexact':True,'physical_load_families':families,
        'native_successful_step_counter':runtime.steps,'numerical_coupling_step_attempts':runtime.coupling_step_attempts,
        'original_rejection':failure[:300],'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__),ROOT/'src/wp_vbd/physical_loads.py',ROOT/'src/wp_vbd/coupled_history.py',
             ROOT/'src/wp_vbd/mixed_contact_runtime.py',ROOT/'src/wp_vbd/rigid_contact_solver.py')},
        'scope':'One native learned gripper asset: receiving-side physical history lifecycle and evaluated contact/joint packets. No Newton ModelView ownership refresh, complete external coupled demo, training admission or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

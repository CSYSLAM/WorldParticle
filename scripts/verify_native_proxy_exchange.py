"""Run an original coupled gripper through the shared learned VBD replacement."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--proxy-iterations',type=int)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    # Reuse the exact pinned external backend environment without modifying
    # the Python environment of the running GPU trainer.
    backend=Path('/home/oem/code/engine/newton/.venv/lib/python3.12/site-packages')
    overrides=ROOT/'.local/official_ref_overrides'
    sys.path.extend([str(overrides),str(backend)])
    from importlib.metadata import version
    from wp_vbd.official import make_example
    from wp_vbd.coupled_proxy import export_model,CoupledProxySurfaceSolver
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('Full VBD construction forbidden')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('Full VBD step forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    result={'status':'NATIVE_PROXY_SHARED_MODEL_CHECK_RUNNING','device':'cpu','full_vbd_calls':calls,
        'new_optimizer_updates':0,'training_admissions':0,'failure':None}
    began=time.monotonic()
    try:
        requested=() if args.proxy_iterations is None else ('--proxy-iterations',str(args.proxy_iterations))
        example,solvers,arguments=make_example('multiphysics.example_proxy_joint_gripper',arguments=requested,reference=False,preserve_defaults=True)
        stub,configuration=solvers[0];entry=example.solver._entries['vbd'];view=entry.view
        gap=view.shape_gap.numpy().copy();parent_gap=example.model.shape_gap.numpy().copy()
        stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu',mmap=True)
        model=MixedSolver(stored['model_config']).eval();model.load_state_dict(stored['model'])
        contacts=example.solver.get_proxy_contacts('mjc','vbd')
        full_surface=bool(contacts._enable_rigid_soft_full_surface_contact) if contacts is not None else False
        scene=export_model(view,configuration,'multiphysics.example_proxy_joint_gripper',newton,example.sim_dt,'cpu',full_surface=full_surface)
        runtime=CoupledProxySurfaceSolver(model,scene,example.sim_dt,wp,newton,view,entry.state_0)
        runtime.coupling_notify_iteration_restarts(True)
        assert np.array_equal(view.shape_gap.numpy(),gap) and np.array_equal(example.model.shape_gap.numpy(),parent_gap)
        assert runtime.oracle.query_model._overrides is not view._overrides
        entry.solver=runtime
        example.step()
        assert runtime.steps==example.sim_substeps and runtime._coupling_transaction.complete
        assert all(np.isfinite(getattr(example.state_0,key).numpy()).all() for key in ('particle_q','particle_qd','body_q','body_qd'))
        feedback=runtime._coupling_transaction.feedback()
        assert bool(torch.isfinite(feedback).all())
        saved_history={key:value.clone() for key,value in runtime.history.items()};steps=runtime.steps
        parent_mass=example.model.body_mass.numpy().copy();parent_inertia=example.model.body_inertia.numpy().copy()
        indices=wp.array(list(range(view.body_count)),dtype=int,device='cpu')
        view.set_body_inertial_properties(indices,wp.array(view.body_mass.numpy()*1.1,dtype=float,device='cpu'),
            wp.array(view.body_inertia.numpy()*1.1,dtype=wp.mat33,device='cpu'))
        runtime.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        assert runtime.steps==steps and all(torch.equal(value,runtime.history[key]) for key,value in saved_history.items())
        n=view.particle_count;b=view.body_count
        assert torch.equal(runtime.scene.mass[n:n+b],wp.to_torch(view.body_mass).double())
        assert np.array_equal(example.model.body_mass.numpy(),parent_mass) and np.array_equal(example.model.body_inertia.numpy(),parent_inertia)
        assert np.array_equal(view.shape_gap.numpy(),gap)
        accepted_scene=runtime.scene;accepted_mass=runtime.scene.mass.clone();accepted_steps=runtime.steps
        view_mass=view.body_mass.numpy().copy();invalid=view_mass.copy();invalid[0]=-1
        view.body_mass.assign(invalid)
        try:
            try:runtime.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
            except ValueError:pass
            else:raise AssertionError('Invalid external inertia was accepted')
        finally:view.body_mass.assign(view_mass)
        assert runtime.scene is accepted_scene and torch.equal(runtime.scene.mass,accepted_mass) and runtime.steps==accepted_steps
        result.update(status='NATIVE_PROXY_SHARED_MODEL_FRAME_AND_INERTIAL_REFRESH_PASS',
            demo='multiphysics.example_proxy_joint_gripper',checkpoint_step=stored['step'],
            checkpoint_model_configuration=stored['model_config'],active_neural_parameters=46882811,
            native_physical_substeps=runtime.steps,proxy_nodes=int(scene.proxy_mask.sum()),primary_mobile_nodes=int(scene.owned_response.sum()),
            native_coupling_step_attempts=runtime.coupling_step_attempts,proxy_iterations=example.args.proxy_iterations,
            finite_joint_rows=len(scene.joint_spec.owners),full_surface_feature_policy=full_surface,
            feedback_maximum_absolute_component=float(feedback.abs().max()),geometry_query_copy_preserves_source_and_parent=True,
            model_view_refresh_preserves_accepted_history_and_steps=True,effective_inertia_refreshes=runtime.model_view_refreshes,
            invalid_view_update_preserves_live_scene=True,
            parent_inertial_arrays_unchanged=True,external_backend={'site_packages':str(backend),'reference_overrides':str(overrides),'mujoco':version('mujoco'),'mujoco-warp':version('mujoco-warp')},
            scope='One original coupled frame with the shared648 network and native MuJoCo owner, plus explicit inertial refresh. Zero full VBD calls. Not admitted training, contact-quality, all51, long rollout or realtime acceptance.')
    except Exception:result.update(status='NATIVE_PROXY_SHARED_MODEL_CHECK_FAILED',failure=traceback.format_exc())
    result.update(seconds=time.monotonic()-began,source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        [Path(__file__),ROOT/'src/wp_vbd/coupled_proxy.py',ROOT/'src/wp_vbd/mixed_contact_scene.py',ROOT/'src/wp_vbd/mixed_contact_runtime.py',ROOT/'src/wp_vbd/official.py']})
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='checkpoint_model_configuration'},indent=2),flush=True)
    if result['failure']:raise SystemExit(1)


if __name__=='__main__':main()

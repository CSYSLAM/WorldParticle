"""Accepted rod/contact memory, native rollback, parameters and true backward."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import joint_history as memory
    from wp_vbd.mixed_experiment import loss
    from wp_vbd.reference_tape import read_tape
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    example, solvers, _ = make_example('cable.example_cable_initial_rest_pose', reference=False, preserve_defaults=True)
    builder = newton.ModelBuilder(gravity=(0., 0., -9.8))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    cfg = builder.default_shape_cfg.copy(); cfg.ke = 1000.; cfg.kd = .1; cfg.mu = .8
    rod = newton.Rod.create_straight(start=wp.vec3(0., 0., .014), direction=wp.vec3(1., 0., 0.),
                                   length=.2, segment_count=4, radius=.015)
    bodies, _ = builder.add_rod(rod=rod, cfg=cfg, stretch_stiffness=1000., bend_stiffness=10., bend_damping=.1, body_frame_origin='start')
    builder.body_mass[bodies[0]] = 0.; builder.body_inertia[bodies[0]] = wp.mat33(0.)
    builder.add_ground_plane(); builder.color(); model = builder.finalize()
    model.vbd.dahl_eps_max.fill_(.02); model.vbd.dahl_tau.fill_(.1)
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in lifecycle/backward probes')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    checkpoint = ROOT/'checkpoints/shared_surface_joint_v39/shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    network = MixedSolver(stored['config']['model']).eval(); network.load_state_dict(stored['model'])
    names = ('body_q', 'body_qd')
    def snap(native): return {name:getattr(native,name).numpy().copy() for name in names}
    def native_from(value, asset=model):
        native = asset.state()
        for name in names: getattr(native,name).assign(value[name])
        return native
    def runtime(native, asset=model, history=None, steps=0, dt=.001):
        scene = export_model(asset, solvers[0][1], 'research.rod_contact_lifecycle', newton, dt, 'cpu')
        solver = RodContactExampleSolver(network, scene, native, dt, wp, newton, asset)
        if history is not None: solver.history = {key:value.clone() for key,value in history.items()}
        solver.steps = steps; return solver
    original_commit = memory.commit_dahl; commits = 0
    def count_commit(*arguments, **kwargs):
        nonlocal commits
        commits += 1; return original_commit(*arguments, **kwargs)
    memory.commit_dahl = count_commit
    def advance(solver, current, count):
        output = solver.source_model.state()
        for _ in range(count):
            current.clear_forces(); force = wp.to_torch(current.body_f); force[-1, 0] = .01; force[-1, 3] = .001
            previous = commits; solver.step(current, output, None, None, solver.dt)
            assert commits == previous+1, 'Dahl must evaluate once per accepted physical step'
            current, output = output, current
        return current
    initial = snap(model.state()); solver = runtime(native_from(initial))
    current = advance(solver, native_from(initial), 4); saved = snap(current)
    history = {key:value.clone() for key,value in solver.history.items()}
    current = advance(solver, current, 4); expected = snap(current); final_history = {key:value.clone() for key,value in solver.history.items()}
    resumed = runtime(native_from(saved), history=history, steps=4)
    other = advance(resumed, native_from(saved), 4)
    assert all(np.array_equal(expected[key],snap(other)[key]) for key in names)
    assert all(torch.equal(value,resumed.history[key]) for key,value in final_history.items())
    assert float(resumed.history['rod_stress'].abs().max()) > 0
    output = model.state(); rejected = []
    def rejection(name, change, reset, expected_queries, error_type):
        incoming = snap(other); before = snap(output); hist = {key:value.clone() for key,value in resumed.history.items()}
        step = resumed.steps; queries = resumed.oracle.queries; previous = commits
        change()
        try: resumed.step(other,output,None,None,resumed.dt)
        except error_type: pass
        else: raise AssertionError(name+' was accepted')
        reset()
        assert all(np.array_equal(incoming[key],snap(other)[key]) for key in names)
        assert all(np.array_equal(before[key],snap(output)[key]) for key in names)
        assert resumed.steps == step and resumed.oracle.queries == queries+expected_queries and commits == previous
        assert all(torch.equal(value,resumed.history[key]) for key,value in hist.items())
        rejected.append(name)
    frame = wp.to_torch(model.joint_X_p).clone()
    rejection('changed_frame_before_query',lambda:wp.to_torch(model.joint_X_p).__setitem__((1,0),frame[1,0]+.01),lambda:wp.to_torch(model.joint_X_p).copy_(frame),0,ValueError)
    old_history = resumed.history['rod_stress'].clone()
    rejection('missing_material_history_before_query',lambda:resumed.history.pop('rod_stress'),lambda:resumed.history.__setitem__('rod_stress',old_history),0,ValueError)
    force = wp.to_torch(other.body_f).clone()
    rejection('excessive_force_after_query',lambda:wp.to_torch(other.body_f).__setitem__((3,0),1e8),lambda:wp.to_torch(other.body_f).copy_(force),1,RuntimeError)
    changes = {}; stiffness = model.joint_target_ke.numpy().copy(); damping = model.joint_target_kd.numpy().copy(); friction = model.shape_material_mu.numpy().copy()
    for parameter in ('stiffness','damping','friction'):
        if parameter == 'stiffness': model.joint_target_ke.assign(stiffness*.1)
        if parameter == 'damping': model.joint_target_kd.assign(damping*0)
        if parameter == 'friction': model.shape_material_mu.assign(friction*0)
        variant = runtime(native_from(initial)); changed = snap(advance(variant,native_from(initial),8))
        changes[parameter] = {key:float(np.abs(changed[key]-expected[key]).max()) for key in names}
        assert any(value > 0 for value in changes[parameter].values()), parameter
        model.joint_target_ke.assign(stiffness); model.joint_target_kd.assign(damping); model.shape_material_mu.assign(friction)
    memory.commit_dahl = original_commit
    # Actual two-step loss on the complete authored 120-body asset, without
    # teacher-forcing the second prediction. References supply only targets.
    native = example.state_0; actual = runtime(native, example.model, dt=example.sim_dt)
    current = actual.read(native)
    for name,value in network.named_parameters(): value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    network.zero_grad(set_to_none=True); objective = current.x.new_zeros(())
    records = iter(read_tape(ROOT/'.local/rod_shape_contact_v40/reference_cpu/cable.example_cable_initial_rest_pose'))
    for _ in range(2):
        data, _ = next(records)
        actual.scene.candidates = actual.oracle.query(current); actual.scene.geometry_oracle = actual.oracle
        current, diagnostic = network(actual.scene,current,example.sim_dt)
        assert bool(diagnostic['accepted'].all())
        target_native = example.model.state(); target_native.body_q.assign(data['output__body_q']); target_native.body_qd.assign(data['output__body_qd'])
        target = actual.read(target_native)
        objective = objective+loss(actual.scene,current,target)/2
    objective.backward()
    gradient = torch.cat([value.grad.flatten() for value in network.parameters() if value.requires_grad and value.grad is not None]).double()
    assert bool(torch.isfinite(gradient).all()) and float(gradient.norm()) > 0
    result = {'status':'PASS','device':'cpu','four_plus_four_native_state_history_restart_bitexact':True,
              'accepted_steps_commit_Dahl_once':True,'rejections_preserve_native_state_history_steps_and_Dahl':rejected,
              'nonzero_committed_Dahl_stress':float(final_history['rod_stress'].abs().max()),
              'native_parameter_response_field_differences':changes,
              'authored_120_body_two_step_loss':float(objective.detach()),'shared_head_gradient_norm':float(gradient.norm()),
              'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'full_vbd_prediction_calls':0,'offline_teacher_loss_target_reads':1,'new_optimizer_updates':0,'new_training_admissions':0,
              'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope':'CPU nonzero-COM/prescribed-root/Dahl fixture, native lifecycle/parameters, and actual full-asset two-step backward. No selected rod/contact training, full task, cached collision or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()

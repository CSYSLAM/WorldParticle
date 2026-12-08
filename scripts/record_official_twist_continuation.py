"""Offline VBD from the authored rest state or an audited twist continuation.

Only initial dynamic buffers and the numerical controller phase are restored.
The asset, constitutive parameters and authored controller are reused.
Explicit numerical overrides can produce more converged training labels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--recording',type=Path)
    p.add_argument('--state',type=Path)
    p.add_argument('--authored-start', action='store_true', help='Independently integrate the original rest state')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=120)
    p.add_argument('--iterations',type=int,help='Override VBD iterations for offline training labels')
    p.add_argument('--self-contact-query-gap', type=float,
                   help='Increase the detection margin without changing the contact interaction distance')
    p.add_argument('--self-contact-refresh-period', type=int,
                   help='Refresh offline self-contact witnesses after this many VBD iterations')
    p.add_argument('--self-contact-topological-filter-rings', type=int, choices=(1, 2),
                   help='Use a smaller offline self-contact exclusion neighborhood')
    p.add_argument('--native-step-refinement', type=int, choices=(1, 2, 4), default=1,
                   help='Subdivide the original native step for offline reference recording')
    p.add_argument('--initial-rate-from-display', action='store_true',
                   help='Diagnose an own-state continuation with mobile velocity measured from its last accepted display interval')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if a.frames<1:p.error('Positive continuation length required')
    if a.iterations is not None and a.iterations<1:p.error('Positive VBD iteration count required')
    if a.self_contact_query_gap is not None and not 0. <= a.self_contact_query_gap < float('inf'):
        p.error('Finite nonnegative self-contact query gap required')
    if a.self_contact_refresh_period is not None and a.self_contact_refresh_period < 1:
        p.error('Positive contact refresh period required')
    if bool(a.recording) != bool(a.state) or bool(a.recording) == a.authored_start:
        p.error('Use --authored-start or provide both --recording and --state')
    if a.initial_rate_from_display and a.authored_start:
        p.error('Measured display velocity requires an accepted recording and frame')
    report=a.output.with_suffix('.json')
    if a.output.exists() or report.exists():raise FileExistsError('Keep reference evidence immutable')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.official import make_example,solver_configuration_record
    from audit_cloth_twist import crossings
    torch.set_num_threads(1);wp.init();wp.set_device(a.device)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    demo = 'cloth.example_cloth_twist'
    initial_seconds = phase_adjustment = 0.
    source = {}
    saved = None
    if not a.authored_start:
        parent_path = a.recording/'recording.json'
        parent = json.loads(parent_path.read_text())
        saved = torch.load(a.state,map_location='cpu',weights_only=True)
        if parent['demo'] != demo:
            raise ValueError('A Cloth Twist owned state is required')
        if not parent.get('all_model_tensor_values_unchanged') or parent['teacher_trajectory_reads'] or any(parent['full_vbd_prediction_calls'].values()):
            raise ValueError('Unchanged independent model source required')
        if saved['checkpoint_sha256'] != parent['checkpoint_sha256'] or saved['module_sha256'] != parent['module_sha256']:
            raise ValueError('State and parent provenance differ')
        if digest(a.recording/'static.npz') != saved['static_sha256']:
            raise ValueError('Static source changed')
        first = saved['frames']
        tape = np.load(a.recording/'particle_position.npy', mmap_mode='r')
        if first > parent['frames'] or not np.array_equal(tape[first], saved['native']['0_particle_q'].numpy()):
            raise ValueError('Owned dynamic buffer differs from accepted recording')
        initial_seconds = first * saved['frame_dt']
        source = dict(parent_model_recording_sha256=digest(parent_path),
                      parent_checkpoint_sha256=parent['checkpoint_sha256'], initial_owned_state_sha256=digest(a.state))
    dynamic={'x','q','v','omega','input_pin_x','input_joint_target','input_joint_target_rate','input_joint_effort',
        'input_force','input_torque','history__pin_x_prev','history__pin_initialized','history__joint_angle_prev'}
    with np.load(a.template) as archive:
        meta=json.loads(str(archive['metadata']))
        values={key:archive[key].copy() for key in archive.files if key not in dynamic and key!='metadata'}
    if meta['official_demo']!=demo or meta['reference_final_check']!='PASS' or meta['newton_sha']!=newton_revision():
        raise ValueError('Qualified pinned original template required')
    e,configurations,_=make_example(demo,reference=True,preserve_defaults=True,iterations=a.iterations,
        contact_capacity=meta.get('reference_contact_capacity_overrides'))
    if len(configurations)!=1 or solver_configuration_record(configurations[0][1])!=meta['solver_configuration']:
        raise ValueError('Original VBD configuration changed')
    preview = meta.get('preview_asset')
    if saved is not None and parent['preview_asset'] != preview:
        raise ValueError('Owned state and native template must describe the same mesh')
    if preview is not None:
        from wp_vbd.cloth_twist_preview import resize_example

        if resize_example(e, preview['resolution'], wp, newton) != preview:
            raise ValueError('Native preview geometry changed')
    particles = len(values['source__particle_q'])
    iterations = meta['solver_configuration']['iterations'] if a.iterations is None else a.iterations
    numerical_changes = {}
    if a.self_contact_query_gap is not None:
        numerical_changes['particle_self_contact_gap'] = a.self_contact_query_gap
    if a.self_contact_refresh_period is not None:
        numerical_changes['self_contact_refresh_period'] = a.self_contact_refresh_period
    if a.self_contact_topological_filter_rings is not None:
        numerical_changes['particle_topological_contact_filter_threshold'] = a.self_contact_topological_filter_rings
    if numerical_changes or preview is not None:
        options = dict(configurations[0][1], iterations=iterations, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        if a.self_contact_query_gap is not None:
            options['particle_self_contact_gap'] = a.self_contact_query_gap
        if a.self_contact_refresh_period is not None:
            slot = newton.solvers.SolverBase.CollisionSlot.SOFT_SELF_CONTACT
            frequency = newton.solvers.SolverBase.CollisionFrequencyType.ITERATIONS
            options['collision_frequency_type'] = {**(options['collision_frequency_type'] or {}), slot: frequency}
            options['collision_frequency'] = {**(options['collision_frequency'] or {}),
                                              slot: a.self_contact_refresh_period}
        if a.self_contact_topological_filter_rings is not None:
            options['particle_topological_contact_filter_threshold'] = a.self_contact_topological_filter_rings
        e.solver = newton.solvers.SolverVBD(e.model, **options)
    if a.initial_rate_from_display:
        numerical_changes['initial_mobile_velocity'] = 'accepted_display_secant'
    if e.solver.iterations != iterations:
        raise ValueError('VBD iteration budget differs from the recorded configuration')
    if e.model.particle_count != particles or e.model.body_count or e.model.joint_count:
        raise ValueError('The recorded particle-only asset is required')
    source_dt = e.sim_dt
    if a.native_step_refinement != 1:
        e.sim_substeps *= a.native_step_refinement
        e.sim_dt /= a.native_step_refinement
        numerical_changes['native_step_refinement'] = a.native_step_refinement
    if preview is None and source_dt != meta.get('template_reference_dt', meta['dt']):
        raise ValueError('The original native clock differs from the template')
    if saved is not None:
        with np.load(a.recording / 'static.npz', allow_pickle=False) as static:
            if (not np.array_equal(static['rest'], values['source__particle_q'])
                    or not np.array_equal(static['faces'], values['triangles'])):
                raise ValueError('The accepted recording has different rest geometry')
    for name,expected in meta['source_soft_material'].items():
        if getattr(e.model,name)!=expected:raise ValueError('Soft-contact material changed')
    if not np.array_equal(e.model.particle_q.numpy(),values['source__particle_q']):raise ValueError('Rest asset differs')
    for name,value in values.items():
        if name.startswith('source__'):
            field=getattr(e.model,name.removeprefix('source__'),None)
            if field is not None and not np.array_equal(field.numpy(),value):raise ValueError('Static source differs: '+name)
    if saved is not None:
        for index,native in enumerate((e.state_0,e.state_1)):
            for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                field=getattr(native,name,None);key=f'{index}_{name}'
                if field is not None and key in saved['native']:field.assign(saved['native'][key].numpy())
        if a.initial_rate_from_display:
            if first < 1:
                raise ValueError('Display velocity requires two consecutive source poses')
            movable = values['movable'][:e.model.particle_count]
            speed = (tape[first].astype(np.float64) - tape[first - 1]) / saved['frame_dt']
            for native in (e.state_0, e.state_1):
                rate = native.particle_qd.numpy()
                rate[movable] = speed[movable]
                native.particle_qd.assign(rate)
        e.sim_time=saved['sim_time']
        # Continue the same authored pin phase at the native interval.
        phase_adjustment=e.sim_dt-saved['physical_dt']
        wp.to_torch(e.t).copy_(saved['controller_time'].to(a.device));wp.to_torch(e.t).add_(phase_adjustment)
    count,depth=crossings(e.state_0.particle_q.numpy().astype(float),values['triangles'])
    if count or depth:raise ValueError('A nonintersecting native initial state is required')
    pins=np.where(~values['movable'][:particles])[0]
    steps=a.frames*e.sim_substeps;n=len(values['rest_x'])
    x=np.empty((steps+1,n,3),dtype=np.float64);v=np.empty_like(x);commands=np.empty((steps,len(pins),3),dtype=np.float64)
    def snapshot(index,state):
        x[index]=values['rest_x'];x[index,:particles]=state.particle_q.numpy()
        v[index]=0.;v[index,:particles]=state.particle_qd.numpy()
    snapshot(0,e.state_0);original=e.solver.step;calls=0
    def record(state_in,state_out,control,contacts,dt):
        nonlocal calls
        if dt!=e.sim_dt or calls>=steps:raise ValueError('Native clock changed')
        before=state_in.particle_q.numpy();commands[calls]=before[pins]
        movable=values['movable'][:particles]
        if not np.array_equal(before[movable],x[calls,:particles][movable]):raise ValueError('Controller changed dynamic material')
        if np.any(state_in.particle_f.numpy()):raise ValueError('Unexpected external material force')
        original(state_in,state_out,control,contacts,dt);calls+=1;snapshot(calls,state_out)
    e.solver.step=record;began=time.perf_counter()
    for frame in range(a.frames):
        e.step()
        if (frame+1)%30==0:print(json.dumps({'frames':frame+1,'native_steps':calls}),flush=True)
    wp.synchronize();e.test_final()
    if calls!=steps or not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('Invalid Native continuation')
    # Full-shaped constant arrays preserve the established reference schema;
    # compressed storage remains small and readers can compact constants.
    zero=np.zeros((n,3),dtype=np.float64)
    values.update(x=x,v=v,q=np.broadcast_to(values['rest_q'],(steps+1,n,4)),omega=np.broadcast_to(zero,(steps+1,n,3)),
        history__pin_x_prev=x[:,pins].copy(),history__pin_initialized=np.ones(steps+1,dtype=bool),
        history__joint_angle_prev=np.zeros((steps+1,0)),input_pin_x=commands,
        input_joint_target=np.zeros((steps,0,6)),input_joint_target_rate=np.zeros((steps,0,6)),input_joint_effort=np.zeros((steps,0,6)),
        input_force=np.broadcast_to(zero,(steps,n,3)),input_torque=np.broadcast_to(zero,(steps,n,3)))
    trace=meta.pop('source_trace_manifest_sha256',None)
    meta.update(teacher_frames=a.frames,teacher_substeps=steps,reference_final_check='PASS',
        dt=e.sim_dt, template_reference_dt=source_dt,
        original_rest_start_trajectory=a.authored_start,own_state_continuation=not a.authored_start,
        initial_physical_time_seconds=initial_seconds,
        initial_controller_phase_adjustment_seconds=phase_adjustment,template_reference_sha256=digest(a.template),
        template_source_trace_manifest_sha256=trace, **source,
        collector_sha256=digest(Path(__file__)), actual_vbd_iterations=iterations,
        reference_numerical_changes=numerical_changes,
        teacher_target='VBD with unchanged authored asset, material and controller. Offline labels only.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**values,metadata=np.asarray(json.dumps(meta)))
    result=dict(status='PASS',path=str(a.output.resolve()),sha256=digest(a.output),frames=a.frames,native_steps=calls,
        physical_seconds=steps*e.sim_dt,source_initial_seconds=initial_seconds,initial_crossings=count,
        original_authored_final_check='PASS',collector_seconds=time.perf_counter()-began,template_static_unchanged=True,
        original_rest_start_trajectory=a.authored_start,actual_vbd_iterations=iterations,
        reference_numerical_changes=numerical_changes,
        template_vbd_iterations=meta['solver_configuration']['iterations'],inference_fallback_calls=0)
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

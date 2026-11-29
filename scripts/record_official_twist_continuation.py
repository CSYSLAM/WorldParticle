"""Pure original VBD continuation from an audited model-owned twist state.

Only initial dynamic buffers and the numerical controller phase are restored.
The asset, constitutive parameters, original 600-Hz step and VBD budget stay
unchanged. This generates offline labels, never an inference fallback.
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
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=120)
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if a.frames<1:p.error('Positive continuation length required')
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
    parent=json.loads((a.recording/'recording.json').read_text())
    saved=torch.load(a.state,map_location='cpu',weights_only=True)
    if parent['demo']!='cloth.example_cloth_twist' or parent['preview_asset'] is not None:
        raise ValueError('Original-asset owned state required')
    if not parent.get('all_model_tensor_values_unchanged') or parent['teacher_trajectory_reads'] or any(parent['full_vbd_prediction_calls'].values()):
        raise ValueError('Unchanged independent model source required')
    if saved['checkpoint_sha256']!=parent['checkpoint_sha256'] or saved['module_sha256']!=parent['module_sha256']:
        raise ValueError('State and parent provenance differ')
    if digest(a.recording/'static.npz')!=saved['static_sha256']:raise ValueError('Static source changed')
    first=saved['frames']
    tape=np.load(a.recording/'particle_position.npy',mmap_mode='r')
    if first>parent['frames'] or not np.array_equal(tape[first],saved['native']['0_particle_q'].numpy()):
        raise ValueError('Owned dynamic buffer differs from accepted recording')
    dynamic={'x','q','v','omega','input_pin_x','input_joint_target','input_joint_target_rate','input_joint_effort',
        'input_force','input_torque','history__pin_x_prev','history__pin_initialized','history__joint_angle_prev'}
    with np.load(a.template) as archive:
        meta=json.loads(str(archive['metadata']))
        values={key:archive[key].copy() for key in archive.files if key not in dynamic and key!='metadata'}
    if meta['official_demo']!=parent['demo'] or meta['reference_final_check']!='PASS' or meta['newton_sha']!=newton_revision():
        raise ValueError('Qualified pinned original template required')
    e,configurations,_=make_example(parent['demo'],reference=True,preserve_defaults=True,
        contact_capacity=meta.get('reference_contact_capacity_overrides'))
    if len(configurations)!=1 or solver_configuration_record(configurations[0][1])!=meta['solver_configuration']:
        raise ValueError('Original VBD configuration changed')
    if e.model.particle_count!=2500 or e.model.body_count or e.model.joint_count or e.sim_dt!=meta['dt']:
        raise ValueError('Original particle-only 600-Hz asset required')
    for name,expected in meta['source_soft_material'].items():
        if getattr(e.model,name)!=expected:raise ValueError('Soft-contact material changed')
    if not np.array_equal(e.model.particle_q.numpy(),values['source__particle_q']):raise ValueError('Rest asset differs')
    for name,value in values.items():
        if name.startswith('source__'):
            field=getattr(e.model,name.removeprefix('source__'),None)
            if field is not None and not np.array_equal(field.numpy(),value):raise ValueError('Static source differs: '+name)
    initial=saved['native']['0_particle_q'].numpy();count,depth=crossings(initial.astype(float),values['triangles'])
    if count or depth:raise ValueError('Continuation must start before a model self-crossing')
    for index,native in enumerate((e.state_0,e.state_1)):
        for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
            field=getattr(native,name,None);key=f'{index}_{name}'
            if field is not None and key in saved['native']:field.assign(saved['native'][key].numpy())
    e.sim_time=saved['sim_time']
    # Preserve last accepted pin phase and the source angular rate when
    # switching from the model's h to the smaller original Native h.
    phase_adjustment=e.sim_dt-saved['physical_dt']
    wp.to_torch(e.t).copy_(saved['controller_time'].to(a.device));wp.to_torch(e.t).add_(phase_adjustment)
    pins=np.where(~values['movable'][:2500])[0]
    steps=a.frames*e.sim_substeps;n=len(values['rest_x'])
    x=np.empty((steps+1,n,3),dtype=np.float64);v=np.empty_like(x);commands=np.empty((steps,len(pins),3),dtype=np.float64)
    def snapshot(index,state):
        x[index]=values['rest_x'];x[index,:2500]=state.particle_q.numpy()
        v[index]=0.;v[index,:2500]=state.particle_qd.numpy()
    snapshot(0,e.state_0);original=e.solver.step;calls=0
    def record(state_in,state_out,control,contacts,dt):
        nonlocal calls
        if dt!=meta['dt'] or calls>=steps:raise ValueError('Native clock changed')
        before=state_in.particle_q.numpy();commands[calls]=before[pins]
        movable=values['movable'][:2500]
        if not np.array_equal(before[movable],x[calls,:2500][movable]):raise ValueError('Controller changed dynamic material')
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
        original_rest_start_trajectory=False,own_state_continuation=True,initial_physical_time_seconds=first*saved['frame_dt'],
        initial_controller_phase_adjustment_seconds=phase_adjustment,template_reference_sha256=digest(a.template),
        template_source_trace_manifest_sha256=trace,parent_model_recording_sha256=digest(a.recording/'recording.json'),
        parent_checkpoint_sha256=parent['checkpoint_sha256'],initial_owned_state_sha256=digest(a.state),
        collector_sha256=digest(Path(__file__)),teacher_target='Pure original VBD continuation from a pre-crossing model-owned initial condition; unchanged asset/material/Native timestep/iteration count. Offline labels only.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**values,metadata=np.asarray(json.dumps(meta)))
    result=dict(status='PASS',path=str(a.output.resolve()),sha256=digest(a.output),frames=a.frames,native_steps=calls,
        physical_seconds=steps*e.sim_dt,source_initial_seconds=first*saved['frame_dt'],initial_crossings=count,
        original_authored_final_check='PASS',collector_seconds=time.perf_counter()-began,template_static_unchanged=True,
        original_rest_start_trajectory=False,inference_fallback_calls=0)
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

"""Qualified authored Franka substep data for offline learning/evaluation.

Rebuilding a dataset never constructs a dynamics solver. The standalone
inference entry does not import this module or read reference states.
"""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import math3d as so3
from .data import ROOT, State
from .franka_vbd_scene import DEFAULT_BLOCK_SIZE, build
from .surface_joint_scene import export_model, CONTRACT
from .surface_joint_data import restore_joint_source
from .surface_joint_runtime import SurfaceJointCollisionOracle
from .newton_source import newton_revision

SCHEMA='authored_franka_substep_reference_v310'
FIXED_BLOCK_BUILDER_SHA256='6e07b4057a39a9d5f569e7319341abf32cbb83f27e0ac7cab50ea8f8dd0c58a4'
SIZED_BLOCK_BUILDERS = {
    '02ddc06bbc89ac4a02105f5934786d2bc2459694048c84ecaa980f19dd497e5b',
    'a093e87f89c0febad37c2d99b07a382deadc1b1b89c2bea26b3a55bc11f2f545',
}


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def newton_version():
    return newton_revision()


def validate_builder(run, builder_sha):
    # The target-only graph changes neither the builder nor offline drive
    # targets. Rebuilding still verifies the recorded native model arrays.
    if builder_sha == digest(ROOT/'src/wp_vbd/franka_vbd_scene.py') or builder_sha in SIZED_BLOCK_BUILDERS:
        return
    # The fixed 50 mm build and the optional-size builder reconstruct the
    # same native asset. The archived static and derived arrays are still
    # checked after rebuilding.
    size=run['physical_parameters'].get('block_size_m') or DEFAULT_BLOCK_SIZE
    if builder_sha!=FIXED_BLOCK_BUILDER_SHA256 or tuple(size)!=DEFAULT_BLOCK_SIZE:
        raise ValueError('Requalify after authored builder changes')


def recorded_rigid_cloth_builder(run, newton):
    """Build a qualified box and fabric with its recorded native source parameters."""
    from .franka_rigid_cloth_scene import build as build_rigid_cloth

    recorded = run.get('prospective_case')
    if recorded is None:
        parameters = run['physical_parameters']

        def make(wp, newton, **options):
            return build_rigid_cloth(wp, newton, **options,
                                    payload_size=parameters.get('payload_size_m', (.05, .05, .05)),
                                    payload_density=parameters.get('payload_density_kg_m3', 400.),
                                    cloth_material=parameters.get('cloth_material'))

        return make
    seal = Path(recorded['path'])
    if digest(seal) != recorded['sha256']:
        raise ValueError('The native variant configuration changed')
    case = json.loads(seal.read_text())
    expected = {
        'payload_size_m': case['box_size_m'],
        'payload_density_kg_m3': case['box_density_kg_m3'],
        'cloth_material': case['cloth_material'],
        'friction_override': case['friction'],
    }
    if any(run['physical_parameters'].get(key) != value for key, value in expected.items()):
        raise ValueError('The native variant configuration and recording disagree')
    builder = newton.ModelBuilder
    add_box, add_grid = builder.add_shape_box, builder.add_cloth_grid

    def make(wp, newton, **options):
        counts = {'payloads': 0, 'panels': 0}

        def add_payload(self, *args, **kwargs):
            if kwargs.get('label') == 'rigid_payload':
                half = (size / 2. for size in expected['payload_size_m'])
                kwargs.update(zip(('hx', 'hy', 'hz'), half, strict=True))
                params = kwargs['cfg'].copy()
                params.density = expected['payload_density_kg_m3']
                kwargs['cfg'] = params
                counts['payloads'] += 1
            return add_box(self, *args, **kwargs)

        def add_panel(self, *args, **kwargs):
            if kwargs.get('label') == 'receiving_cloth':
                kwargs.update(expected['cloth_material'])
                counts['panels'] += 1
            return add_grid(self, *args, **kwargs)

        with patch.object(builder, 'add_shape_box', add_payload), patch.object(builder, 'add_cloth_grid', add_panel):
            example = build_rigid_cloth(wp, newton, **options)
        if counts != {'payloads': 1, 'panels': 1} or counts != recorded['scene_build_mutations']:
            raise ValueError('The variant must reconstruct one payload and one cloth panel')
        return example

    return make


def rebuild(run, source, wp, newton, device):
    p=run['physical_parameters'];material=p['tet_material']
    options = dict(device=device, initialize_controls=False, arm_drive_ke=p['arm_drive_ke'],
                   grasp_height=p.get('grasp_height',.21), grip_open=p['grip_open'], grip_closed=p['grip_closed'],
                   friction=p.get('friction_override'))
    if run['scene']=='research.franka_vbd_rigid_cloth':
        rigid_cloth_builder=recorded_rigid_cloth_builder(run, newton)
        e=rigid_cloth_builder(wp,newton,place_height=p['place_height_m'],**options)
    else:
        e=build(wp,newton,soft_asset=run['scene'].rsplit('_',1)[-1],material_mu=material[0],material_lambda=material[1],
                grasp_x=p['grasp_x'],grasp_yaw=p['grasp_yaw'],block_size=p.get('block_size_m'),**options)
    # Initial joint coordinates belong to the recorded authored asset.
    # Recompute FK before verifying the complete frozen native source.
    e.model.joint_q.assign(source['source__joint_q'])
    scratch=e.model.state();newton.eval_fk(e.model,e.model.joint_q,e.model.joint_qd,scratch)
    wp.copy(e.model.body_q,scratch.body_q);e.model.joint_target_q.assign(e.model.joint_q)
    roundoff=restore_joint_source(e.model,source)
    for name in ('joint_mimic_coeffs','joint_target_mode'):
        if not np.array_equal(getattr(e.model,name).numpy(),source['source__'+name]):
            raise ValueError('Franka authored constraint/drive changed: '+name)
    for name in ('soft_contact_ke','soft_contact_kd','soft_contact_mu'):
        if getattr(e.model,name)!=p[name]:raise ValueError('Franka contact material changed: '+name)
    scene=export_model(e.model,run['solver_configuration'],run['scene'],newton,run['physical_dt'],device)
    scene.current_device_static_roundoff=roundoff
    return e,scene


def model_policy(scene):
    scene.metadata.update(detection_motion_budget=.003,bounded_motion_forecast_target_only=True,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',separate_coarse_ray_step=True,
        articulation_material_motion_modes=True,soft_tangent_support_scale=8.,force_aware_material_anticipation=True)


def tensors(scene, archive, device, *, joint_position_offsets=None):
    raw=lambda key:torch.as_tensor(archive[key].copy(),device=device,dtype=torch.float64)
    p=raw('particle_position');pose=raw('body_pose');pv=raw('particle_velocity');bv=raw('body_velocity')
    count,n=p.shape[:2];b=pose.shape[1]
    x=scene.rest_x[None].expand(count,-1,-1).clone();q=scene.rest_q[None].expand(count,-1,-1).clone()
    v=torch.zeros_like(x);omega=torch.zeros_like(x)
    rotation=so3.normalize(pose[...,3:])
    x[:,:n]=p;x[:,n:n+b]=pose[...,:3]+so3.rotate(rotation,scene.body_com[n:n+b])
    q[:,n:n+b]=rotation;v[:,:n]=pv;v[:,n:n+b]=bv[...,:3];omega[:,n:n+b]=bv[...,3:]
    previous=raw('joint_position')
    if joint_position_offsets is not None:
        previous=previous[:,joint_position_offsets]
    coordinates=scene.joint_coordinates(State(x,q,v,omega),previous,jacobian=False)
    angle=torch.where(scene.joint_spec.angular_mode==1,coordinates.axis[...,3],0.)
    initialized=torch.ones(count,device=device,dtype=torch.bool);initialized[0]=False
    states={'x':x,'q':q,'v':v,'omega':omega,'history__pin_x_prev':x[:,scene.fixed_particle_ids].clone(),
            'history__pin_initialized':initialized,'history__joint_angle_prev':angle,
            'input_pin_x':x[:,scene.fixed_particle_ids].clone(),'input_force':torch.zeros_like(x),'input_torque':torch.zeros_like(x)}
    for key,raw_name,indices in [('input_joint_target','input_joint_target_raw',scene.joint_spec.target_index),
                                ('input_joint_target_rate','input_joint_rate_raw',scene.joint_spec.dof_index),
                                ('input_joint_effort','input_joint_effort_raw',scene.joint_spec.dof_index)]:
        a=raw(raw_name)
        if len(a)!=count-1:raise ValueError('One actual input is required for every physical transition')
        value=a[:,indices.clamp_min(0)]*(indices>=0)
        # Terminal held input is storage padding, never a supervised transition.
        states[key]=torch.cat((value,value[-1:]),0)
    return states


def prepare(recording, review_path, output, wp, newton, device='cpu'):
    recording=Path(recording);review_path=Path(review_path);output=Path(output)
    qualification=output.with_suffix('.qualification.json')
    if output.exists() or qualification.exists():raise FileExistsError(output)
    run=json.loads((recording/'run.json').read_text())
    review_document=json.loads(review_path.read_text())
    release_screen=review_document.get('status')=='QUALIFIED_HOLD_RELEASE_TEACHER'
    review=review_document if release_screen else review_document['cases'][recording.name]
    if release_screen:
        if (review.get('recording')!=str(recording.resolve())
                or review.get('run_sha256')!=digest(recording/'run.json')
                or review.get('trajectory_sha256')!=digest(recording/'trajectory.npz')
                or run.get('teacher_release') is None):
            raise ValueError('Hold/release qualification does not match this exact recording')
    elif not review['automatic_task_and_mesh_screen_passed']:
        raise ValueError('A task/mesh-screened native reference is required')
    if run['mode']!='offline_vbd_reference':
        raise ValueError('A separately executed native VBD reference is required')
    if review.get('run_sha256')!=digest(recording/'run.json') or review.get('trajectory_sha256')!=digest(recording/'trajectory.npz'):
        raise ValueError('Run or trajectory changed after its reference screen')
    audit=run.get('native_substep_audit')
    if not audit or not audit['enabled'] or audit['steps']!=run['physical_substeps'] or audit['nonpositive_tet_steps']:
        raise ValueError('Every native physical step must be audited before data export')
    if run.get('recording_stride_substeps')!=1 or not run.get('source_static_sha256'):
        raise ValueError('Actual per-substep states, velocities, inputs and source assets required')
    if run['ideal_mimic_count']!=1 or audit['max_mimic_coordinate_error']>1e-5:
        raise ValueError('The original scalar finger mimic must be retained accurately')
    if digest(recording/'source_static.npz')!=run['source_static_sha256']:raise ValueError('Source archive changed')
    builder_sha=run['implementation_sha256']['src/wp_vbd/franka_vbd_scene.py']
    validate_builder(run,builder_sha)
    with np.load(recording/'source_static.npz',allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
    with np.load(recording/'trajectory.npz',allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files}
    length=len(archive['physical_time'])
    if length!=run['physical_substeps']+1 or not np.allclose(np.diff(archive['physical_time']),run['physical_dt'],rtol=0,atol=1e-12):
        raise ValueError('Complete constant-dt physical transitions required')
    if not np.array_equal(archive['input_joint_target_raw'],archive['joint_target'][1:]):
        raise ValueError('Recorded target causality changed')
    e,scene=rebuild(run,source,wp,newton,device)
    with torch.no_grad():states=tensors(scene,archive,device)
    if any(not bool(torch.isfinite(value).all()) for value in states.values()):raise ValueError('Nonfinite training state/input')
    angle=so3.log(so3.multiply(states['q'][1:],so3.conjugate(states['q'][:-1]))).norm(dim=-1)
    travel=(states['x'][1:]-states['x'][:-1]).norm(dim=-1)+scene.body_radius*angle
    maximum_travel=float(travel[:,scene.movable].max())
    # Coarse student windows inherit this same explicit detection/motion
    # envelope; the source timestep remains the original 1/600 s authored
    # schedule and is not altered to make the endpoint easier.
    if maximum_travel>.006:raise ValueError('Reference transition exceeds the declared model motion envelope')
    metadata={**scene.metadata,'training_schema':SCHEMA,'reference_final_check':'PASS',
              'source_run':run,'source_builder_sha256':builder_sha,'is_official_demo':False,
              'source_recording':str(recording.resolve()),'source_trajectory_sha256':digest(recording/'trajectory.npz'),
              'source_static_sha256':run['source_static_sha256'],'source_review_sha256':digest(review_path),
              'release_training_targets':release_screen,
              'external_force_and_torque':'zero; model gravity and recorded native drive inputs remain explicit',
              'terminal_input':'Repeated held terminal value; no target transition exists after the last state.'}
    values={**source,**{k:v.detach().cpu().numpy() for k,v in scene.values.items()},
            **{k:v.detach().cpu().numpy() for k,v in states.items()}}
    for prefix,obj in [('joint__',scene.joint_spec),('mimic__',scene.mimic_spec)]:
        for key,value in vars(obj).items():values[prefix+key]=value.detach().cpu().numpy()
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,metadata=json.dumps(metadata,allow_nan=False),**values)
    report={'status':'QUALIFIED_FRANKA_PHYSICAL_SUBSTEP_DATA','output_sha256':digest(output),
            'newton_sha':newton_version(),
            'physical_steps':length-1,'dt':run['physical_dt'],'maximum_reference_surface_travel_m':maximum_travel,
            'detection_motion_budget_m':.006,
            'complete_native_substep_audit':audit,'input_target_causality_verified':True,
            'source_static_verified':True,'original_mimic_retained':True,'training_admitted':True,
            'new_optimizer_updates':0,'release_training_targets':release_screen,
            'scope':'One authored native-VBD grasp with an explicit end-of-iteration mimic policy. Data eligibility is not evidence of a training update or model task success.'}
    qualification.write_text(json.dumps(report,indent=2)+'\n')
    return report


def load_reference(path,wp,newton,device='cpu',*,state_device=None):
    path=Path(path);proof=json.loads(path.with_suffix('.qualification.json').read_text())
    if proof['status']!='QUALIFIED_FRANKA_PHYSICAL_SUBSTEP_DATA' or proof['output_sha256']!=digest(path):
        raise ValueError('Exact qualified authored data required')
    if proof.get('newton_sha')!=newton_version():raise ValueError('Qualified Newton version changed')
    with np.load(path,allow_pickle=False) as z:
        metadata=json.loads(str(z['metadata']));values={k:z[k].copy() for k in z.files if k!='metadata'}
    if metadata['training_schema']!=SCHEMA or metadata['contract']!=CONTRACT:raise ValueError('Franka data schema changed')
    validate_builder(metadata['source_run'],metadata['source_builder_sha256'])
    e,scene=rebuild(metadata['source_run'],values,wp,newton,device)
    for key,value in scene.values.items():
        saved=torch.as_tensor(values[key],device=device,dtype=value.dtype)
        same=torch.allclose(value,saved,atol=1e-12,rtol=1e-12) if value.is_floating_point() else torch.equal(value,saved)
        if not same:raise ValueError('Derived authored asset changed: '+key)
    for prefix,obj in [('joint__',scene.joint_spec),('mimic__',scene.mimic_spec)]:
        for key,value in vars(obj).items():
            saved=torch.as_tensor(values[prefix+key],device=device,dtype=value.dtype)
            same=torch.allclose(value,saved,atol=1e-12,rtol=1e-12) if value.is_floating_point() else torch.equal(value,saved)
            if not same:raise ValueError('Authored constraint changed: '+prefix+key)
    scene.metadata.update(metadata);model_policy(scene)
    scene.geometry_oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    keys=('x','q','v','omega','history__pin_x_prev','history__pin_initialized','history__joint_angle_prev',
          'input_pin_x','input_force','input_torque','input_joint_target','input_joint_target_rate','input_joint_effort')
    states={key:torch.as_tensor(values[key],device=state_device or device) for key in keys}
    return scene,states

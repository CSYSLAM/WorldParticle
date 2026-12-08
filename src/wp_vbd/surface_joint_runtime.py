"""Native weighted surface/joint state, controls and atomic history ownership."""
import torch

from .general_joint_export import export_spec, read_controls
from .mixed_contact_runtime import MixedCollisionOracle, MixedContactExampleSolver
from .static_topology import tensor_versions
from .surface_joint_collision import SurfaceJointContacts
from .surface_joint_scene import CONTRACT
from .surface_joint_system import validate_history


class SurfaceJointCollisionOracle(MixedCollisionOracle):
    def __init__(self, model, scene, wp, newton, *, motion_budget=None, soft_contact_max=None, soft_only=False,
                 soft_contact_body_ids=None):
        self.newton = newton
        super().__init__(model, scene, wp, newton, full_surface=True, soft_contact_max=soft_contact_max,
                         soft_only=soft_only, soft_contact_body_ids=soft_contact_body_ids,
                         motion_budget=scene.metadata.get('detection_motion_budget') if motion_budget is None else motion_budget)

    def with_motion_budget(self, motion_budget):
        return type(self)(self.source_model, self.scene, self.wp, self.newton, motion_budget=motion_budget)

    def snapshot(self, state):
        snapshot = SurfaceJointContacts.snapshot(self.query_model, self.contacts, self.wp, self.newton)
        if self.scene.metadata.get('surface_witness_cpu_kernel', False):
            snapshot.soft.ports.fused_surface_points_cpu = True
        if self.scene.metadata.get('surface_witness_gpu_kernel', False):
            snapshot.soft.ports.fused_surface_points_gpu = True
        if self.soft_only and snapshot.soft.mesh_force_filter is not None:
            snapshot.soft.mesh_force_filter.cache_query_pose(state, self.scene.body_com, self.query_state)
        return snapshot


class SurfaceJointExampleSolver(MixedContactExampleSolver):
    def __init__(self, network, scene, dt, wp, newton, source_model, initial_native, *, learned=True):
        self.native_roundoff_projection_count=0
        self.maximum_native_position_correction=0.
        if scene.metadata.get('contract') != CONTRACT:
            raise ValueError('A complete surface/finite-joint scene is required')
        super().__init__(network, scene, dt, wp, newton, source_model, learned=learned, oracle_type=SurfaceJointCollisionOracle)
        self.newton = newton
        spec = scene.joint_spec; initial = self.read(initial_native)
        value = scene.joint_coordinates(initial, spec.coordinate_offset[None, :, 3]).axis[..., 3]
        self.history['joint_angle_prev'] = torch.where(spec.angular_mode == 1, value, 0.).detach().clone()
        if scene.metadata.get('surface_tangent_memory',False):
            from .surface_tangent_memory import initial_history
            self.history.update(initial_history(initial,scene.metadata['surface_tangent_history_capacity']))
        from . import prescribed_motion as prescribed
        if prescribed.enabled(scene):self.history.update(prescribed.initialize(scene,initial))
        names = ('body_q', 'shape_margin', 'shape_collision_radius', 'shape_flags', 'edge_rest_angle',
                 'edge_rest_length', 'joint_type', 'joint_parent', 'joint_child', 'joint_X_p', 'joint_X_c',
                 'joint_axis', 'joint_dof_dim', 'joint_q', 'joint_q_start', 'joint_qd_start', 'joint_target_q_start',
                 'joint_mimic_joint', 'joint_mimic_coeffs', 'joint_enabled', 'joint_target_ke', 'joint_target_kd',
                 'joint_target_mode', 'joint_limit_lower', 'joint_limit_upper', 'joint_limit_ke', 'joint_limit_kd')
        for name in names:
            array = getattr(source_model, name, None)
            if array is not None: self.static_source[name] = wp.to_torch(array).clone()

    def read(self, native):
        resident = getattr(self, 'resident_state', None)
        keep_feasible = (resident is not None and resident.precision == 'resident_fp64'
                         and resident.native_owner is native and resident.state is not None)
        state=super().read(native)
        if self.scene.metadata.get('repair_native_mimic_roundoff',False):
            from .native_mimic_roundoff import project
            state,detail=project(self.scene,state,keep_feasible=keep_feasible)
            if detail is not None:
                self.native_roundoff_projection_count+=1
                self.maximum_native_position_correction=max(self.maximum_native_position_correction,detail['maximum_position_correction'])
                self.last_native_roundoff_projection=detail
        return state

    def validate_start(self, start):
        validate_history(self.scene, start)

    def enable_compact_collision(self, *motion_budgets):
        if not all(0. < budget < self.oracle.motion_budget for budget in motion_budgets):
            raise ValueError('Compact detection envelopes must be below the primary envelope')
        self.compact_oracles = tuple(
            self.oracle.with_motion_budget(budget) for budget in sorted(set(motion_budgets)))

    def refresh_control(self, control):
        model = self.source_model; scene = self.scene
        if self.network.config.get('resident_static_structure',False):
            spec=scene.joint_spec
        else:
            spec = export_spec(model, scene.metadata['solver_configuration'], self.newton, str(scene.device), allow_mimic=True)
            spec.owners = spec.owners+scene.metadata['particle_count']
            for key in ('owners', 'source_joint_ids', 'frames', 'angular_mode', 'linear_axes', 'angular_axes',
                        'coordinate_offset', 'rest_parent', 'rest_child', 'dof_index', 'target_index'):
                if not torch.equal(getattr(spec, key), getattr(scene.joint_spec, key)):
                    raise ValueError('Mixed joint coordinates changed; rebuild scene/history: '+key)
        if control is None: control = model.control(clone_variables=False)
        values = read_controls(spec, control)
        effort = (self.wp.to_torch(control.joint_f) if control.joint_f is not None else
                  scene.rest_x.new_empty(0))
        version = tensor_versions((spec.dof_index,))
        signature = (version, len(effort), effort.device) if version is not None else None
        cached = getattr(self, '_effort_owner_mask', None)
        if signature is not None and cached is not None and cached[0] == signature:
            used = cached[2]
        else:
            used = torch.zeros(len(effort), device=effort.device, dtype=torch.bool)
            index = spec.dof_index[spec.dof_index >= 0]
            if len(index): used[index.to(used.device)] = True
            if signature is not None:
                self._effort_owner_mask = (signature, spec.dof_index, used)
        finite = torch.stack([torch.isfinite(value).all() for value in values]).all()
        finite, unmapped = torch.stack((finite, ((effort != 0) & ~used).any())).tolist()
        if not finite:
            raise ValueError('Nonfinite mixed joint controls')
        if unmapped:
            raise ValueError('Unmapped FREE/BALL generalized effort requires its own force adapter')
        scene.joint_spec = spec; scene.joint_controls = values

"""Native particle/body I/O and independent geometry-only mixed queries."""
import copy
import math

import torch
from newton.solvers import SolverBase

from . import math3d as so3
from .data import State
from .mixed_collision import MixedContacts
from .mixed_contact_system import validate_history, imposed_path_feasible
from .native_array import native_tensor
from .rigid_collision import replay_collision, supports_collision_replay
from .coupled_history import CoupledStepTransaction


class MixedStepRejected(RuntimeError):
    """A finite physical interval whose checked proposal was rejected."""


class MixedCollisionOracle:
    def __init__(self, model, scene, wp, newton, *, motion_budget=None, full_surface=False, soft_contact_max=None,
                 soft_only=False, soft_contact_body_ids=None):
        self.wp = wp; self.scene = scene; self.source_model = model
        self.soft_only = soft_only
        self.motion_budget = .05 * scene.length if motion_budget is None else float(motion_budget)
        if not torch.isfinite(torch.tensor(self.motion_budget)) or self.motion_budget <= 0:
            raise ValueError('Finite positive detection motion budget required')
        self.query_model = copy.copy(model)
        # ModelView stores overrides in a dictionary. A shallow view copy
        # otherwise changes the source view when query padding is assigned.
        for name in ('_overrides','_cache'):
            value=vars(model).get(name)
            if isinstance(value,dict):object.__setattr__(self.query_model,name,value.copy())
        padding = self.motion_budget / .85
        self.query_model.shape_gap = wp.array(model.shape_gap.numpy() + padding, dtype=wp.float32, device=model.device)
        if soft_contact_body_ids is not None:
            import numpy as np

            if not soft_only or not len(soft_contact_body_ids):
                raise ValueError('A local shape filter requires a particle-only query and explicit body IDs')
            owners = model.shape_body.numpy()
            keep = np.isin(owners, soft_contact_body_ids)
            flags = model.shape_flags.numpy().copy()
            mask = int(newton.ShapeFlags.COLLIDE_PARTICLES)
            flags[~keep] &= ~mask
            self.query_model.shape_flags = wp.array(flags, dtype=model.shape_flags.dtype, device=model.device)
        # Soft narrow-phase uses its scalar gap directly; unlike rigid pairs
        # it does not sum two shape gaps. Cover BOTH endpoints' travel.
        rigid_options = (dict(shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=model.device),
                              rigid_contact_max=1) if soft_only else
                         dict(rigid_contact_max=max(1024, model.rigid_contact_max or 0)))
        self.pipeline = newton.CollisionPipeline(
            self.query_model, deterministic=True, **rigid_options,
            soft_contact_max=soft_contact_max, soft_contact_gap=2*padding,
            enable_rigid_soft_full_surface_contact=full_surface, publish_capacity=False)
        self.contacts = self.pipeline.contacts(); self.query_state = self.query_model.state(); self.queries = 0
        self.capture_collision = False
        self.collision_graph = None

    def enable_collision_graph(self):
        self.capture_collision = supports_collision_replay(self.pipeline, self.query_model)

    def skip_empty_rigid_query(self):
        """Reuse the native surface query without dispatching an empty rigid solve."""
        pipeline = self.pipeline
        pairs = pipeline.shape_pairs_filtered
        if (not self.soft_only or not pipeline.device.is_cpu or pairs is None or len(pairs)
                or pipeline.requires_grad or pipeline._contact_matcher is not None
                or pipeline._speculative_enabled or len(pipeline._shape_unit_scale_sdf)):
            raise ValueError('Skipping empty rigid collision requires an explicit CPU soft-only pipeline')

        def empty_rigid_pairs(*args, **kwargs):
            return None

        # The pipeline still builds the native bounds, resets counters and
        # advances the generation before running all particle/edge/face queries.
        pipeline.broad_phase.launch = empty_rigid_pairs
        pipeline.narrow_phase.launch_custom_write = empty_rigid_pairs
        pipeline.narrow_phase.global_contact_reducer = None
        pipeline._contact_sorter = None

    def query(self, state):
        if len(state.x) != 1: raise ValueError('Mixed contact runtime requires batch_size=1')
        for name in ('soft_contact_ke', 'soft_contact_kd', 'soft_contact_mu'):
            setattr(self.query_model, name, getattr(self.source_model, name))
        scene = self.scene; n = scene.metadata['particle_count']; b = scene.metadata['body_count']
        if n: self.wp.to_torch(self.query_state.particle_q).copy_(state.x[0, :n].detach())
        if b:
            pose = self.wp.to_torch(self.query_state.body_q); q = state.q[0, n:n+b]
            pose[:, :3].copy_((state.x[0, n:n+b] - so3.rotate(q, scene.body_com[n:n+b])).detach())
            pose[:, 3:].copy_(q.detach())
        replay_collision(self); self.queries += 1
        return self.snapshot(state)

    def snapshot(self, state):
        from .contact_order import canonical_contacts
        return canonical_contacts(MixedContacts.snapshot(self.query_model, self.contacts, self.wp, state))

    def motion(self, start, trial):
        if getattr(self.scene,'compiled_response_kernels',False) and not torch.is_grad_enabled() and start.x.is_cuda:
            from .compiled_contact import evaluate as compiled
            return compiled(_motion_tensor,start.x,start.q,trial.x,trial.q,
                            self.scene.body_radius,self.scene.movable,self.motion_budget)
        angle=so3.log(so3.multiply(trial.q,so3.conjugate(start.q))).norm(dim=-1)
        travel=(trial.x-start.x).norm(dim=-1)+self.scene.body_radius*angle
        valid=torch.isfinite(travel).all(-1)&(travel[:,self.scene.movable]<=self.motion_budget).all(-1)
        return valid,travel


def _motion_tensor(start_x,start_q,trial_x,trial_q,radius,movable,budget):
    angle=so3.log(so3.multiply(trial_q,so3.conjugate(start_q))).norm(dim=-1)
    travel=(trial_x-start_x).norm(dim=-1)+radius*angle
    # Same predicate, without CUDA nonzero to discover the mask's length.
    valid=torch.isfinite(travel).all(-1)&((travel<=budget)|~movable[None]).all(-1)
    return valid,travel


class MixedContactExampleSolver(SolverBase):
    def __init__(self, network, scene, dt, wp, newton, source_model, *, learned=True, oracle_type=MixedCollisionOracle):
        super().__init__(source_model)
        self.network = network; self.scene = scene; self.dt = dt; self.wp = wp; self.learned = learned
        from .self_contact_repair import configure
        configure(scene,network.config)
        if network.config.get('residual_optimizer') and len(getattr(scene, 'tets', ())):
            # Accepted model states are published to native particle buffers.
            # Test that material admission survives this conversion.
            scene.certify_float32_tet_path = wp.to_torch(source_model.particle_q).dtype == torch.float32
        self.source_model = source_model; self.steps = 0; self.last_diagnostic = None; self.on_substep = None
        self.adaptive_stepper = None
        self.adaptive_requested_intervals=0
        self.adaptive_accepted_substeps=0
        self.adaptive_retries=0
        self.adaptive_recovery_counts={}
        self.adaptive_network_rounds=0
        self.adaptive_solver_attempts=0
        self.adaptive_recovery_attempts=0
        self.contact_subdivision_collision_reuses=0
        self.compact_envelope_escalations=0
        self.adaptive_min_accepted_dt=None
        self.adaptive_max_accepted_dt=None
        self.physical_time = 0.
        self.previous_dt = None
        self._adaptive_shell_transport_speed = None
        self.adaptive_control_callback = None
        self.oracle = oracle_type(source_model, scene, wp, newton)
        scene.geometry_oracle=self.oracle
        self.history = {'pin_x_prev': scene.rest_x[scene.fixed_particle_ids][None].clone(), 'pin_initialized': torch.zeros(1, device=scene.device, dtype=torch.bool)}
        import os
        residency=os.environ.get('WP_VBD_STATE_RESIDENCY')
        if residency not in (None,'native','native_compatible_quantization','resident_fp64'):
            raise ValueError('Unknown explicit state residency contract')
        resident=network.config.get('gpu_resident_state',False) if residency is None else residency!='native'
        network.config['gpu_resident_state']=bool(resident)
        self.resident_state=None
        if resident:
            from .gpu_state_runtime import GPUState
            precision=residency if residency not in (None,'native') else network.config.get('resident_state_precision','native_compatible_quantization')
            network.config['resident_state_precision']=precision
            self.resident_state=GPUState(scene,precision=precision)
        self._coupling_transaction=CoupledStepTransaction(scene.n)
        self._coupling_active=False;self._coupling_restarts_enabled=False;self.coupling_step_attempts=0
        names = ('particle_flags', 'particle_mass', 'particle_inv_mass', 'particle_radius', 'body_flags', 'body_mass', 'body_inv_mass', 'body_com', 'body_inertia', 'body_inv_inertia', 'shape_body', 'shape_type', 'shape_transform', 'shape_scale', 'shape_world', 'particle_world', 'body_world', 'tri_indices', 'tri_poses', 'tri_materials', 'tet_indices', 'tet_poses', 'tet_materials', 'edge_indices', 'edge_bending_properties')
        self.static_source = {name: native_tensor(wp, getattr(source_model, name)).clone() for name in names if getattr(source_model, name, None) is not None}

    def coupling_notify_iteration_restarts(self,enabled):
        self._coupling_restarts_enabled=bool(enabled)

    def coupling_notify_input_state_update(self,state,flags,*,iteration_restart=False,dt=0.):
        del state,flags
        if dt<=0:
            if iteration_restart:raise ValueError('A coupling restart needs a positive physical entry interval')
            if self.steps:raise NotImplementedError('Coupled reset after advancement needs an explicit restored material history')
            return
        transaction=self._coupling_transaction
        if iteration_restart:
            if not self._coupling_restarts_enabled:raise ValueError('Coupling restarts were not enabled by the caller')
            self.history,self.steps=transaction.restart(dt)
        elif not transaction.has_baseline or transaction.complete or transaction.phase=='aborted':
            transaction.begin(self.history,self.steps,dt)
        elif dt!=transaction.dt:raise ValueError('Coupling input changed the current physical entry interval')
        self._coupling_active=True

    def enable_proxy_feedback(self,proxy_mask,owned_response):
        if self._coupling_active:raise ValueError('Configure physical proxy ownership before the first coupling entry')
        self._coupling_transaction=CoupledStepTransaction(self.scene.n,proxy_mask=proxy_mask,owned_response=owned_response)
        self.scene.request_physical_load_packets=True

    def _proxy_output(self,mapping,output,begin,count,dt,*,particle=False):
        transaction=self._coupling_transaction
        if not self._coupling_active or dt!=transaction.dt:raise ValueError('Proxy readout must match the current physical entry')
        value=transaction.feedback()[0,begin:begin+count]
        index=native_tensor(self.wp,mapping).long();target=native_tensor(self.wp,output)
        if index.shape!=(count,) or bool(((index< -1)|(index>=len(target))).any()):raise ValueError('Native proxy mapping changed')
        selected=index>=0
        if bool((selected&~transaction.proxy_mask[begin:begin+count]).any()):raise ValueError('Native mapping names a non-proxy owner')
        if particle and bool(value[:,3:].any()):raise ValueError('A particle proxy cannot discard angular load')
        result=target.new_zeros(target.shape)
        values=value[:,:3] if particle else value
        if len(index[selected]):result.index_add_(0,index[selected],values[selected].to(result))
        target.copy_(result)

    def coupling_harvest_proxy_wrenches(self,body_local_to_proxy_global,out_body_f,*,body_qd_before,state,state_out,contacts,dt):
        del body_qd_before,state,state_out,contacts
        self._proxy_output(body_local_to_proxy_global,out_body_f,self.scene.metadata['particle_count'],self.scene.metadata['body_count'],dt)

    def coupling_harvest_proxy_particle_forces(self,particle_local_to_proxy_global,out_particle_f,*,particle_qd_before,state,state_out,contacts,dt):
        del particle_qd_before,state,state_out,contacts
        self._proxy_output(particle_local_to_proxy_global,out_particle_f,0,self.scene.metadata['particle_count'],dt,particle=True)

    def set_rigid_history_update(self, update):
        if not bool(update): raise ValueError('Retained contact caches require a separate contract')

    def refresh_control(self, control):
        if control is not None and getattr(control, 'joint_f', None) is not None and bool(self.wp.to_torch(control.joint_f).any()): raise ValueError('Free-joint generalized efforts require an explicit force adapter')

    def validate_start(self, start):
        validate_history(self.scene, start)

    def invalidate_resident_state(self):
        if self.resident_state is not None:self.resident_state.invalidate()
        self._accepted_material_transport = None

    def read(self, native):
        resident=getattr(self,'resident_state',None)
        if resident is not None:
            cached=resident.read(native,self.wp,self.history)
            if cached is not None:return cached
        scene = self.scene; n = scene.metadata['particle_count']; b = scene.metadata['body_count']
        x = scene.rest_x[None].clone(); q = scene.rest_q[None].clone()
        v = torch.zeros_like(x); omega = torch.zeros_like(x)
        if n:
            x[0, :n] = self.wp.to_torch(native.particle_q).double()
            v[0, :n] = self.wp.to_torch(native.particle_qd).double()
        valid_orientation = torch.ones((), device=scene.device, dtype=torch.bool)
        if b:
            pose = self.wp.to_torch(native.body_q).double(); rotation = so3.normalize(pose[:, 3:])
            valid_orientation = (pose[:, 3:].norm(dim=-1) > 1e-12).all()
            x[0, n:n+b] = pose[:, :3] + so3.rotate(rotation, scene.body_com[n:n+b]); q[0, n:n+b] = rotation
            velocity = self.wp.to_torch(native.body_qd).double(); v[0, n:n+b] = velocity[:, :3]; omega[0, n:n+b] = velocity[:, 3:]
        finite = torch.stack([torch.isfinite(value).all() for value in (x, q, v, omega)]).all()
        valid_orientation, finite = torch.stack((valid_orientation, finite)).tolist()
        if not valid_orientation: raise ValueError('Degenerate rigid orientation')
        if not finite: raise ValueError('Nonfinite native mixed state')
        return State(x, q, v, omega, self.history)

    @torch.no_grad()
    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        from .inference_policy import inference_settings
        with inference_settings(self.network.config):
            return self._step_with_execution_settings(state_in,state_out,control,contacts,dt,observables=observables)

    def _step_with_execution_settings(self,state_in,state_out,control,contacts,dt,*,observables=None):
        from .inference_policy import apply_scene
        apply_scene(self.scene,self.network.config)
        if self.adaptive_stepper is not None:
            return self._adaptive_step(state_in,state_out,control,dt,observables=observables)
        saved={}
        if self._coupling_active:
            self.coupling_step_attempts+=1
            for name in ('particle_q','particle_qd','body_q','body_qd'):
                value=getattr(state_out,name,None)
                if value is not None:saved[name]=native_tensor(self.wp,value).clone()
        try:return self._step_impl(state_in,state_out,control,contacts,dt,observables=observables)
        except Exception:
            if self._coupling_active:
                self.history,self.steps=self._coupling_transaction.abort()
                for name,value in saved.items():native_tensor(self.wp,getattr(state_out,name)).copy_(value)
            raise
        finally:
            policy=getattr(self,'query_budget_policy',None)
            if policy is not None:policy.finish_attempt()

    def validate_static_source(self,*,force=False):
        """Immutable-asset mode validates at explicit boundaries, not every substep."""
        resident=bool(self.network.config.get('resident_static_structure',False))
        if resident and getattr(self,'_static_source_checked',False) and not force:return
        for name,expected in self.static_source.items():
            if not torch.equal(native_tensor(self.wp,getattr(self.source_model,name)),expected):
                raise ValueError('Static source changed; rebuild scene: '+name)
        self._static_source_checked=True

    def enable_adaptive_steps(self, configuration=None, *, minimum_request_dt=None, maximum_direct_substeps=2):
        from .adaptive_step import AdaptiveStepper
        if self._coupling_active:
            raise ValueError('Adaptive steps require direct ownership of the physical interval')
        if not isinstance(maximum_direct_substeps, int) or maximum_direct_substeps < 2:
            raise ValueError('The direct adaptive budget must allow at least two substeps')
        if getattr(self.network,'direct_response',None) is not None:
            from dataclasses import replace
            from .adaptive_step import AdaptiveStepConfig
            configuration=configuration or AdaptiveStepConfig(maximum_dt=self.dt)
            requested = self.dt if minimum_request_dt is None else min(self.dt, minimum_request_dt)
            configuration=replace(configuration,
                minimum_dt=max(configuration.minimum_dt,requested/maximum_direct_substeps),
                maximum_attempts=2*maximum_direct_substeps-1,maximum_substeps=maximum_direct_substeps)
        self.adaptive_stepper=AdaptiveStepper(configuration)
        self._adaptive_shell_transport_speed = None
        self.scene.metadata['adaptive_time_step_enabled']=True
        self.scene.metadata['adaptive_time_step_max_dt']=self.adaptive_stepper.config.maximum_dt

    def _repair_adaptive_proposal(self,current,h,time,info,allowance,solve):
        """Repair the solve at fixed h; never commit a rejected candidate/history."""
        if getattr(self.network,'direct_response',None) is not None:
            return current.clone(),{**info,'accepted':False,'adaptive_recovery':{
                'mode':'direct_budget_exhausted','attempts':[],'internal_dt':h}}
        config=self.network.config
        head=getattr(self.network,'elastic_shape_head',None)
        original=dict(config)
        original_heads=getattr(head,'local_heads',0)
        rounds=config.get('unroll',4)
        relaxation=config.get('relaxation',.8)
        ladder=(
            ('seed_off',self.learned,original_heads,False,rounds,relaxation),
            ('local_columns_off',self.learned,0,False,rounds,relaxation),
            ('extra_rounds',self.learned,0,False,max(6,2*rounds),relaxation),
            ('analytic_response_fallback',False,0,False,max(24,4*rounds),relaxation),
            ('damped_analytic_fallback',False,0,False,max(32,6*rounds),min(.35,relaxation)),
        )
        recovery_attempts=[]
        last=current.clone();last_info={**info,'accepted':False}
        try:
            for name,learned,local_heads,seed_enabled,count,relax in ladder[:allowance]:
                config.update(unroll=count,rod_unroll=count,
                              learned_contact_tangent_seed=seed_enabled,relaxation=relax)
                if head is not None:head.local_heads=local_heads
                trial,trial_info=solve(current.clone(),h,time,learned)
                accepted,reason,update=self.adaptive_stepper.assess(
                    current,trial,trial_info,h,self.scene.length)
                recovery_attempts.append({'mode':name,'accepted':accepted,'reason':reason,
                    'relative_velocity_change':update,'learned':learned,
                    'network_rounds':len(trial_info.get('iterations',()))})
                last=trial;last_info={**trial_info,'accepted':accepted}
                if accepted:break
        finally:
            config.clear();config.update(original)
            if head is not None:head.local_heads=original_heads
        last_info['adaptive_recovery']={
            'mode':recovery_attempts[-1]['mode'] if last_info['accepted'] else 'all_recovery_modes_rejected',
            'attempts':recovery_attempts,'internal_dt':h}
        return last,last_info

    def _adaptive_step(self,state_in,state_out,control,dt,*,observables=None,return_state=False,input_state=None):
        from .adaptive_step import motion_time_limits,AdaptiveStepFailure
        if self._coupling_active or observables is not None or getattr(self,'query_budget_policy',None) is not None:
            raise ValueError('Adaptive native integration requires owned state without an external query schedule')
        self.validate_static_source()
        self.refresh_control(control)
        start=self.read(state_in)
        if input_state is not None:
            # Native values remain authoritative. Carry only the training
            # graph through this explicitly straight-through I/O boundary.
            fields=[]
            for name in ('x','q','v','omega'):
                native=getattr(start,name);live=getattr(input_state,name)
                if native.shape!=live.shape:raise ValueError('Mismatched live/native training state')
                fields.append(native+(live-live.detach()))
            start=State(*fields,start.history)
        from .temporal_dynamics import physical_view
        self.validate_start(physical_view(start))
        ids=self.scene.fixed_particle_ids
        pin_schedule = getattr(self, 'adaptive_pin_schedule', None)
        if len(ids):
            travel=(start.x[:,ids]-self.history['pin_x_prev']).norm(dim=-1)
            outside=self.history['pin_initialized'].any() & (travel>self.oracle.motion_budget).any()
            if bool(outside):
                raise ValueError('Imposed particle motion exceeds detection envelope')
        if not getattr(self.scene,'learned_contact_repair',False) and not bool(imposed_path_feasible(self.scene,start).all()):
            raise ValueError('Imposed particle path collapses or reverses a material element')
        n=self.scene.metadata['particle_count'];b=self.scene.metadata['body_count']
        force=torch.zeros_like(start.x);torque=torch.zeros_like(start.omega)
        if n:force[0,:n]=native_tensor(self.wp,state_in.particle_f).double()
        if b:
            wrench=native_tensor(self.wp,state_in.body_f).double()
            force[0,n:n+b]=wrench[:,:3];torque[0,n:n+b]=wrench[:,3:]
        gravity=native_tensor(self.wp,self.source_model.gravity).double()
        force_ok, gravity_ok = torch.stack((
            torch.isfinite(force).all() & torch.isfinite(torque).all(),
            torch.isfinite(gravity).all(),
        )).tolist()
        if not force_ok:
            raise ValueError('Finite external forces required')
        if gravity.shape!=(1,3) or not gravity_ok:
            raise ValueError('Invalid mixed gravity layout')
        self.scene.values['gravity']=gravity[0]
        fallback = getattr(self, 'inertial_fallback', None)
        oracles = (*getattr(self, 'compact_oracles', ()), self.oracle)
        envelopes = tuple(oracle.motion_budget for oracle in oracles)
        travel_bounds = ()
        pending_contact_split = None
        forecast_shell_transport = self.scene.metadata.get('forecast_shell_transport', False)
        record_material_transport = self.scene.metadata.get('record_finer_material_transport', False)
        realized_slip = (getattr(self, '_accepted_material_transport', None)
                         if self.scene.metadata.get('use_realized_finer_material_slip', False) else None)
        payload_grasp_travel = self.scene.metadata.get('finer_rigid_payload_realized_travel_m')
        payload_grasp_margin = self.scene.metadata.get('finer_rigid_payload_approach_m')
        payload_transport = getattr(self, '_accepted_material_transport', None) if payload_grasp_travel else None
        coarse_payload_release = self.scene.metadata.get('coarse_separating_rigid_payload', False)
        coarse_payload_clearance = self.scene.metadata.get('coarse_clear_rigid_payload', False)
        coarse_payload_held = self.scene.metadata.get('coarse_protected_rigid_grasp', False)
        motor_targets_only = getattr(self, 'adaptive_control_only_updates_motor_targets', False)
        control_time = None
        expand_rejected = self.scene.metadata.get('expand_rejected_collision_envelope', False)
        cache_kinematics = self.network.config.get('inference_kinematics_cache', False) and not torch.is_grad_enabled()
        if cache_kinematics:
            from .inference_kinematics import StepKinematics

        def refine_payload_step(current, h):
            from .rigid_support_readout import (
                _driven_grasp_witnesses, _unstable_rigid_grasp, needs_finer_rigid_payload_step,
            )
            if payload_transport is None and not (coarse_payload_release or coarse_payload_clearance or coarse_payload_held):
                return needs_finer_rigid_payload_step(self.scene, current, h), None
            if h <= 1. / 120. + 1e-12:
                return False, None
            witnesses = _driven_grasp_witnesses(self.scene, current, payload_grasp_margin)
            if witnesses is None:
                return False, None
            if coarse_payload_held:
                from .rigid_payload_cadence import opposed_rigid_load

                proof = opposed_rigid_load(witnesses)
                if proof is not None:
                    return False, ('held', proof)
            if coarse_payload_release or coarse_payload_clearance:
                contacts, pairs, _, _, rows, points, depth, imminent = witnesses
                owners = pairs[rows]
                arm = points[:, rows] - current.x[:, owners]
                witness_rate = current.v[:, owners] + torch.linalg.cross(current.omega[:, owners], arm)
                reserve = .0004 + .5 * self.scene.gravity.norm() * h**2
                relative = witness_rate[:, :, 1] - witness_rate[:, :, 0]
                if coarse_payload_clearance and bool((-depth > reserve + h * relative.norm(dim=-1)).all()):
                    return False, ('clear', (owners, -depth))
                if coarse_payload_release:
                    opening = (relative * contacts.normal[rows]).sum(-1)
                    receding = (depth < -.0005) & (opening > .015) & (-depth + h * opening > reserve)
                    if bool((receding | ~imminent).all()):
                        self.scene.metadata['separating_rigid_payload_proposals'] = 1 + self.scene.metadata.get(
                            'separating_rigid_payload_proposals', 0)
                        return False, None
            refine = payload_transport is None or _unstable_rigid_grasp(
                witnesses, current, h, payload_grasp_travel, realized_slip=payload_transport)
            return refine, None

        def solve(current,h,time,learned,*,widen=False,impact_at_floor=False):
            if cache_kinematics:
                with StepKinematics():
                    return solve_attempt(current, h, time, learned, widen=widen, impact_at_floor=impact_at_floor)
            return solve_attempt(current, h, time, learned, widen=widen, impact_at_floor=impact_at_floor)

        def solve_attempt(current,h,time,learned,*,widen=False,impact_at_floor=False):
            nonlocal pending_contact_split, control_time
            if not widen and self.adaptive_control_callback is not None and (not motor_targets_only or time != control_time):
                self.adaptive_control_callback(time)
                self.refresh_control(control)
                control_time = time
            # The adaptive scheduler and the recovery ladder give each
            # attempt its own state and history.
            if pin_schedule is not None:
                pinned = pin_schedule(time + h)
                if pinned.shape != current.x[:, ids].shape or pinned.device != current.x.device:
                    raise ValueError('Adaptive pin commands must match the prescribed particles')
                current = State(current.x.index_copy(1, ids, pinned.to(current.x)),
                                current.q, current.v, current.omega, current.history)
            pin_travel = 0.
            if len(ids) and bool(current.history['pin_initialized'].any()):
                pin_travel = float((current.x[:, ids] - current.history['pin_x_prev']).norm(dim=-1).amax())
            if pin_travel > self.oracle.motion_budget:
                return current, {'accepted': False, 'inertial_route': 'pinned_control_motion_subdivision',
                                 'preemptive_contact_split': True}
            oracle = self.oracle if widen else next(
                (query for query, bound in zip(oracles, travel_bounds)
                 if h <= bound and pin_travel <= .95 * query.motion_budget), self.oracle)
            self.scene.geometry_oracle = oracle
            try:
                key = time, oracle
                if pending_contact_split is not None and pending_contact_split[0] == key:
                    self.scene.candidates = pending_contact_split[1]
                    self.contact_subdivision_collision_reuses += 1
                else:
                    self.scene.candidates = oracle.query(current)
                pending_contact_split = None
                self.scene.candidate_kind=self.scene.candidates.relation_kind
                refine = False
                impact_refinement = False
                clearance = None
                if fallback is None and self.scene.metadata.get('finer_material_contact_approach_m') is not None:
                    from .material_momentum_readout import needs_finer_material_step
                    from .rigid_support_readout import needs_finer_grasp_step
                    rigid_slip = (realized_slip if self.scene.metadata.get('use_realized_finer_rigid_grasp_slip', False)
                                  else None)
                    refine = (needs_finer_material_step(self.scene, current, h, realized_slip=realized_slip)
                              or needs_finer_grasp_step(self.scene, current, h, realized_slip=rigid_slip))
                if (not refine and fallback is None and not impact_at_floor
                        and self.scene.metadata.get('shell_impact_travel_m') is not None):
                    from .shell_contact_stability import needs_finer_shell_impact_step
                    refine = impact_refinement = needs_finer_shell_impact_step(self.scene, current, h)
                if not refine and fallback is None and self.scene.metadata.get('finer_shell_grasp_travel_m') is not None:
                    from .shell_contact_stability import needs_finer_shell_grasp_step
                    refine = needs_finer_shell_grasp_step(self.scene, current, h)
                if not refine and payload_grasp_margin is not None:
                    refine, clearance = refine_payload_step(current, h)
                if refine:
                    # The contact check rejected the interval before any
                    # dynamics or history update. A retry at this time
                    # can reuse its witnesses with the same envelope.
                    if self.adaptive_control_callback is None or motor_targets_only:
                        pending_contact_split = key, self.scene.candidates
                    return current, {'accepted': False, 'inertial_route': 'moving_contact_subdivision',
                                     'preemptive_contact_split': True, 'shell_impact_subdivision': impact_refinement}
                advance=getattr(self,'inertial_fallback',self.network)
                result, info = advance(self.scene,current,h,learned=learned,force=force,torque=torque)
                if clearance is not None and bool(torch.as_tensor(info['accepted']).all()):
                    mode, proof = clearance
                    metric = f'coarse_{mode}_payload'
                    if mode == 'held':
                        from .rigid_payload_cadence import retains_rigid_load

                        safe = retains_rigid_load(self.scene, result, proof)
                    else:
                        owners, available = proof
                        motion = (result.x - current.x)[:, owners]
                        relative = (motion[:, :, 1] - motion[:, :, 0]).norm(dim=-1)
                        rotation = so3.log(so3.multiply(result.q, so3.conjugate(current.q))).norm(dim=-1)
                        rotational_travel = (rotation * self.scene.body_radius)[:, owners].sum(-1)
                        # Constrain the actual swept pose after the network and
                        # contact repairs have applied their displacement.
                        safe = bool((relative + rotational_travel + .00025 < available).all())
                    if not safe:
                        key = f'{metric}_subdivisions'
                        self.scene.metadata[key] = 1 + self.scene.metadata.get(key, 0)
                        return current, {**info, 'accepted': False, 'preemptive_contact_split': True}
                    key = f'{metric}_accepted'
                    self.scene.metadata[key] = 1 + self.scene.metadata.get(key, 0)
                if (self.scene.metadata.get('preserve_coarse_shell_grasp', False) and h > 1. / 120. + 1e-12
                        and bool(torch.as_tensor(info['accepted']).all())):
                    from .shell_contact_stability import retains_coarse_shell_grasp

                    if not retains_coarse_shell_grasp(self.scene, current, result):
                        self.scene.metadata['coarse_grasp_subdivisions'] = 1 + self.scene.metadata.get(
                            'coarse_grasp_subdivisions', 0)
                        return current, {**info, 'accepted': False, 'preemptive_contact_split': True}
                if expand_rejected and oracle is not self.oracle and not torch.is_grad_enabled():
                    checks = info.get('direct_trial_checks')
                    if checks and not bool(torch.as_tensor(info['accepted']).any()) and all(
                            'motion_envelope' in row and not bool(row['motion_envelope'].any()) for row in checks):
                        # Local contact/stability corrections can spend
                        # more query travel than the free motion forecast.
                        # Retry the same interval with a fresh full query.
                        self.compact_envelope_escalations += 1
                        result, expanded = solve(current, h, time, learned, widen=True, impact_at_floor=impact_at_floor)
                        expanded['iterations'] = [*info.get('iterations', ()), *expanded.get('iterations', ())]
                        expanded['compact_envelope_expanded'] = True
                        info = expanded
                return result, info
            finally:
                self.scene.geometry_oracle=self.oracle
        def attempt(current,h,time):
            return solve(current,h,time,self.learned)
        def try_impact_at_floor(current, h, time):
            # The approach estimate requests smaller steps when possible.
            # At the representable floor the same endpoint constraints make
            # the decision, with the usual finite-state and contact checks.
            return solve(current, h, time, self.learned, impact_at_floor=True)
        def repair(current,h,time,info,allowance):
            return self._repair_adaptive_proposal(current,h,time,info,allowance,solve)
        def limit(current, time):
            nonlocal travel_bounds
            settings = self.adaptive_stepper.config
            travel_bounds = motion_time_limits(self.scene, current, force, envelopes, safety=settings.motion_safety)
            travel_bound = travel_bounds[-1]
            if forecast_shell_transport and self._adaptive_shell_transport_speed is not None:
                # Forecast the interval from accepted transport. Keep the
                # endpoint-rate bounds for selecting collision envelopes.
                # A larger proposal then gets the complete query and still
                # has to pass motion, contact and material admission.
                travel_bound, = motion_time_limits(
                    self.scene, current, force, (envelopes[-1],), safety=settings.motion_safety,
                    shell_transport_speed=self._adaptive_shell_transport_speed)
            if payload_grasp_margin is not None and getattr(self.scene, 'candidates', None) is not None:
                remaining = min(travel_bound, settings.maximum_dt, self.physical_time + dt - time)
                # The previous certified envelope can predict a fine step.
                # The new query in solve still checks for newly approaching contacts.
                if refine_payload_step(current, remaining)[0]:
                    travel_bound = min(travel_bound, 1. / 120.)
            if self.scene.metadata.get('subdivide_pinned_shell_impact', False):
                from .shell_contact_stability import box_sheet_impact_step_limit
                travel_bound = min(travel_bound, box_sheet_impact_step_limit(
                    self.scene, current, settings.maximum_dt, settings.minimum_dt))
            return travel_bound if fallback is None else min(travel_bound, fallback.step_limit(current))
        try:
            result,report=self.adaptive_stepper.advance(
                start,dt,attempt,start_time=self.physical_time,
                events=getattr(self,'adaptive_event_times',()),previous_dt=self.previous_dt,
                length_scale=self.scene.length,step_limit=limit,
                repair_step=repair,try_impact_at_floor=try_impact_at_floor)
        except AdaptiveStepFailure as error:
            self.last_diagnostic={'accepted':False,'adaptive':{**error.report,'failure':str(error)}}
            raise
        # Publish native output only after the complete requested interval succeeds.
        # Native publication is an I/O boundary, including during optional
        # gradient-enabled training. Keep the live result separately below.
        with torch.no_grad():
            from .shell_hinge_relax import relax_shell_hinges
            relax_shell_hinges(self.scene, result, dt)
            self._write_native_output(state_out,result)
            if record_material_transport:
                linear = (result.x - start.x) / dt
                angular = so3.log(so3.multiply(result.q, so3.conjugate(start.q))) / dt
                self._accepted_material_transport = linear, angular
            if forecast_shell_transport:
                transport = (result.x[:, :n] - start.x[:, :n]).norm(dim=-1)
                expected = dt * result.v[:, :n].norm(dim=-1).amax()
                budget = min(envelopes)
                # Only replace a forecast when the accepted shell barely
                # moved and the endpoint rate predicts meaningful travel.
                # The forecast is cleared again as soon as the shell moves.
                maximum_travel = transport.amax()
                nearly_stationary = (maximum_travel <= .10 * budget) & (expected >= budget)
                if bool(nearly_stationary):
                    self._adaptive_shell_transport_speed = (2. * transport + .25 * budget) / dt
                else:
                    self._adaptive_shell_transport_speed = None
                    if (self.scene.metadata.get('forecast_loaded_shell_transport', False)
                            and bool((expected >= .5 * budget) & (maximum_travel <= .65 * expected))):
                        from .shell_contact_stability import shell_receives_free_payload

                        owner = self.scene.metadata['passive_support_momentum_owner']
                        if shell_receives_free_payload(self.scene, result, self.scene.candidates, owner):
                            self._adaptive_shell_transport_speed = (1.5 * transport + .25 * budget) / dt
                            self.scene.metadata['loaded_shell_transport_forecasts'] = 1 + self.scene.metadata.get(
                                'loaded_shell_transport_forecasts', 0)
        self.history={} if result.history is None else {k:v.detach().clone() for k,v in result.history.items()}
        self.steps+=report['substeps'];self.physical_time+=dt;self.previous_dt=report['last_dt']
        self.adaptive_requested_intervals+=1
        self.adaptive_accepted_substeps+=report['substeps']
        self.adaptive_retries+=report['retries']
        self.adaptive_network_rounds+=report['network_rounds']
        self.adaptive_solver_attempts+=len(report['attempts'])
        self.adaptive_recovery_attempts+=sum(row['mode']!='proposal' for row in report['attempts'])
        accepted_dt=[row['dt'] for row in report['attempts'] if row['accepted']]
        self.adaptive_min_accepted_dt=min(accepted_dt+[self.adaptive_min_accepted_dt or float('inf')])
        self.adaptive_max_accepted_dt=max(accepted_dt+[self.adaptive_max_accepted_dt or 0.])
        for duration, info in zip(accepted_dt, report['diagnostics'], strict=True):
            mode=info.get('adaptive_recovery',{}).get('mode')
            if mode:self.adaptive_recovery_counts[mode]=self.adaptive_recovery_counts.get(mode,0)+1
            if fallback is not None:
                fallback.committed[info['inertial_route']] += 1
                fallback.committed_seconds[info['inertial_route']] += duration
                if 'analytic_timestep_limit_s' in info:
                    fallback.committed_limits[info['analytic_timestep_limit_s']] += 1
        self.last_diagnostic={**report['diagnostics'][-1],
                              'adaptive':{k:v for k,v in report.items() if k!='diagnostics'}}
        if self.on_substep is not None:self.on_substep(state_out)
        if return_state:return result

    def _write_native_output(self,state_out,result):
        n=self.scene.metadata['particle_count'];b=self.scene.metadata['body_count']
        if n:
            native_tensor(self.wp,state_out.particle_q).copy_(result.x[0,:n])
            native_tensor(self.wp,state_out.particle_qd).copy_(result.v[0,:n])
        if b:
            pose=native_tensor(self.wp,state_out.body_q)
            velocity=native_tensor(self.wp,state_out.body_qd)
            pose[:,:3].copy_(result.x[0,n:n+b]-so3.rotate(result.q[0,n:n+b],self.scene.body_com[n:n+b]))
            pose[:,3:].copy_(result.q[0,n:n+b])
            velocity[:,:3].copy_(result.v[0,n:n+b])
            velocity[:,3:].copy_(result.omega[0,n:n+b])

        if self.resident_state is not None:self.resident_state.publish(state_out,result)

    def _step_impl(self, state_in, state_out, control, contacts, dt, *, observables=None):
        if observables is not None: raise ValueError('Mixed contact wrench export needs an explicit native readout contract')
        if not math.isfinite(dt) or dt<=0 or dt != self.dt:
            raise ValueError('Authored mixed timestep changed')
        self.validate_static_source()
        gravity = self.wp.to_torch(self.source_model.gravity).double()
        if gravity.shape != (1, 3): raise ValueError('Invalid mixed gravity layout')
        self.refresh_control(control)
        start = self.read(state_in)
        from .temporal_dynamics import physical_view
        self.validate_start(physical_view(start))
        ids = self.scene.fixed_particle_ids
        if len(ids):
            travel = (start.x[:, ids] - self.history['pin_x_prev']).norm(dim=-1)
            if bool(self.history['pin_initialized'].any() & (travel > self.oracle.motion_budget).any()):
                raise ValueError('Imposed particle motion exceeds detection envelope')
        if not getattr(self.scene,'learned_contact_repair',False) and not bool(imposed_path_feasible(self.scene,start).all()): raise ValueError('Imposed particle path collapses or reverses a material element')
        force = torch.zeros_like(start.x); torque = torch.zeros_like(start.x)
        n = self.scene.metadata['particle_count']; b = self.scene.metadata['body_count']
        if n: force[0, :n] = self.wp.to_torch(state_in.particle_f).double()
        if b:
            wrench = self.wp.to_torch(state_in.body_f).double(); force[0, n:n+b] = wrench[:, :3]; torque[0, n:n+b] = wrench[:, 3:]
        gravity_ok, force_ok = torch.stack((
            torch.isfinite(gravity).all(),
            torch.isfinite(force).all() & torch.isfinite(torque).all(),
        )).tolist()
        if not gravity_ok: raise ValueError('Invalid mixed gravity layout')
        if not force_ok: raise ValueError('Nonfinite mixed external force')
        self.scene.values['gravity'] = gravity[0]
        policy=getattr(self,'query_budget_policy',None)
        if policy is not None:
            try:policy.prepare(start,force,torque,dt)
            except Exception:self.last_diagnostic=None;raise
        oracles = (self.oracle,)
        compact = getattr(self, 'compact_oracles', ())
        forecast_only = ()
        if compact and policy is None:
            from .adaptive_step import motion_time_limits

            envelopes = tuple(oracle.motion_budget for oracle in compact)
            limits = motion_time_limits(self.scene, start, force, envelopes, safety=.85)
            pin_travel = float(travel.amax()) if len(ids) and bool(self.history['pin_initialized'].any()) else 0.
            if self.scene.metadata.get('compact_query_accepted_transport', False) and self.steps and self.previous_dt:
                prior = native_tensor(self.wp, state_out.particle_q)
                particle_speed = (start.x[:, :n] - prior).norm(dim=-1) / self.previous_dt
                forecast = motion_time_limits(
                    self.scene, start, force, envelopes, safety=.7, shell_transport_speed=1.4 * particle_speed)
                forecast_only = tuple(oracle for oracle, limit, guess in zip(compact, limits, forecast, strict=True)
                                      if limit < dt <= guess and pin_travel <= .8 * oracle.motion_budget)
            oracles = tuple(oracle for oracle, limit in zip(compact, limits, strict=True)
                            if (dt <= limit and pin_travel <= .95 * oracle.motion_budget)
                            or oracle in forecast_only) + oracles
        try:
            for oracle in oracles:
                estimated = oracle in forecast_only
                if estimated:
                    key = 'accepted_transport_compact_query_attempts'
                    self.scene.metadata[key] = 1 + self.scene.metadata.get(key, 0)
                try:
                    candidates = oracle.query(start)
                except Exception:
                    if policy is not None:
                        policy.queried(False)
                    raise
                if policy is not None:
                    policy.queried(True)
                self.scene.candidates = candidates
                self.scene.candidate_kind = candidates.relation_kind
                self.scene.geometry_oracle = oracle
                result, diagnostic = self.network(self.scene, start, dt, learned=self.learned, force=force, torque=torque)
                if estimated and bool(diagnostic['accepted'].all()):
                    scale = diagnostic.get('direct_response_work', {}).get('correction_scale')
                    _, step_travel = oracle.motion(start, result)
                    if scale is None or not bool((scale >= .999).all() & (step_travel <= .8 * oracle.motion_budget).all()):
                        key = 'accepted_transport_compact_query_retries'
                        self.scene.metadata[key] = 1 + self.scene.metadata.get(key, 0)
                        continue
                    key = 'accepted_transport_compact_queries'
                    self.scene.metadata[key] = 1 + self.scene.metadata.get(key, 0)
                if oracle is self.oracle or bool(diagnostic['accepted'].all()):
                    break
        finally:
            self.scene.geometry_oracle = self.oracle
        if policy is not None:policy.check_frozen()
        self.last_diagnostic = diagnostic
        if not bool(diagnostic['accepted'].all()):
            summary=[]
            for row in diagnostic['iterations']:
                selected=torch.as_tensor(row['selected'],device=self.scene.device)
                summary.append({**{k:v for k,v in row.items() if k!='selected'},'rejected_mobile_entities':int((~selected&self.scene.movable[None]).sum())})
            raise MixedStepRejected(f'Mixed contact proposal rejected at substep {self.steps}: {summary}')
        if self._coupling_active:
            self._coupling_transaction.record(result.history,self.steps+1,dt,packets=diagnostic.get('physical_load_packets'))
        from .shell_hinge_relax import relax_shell_hinges
        relax_shell_hinges(self.scene, result, dt)
        self._write_native_output(state_out,result)
        self.history = {key: value.detach().clone() for key, value in result.history.items()}
        self.steps += 1
        self.physical_time += dt
        self.previous_dt = dt
        if self.on_substep is not None: self.on_substep(state_out)

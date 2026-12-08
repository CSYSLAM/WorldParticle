"""Guarded inference experiment using the validated analytic response on risk."""

from collections import Counter
import math

import torch

from . import math3d as so3
from .actuated_response import actuated_nodes
from .temporal_dynamics import (
    ANALYTIC_BRANCH, CONTACT_RETRY_STEPS, CONTACT_STREAK, GRASP_LOCAL_CENTER, GRASP_OWNER, physical_view,
)

CONTACT_RETRY_INTERVAL = 8
CONTACT_OVERLAP_FRACTION = .25
SETTLED_TRAVEL_FRACTION = .25


def volume_ratio(scene, state):
    tetra = state.x[:,scene.tets]
    gradient = (tetra[:,:,1:]-tetra[:,:,:1]).transpose(-1,-2)@scene.tet_Dm
    return torch.linalg.det(gradient)


class InertialFallback:
    def __init__(self, candidate, baseline, *, conservative=False, steady_contact=False, contact_only=False,
                 contact_load_guard=False, relative_contact_gate=False, refresh_steps=0, grasp_drift_limit=0.,
                 minimum_contact_volume=.60, minimum_contact_lift=0., maximum_analytic_dt=None,
                 support_analytic_dt=None, passive_support_only=False, support_approach_margin=.005,
                 rigid_grasp_owner=None):
        if not candidate.config.get('inertial_joint_coordinates') or baseline.config.get('direct_inertial_prediction'):
            raise ValueError('A joint-coordinate candidate and an analytic-seed baseline are required')
        if any(model.direct_response.temporal is None for model in (candidate,baseline)):
            raise ValueError('Both branches require their own causal temporal encoder')
        if minimum_contact_lift and not contact_only:
            raise ValueError('A material lift threshold requires contact-only routing')
        if maximum_analytic_dt is not None and (not math.isfinite(maximum_analytic_dt) or maximum_analytic_dt <= 0.):
            raise ValueError('The maximum analytic step must be finite and positive')
        if support_analytic_dt is not None and (maximum_analytic_dt is None or
                not math.isfinite(support_analytic_dt) or not 0. < support_analytic_dt <= maximum_analytic_dt):
            raise ValueError('The support step must be positive and no larger than the analytic step')
        if passive_support_only and support_analytic_dt is None:
            raise ValueError('Passive-only routing requires an explicit support step')
        if not math.isfinite(support_approach_margin) or support_approach_margin <= 0.:
            raise ValueError('The passive support approach margin must be finite and positive')
        self.candidate = candidate
        self.baseline = baseline
        self.volume_interval = (.90, 1.15) if conservative else (.60, 1.60)
        self.reentry_interval = (.97, 1.08) if conservative else None
        self.approach_fraction = .25 if conservative else 0.
        self.steady_contact = steady_contact or contact_only
        self.contact_only = contact_only
        self.contact_load_guard = contact_load_guard
        self.relative_contact_gate = relative_contact_gate
        self.refresh_steps = refresh_steps
        self.grasp_drift_limit = grasp_drift_limit
        self.minimum_contact_volume = minimum_contact_volume
        self.minimum_contact_lift = minimum_contact_lift
        self.maximum_analytic_dt = maximum_analytic_dt
        self.support_analytic_dt = support_analytic_dt
        self.passive_support_only = passive_support_only
        self.support_approach_margin = support_approach_margin
        self.rigid_grasp_owner = rigid_grasp_owner
        self.counts = Counter()
        self.committed = Counter()
        self.committed_seconds = Counter()
        self.committed_limits = Counter()
        self.steady_failed_checks = Counter()
        self.contact_rejections = Counter()

    def record_steady_rejection(self, info):
        names = ('motion_ray', 'retraction', 'material_path', 'endpoint_domain',
                 'motion_envelope', 'contact_overlap', 'finite', 'steady_contact_quality')
        trials = info.get('direct_trial_checks') or ()
        if not trials:
            return
        checks = []
        for name in names:
            eligible = [trial.get('repaired_contact_overlap', trial[name]) if name == 'contact_overlap'
                        else trial[name] for trial in trials if name in trial]
            checks.append(torch.stack(eligible).any() if eligible else info['accepted'].new_ones(()))
        for name, passed in zip(names, torch.stack(checks).tolist()):
            if not passed:
                self.steady_failed_checks[name] += 1

    def contact_admission(self, scene, contact, current, proposal, moving, active, points, depth, tolerance):
        soft = contact.soft
        new_points, _, new_depth = soft.geometry(proposal, scene.body_com, jacobian=False)
        loss = (new_depth <= 0.) & active
        allowance = CONTACT_OVERLAP_FRACTION * tolerance
        new = (new_depth > soft.shape_margin + allowance) & ~active & moving
        overlap = (new_depth - soft.shape_margin).clamp_min(0.)
        previous_overlap = (depth - soft.shape_margin).clamp_min(0.)
        owners = soft.ports.owners[:, 0]
        before = so3.rotate(so3.conjugate(current.q[:, owners]), points[:, :, 1] - points[:, :, 0])
        after = so3.rotate(so3.conjugate(proposal.q[:, owners]), new_points[:, :, 1] - new_points[:, :, 0])
        travel = (after - before).norm(dim=-1)
        motion_fraction = SETTLED_TRAVEL_FRACTION if self.contact_only else .4
        increased = active & (overlap > previous_overlap + allowance)
        excessive = active & (travel > motion_fraction * tolerance)
        failures = torch.stack((new.any(), increased.any(), excessive.any())).tolist()
        for key,failed in zip(('new_overlap','increased_overlap','relative_travel'),failures):
            if failed:
                self.contact_rejections[key] += 1
        if any(failures):
            return 'infeasible_material_contact_motion'
        if self.contact_load_guard:
            # Compare support on each grasping body. The contact mesh can
            # replace a row while keeping its local normal compression.
            # Stiffness times overlap is only a proxy for normal support.
            stiffness = contact.soft_material.stiffness
            zeros = depth.new_zeros(len(depth), scene.n)
            before_load = zeros.index_add(1, owners, depth.clamp_min(0.) * stiffness * active)
            after_load = zeros.index_add(1, owners, new_depth.clamp_min(0.) * stiffness * moving)
            if bool((after_load < .65 * before_load).any()):
                return 'reduced_material_contact_support'
        elif bool((loss.sum(-1) * 4 > active.sum(-1)).any()):
            return 'lost_material_contacts'
        return None

    def grasp_anchor_owner(self, scene, soft, active, depth, moving):
        owners = soft.ports.owners[:, 0]
        if not bool(active.any()) or bool(((depth > 0.) & ~moving).any()):
            return None
        owner = torch.where(active, owners, -1)
        first = torch.where(active, owners, scene.n)
        anchor = first.amin(-1)
        return anchor if bool((owner.amax(-1) > anchor).all()) else None

    def local_material_center(self, scene, state, owner):
        mass = scene.mass * ((scene.kind == 0) & scene.movable)
        center = (state.x * mass[None, :, None]).sum(1) / mass.sum().clamp_min(1e-20)
        batch = torch.arange(len(state.x), device=state.x.device)
        return so3.rotate(so3.conjugate(state.q[batch, owner]), center-state.x[batch, owner])

    def settled_grasp(self, current, soft, active, points, owner):
        if owner is None:
            return False
        owners = soft.ports.owners[:, 0]
        lever = points[:, :, 0] - current.x[:, owners]
        velocity = current.v[:, owners] + torch.linalg.cross(current.omega[:, owners], lever)
        if self.relative_contact_gate:
            weights = soft.ports.weights[:, 1, 1:]
            particle = current.v[:, soft.corners.clamp_min(0)]
            material_velocity = (particle * weights[None, :, :, None]).sum(-2)
            surface_velocity = so3.rotate(current.q[:, owners], soft.body_local_velocity[None])
            relative = material_velocity - velocity - surface_velocity
            return not bool(((relative.norm(dim=-1) > .10) & active).any())
        return not bool(((velocity.norm(dim=-1) > .006) & active).any())

    def material_lifted(self, scene, current):
        up = -scene.gravity.reshape(-1, 3)[0]
        up = up / up.norm().clamp_min(1e-20)
        nodes = (scene.kind == 0) & scene.movable
        rest_height = (scene.rest_x @ up).masked_fill(~nodes, torch.inf).amin()
        height = (current.x @ up).masked_fill(~nodes, torch.inf).amin(-1)
        return bool((height - rest_height >= self.minimum_contact_lift).all())

    def analytic_step(self, scene, current, dt, reason, force, torque, *, owner=None, local_center=None, retry=0,
                      support_near=False):
        self.counts[reason] += 1
        limit = self.support_analytic_dt if support_near else self.maximum_analytic_dt
        if limit is not None and dt > limit + 1e-12:
            self.counts['analytic_timestep_subdivisions'] += 1
            return current, {'accepted': False, 'inertial_route': 'analytic_subdivision',
                             'inertial_route_reason': reason}
        self.counts['analytic_calls'] += 1
        # Each branch keeps its own temporal context on consecutive accepted steps.
        start = current if ANALYTIC_BRANCH in (current.history or {}) else physical_view(current)
        proposal, info = self.baseline(scene, start.clone(), dt, force=force, torque=torque)
        proposal.history = {**(proposal.history or {}), ANALYTIC_BRANCH: info['accepted'].detach()}
        if local_center is not None:
            proposal.history.update({GRASP_OWNER: owner, GRASP_LOCAL_CENTER: local_center})
        if retry:
            # Store the schedule on the proposed state so a rejected step
            # cannot consume a future contact probe.
            proposal.history[CONTACT_RETRY_STEPS] = torch.full_like(info['accepted'], retry, dtype=torch.long)
        info['inertial_route'] = 'analytic'
        info['inertial_route_reason'] = reason
        if limit is not None:
            info['analytic_timestep_limit_s'] = limit
        return proposal, info

    def step_limit(self, current):
        if self.maximum_analytic_dt is not None and ANALYTIC_BRANCH in (current.history or {}):
            return self.maximum_analytic_dt
        return float('inf')

    def rigid_grasp_step(self, scene, current, dt, force, torque):
        contacts = scene.candidates.rigid
        payload = self.rigid_grasp_owner
        pairs = contacts.owners
        slots = (pairs[:, 1] == payload).long()
        driver = pairs[torch.arange(len(pairs), device=pairs.device), 1-slots]
        normal = contacts.normal * (2 * slots[:, None] - 1)
        relevant = (pairs == payload).any(-1) & actuated_nodes(scene)[driver] & (contacts.material > 0.)
        old_depth = contacts.geometry(scene, current)[-1]
        approaching = relevant & (old_depth > contacts.physical_margin - self.support_approach_margin)
        direction = None
        if bool(approaching.any()):
            load = old_depth.clamp_min(0.) * contacts.material * relevant
            leading = load[0].argmax()
            axis, primary = normal[leading], driver[leading]
            opposite = relevant & (driver != primary) & ((normal @ axis) < -.65)
            if not bool((load[0, leading] > 0.) & (load[0, opposite].sum() > 0.)):
                return self.analytic_step(scene, current, dt, 'rigid_grasp_acquisition', force, torque)
            direction = (relevant & (driver == primary) & ((normal @ axis) > .65), opposite)

        candidate_input = physical_view(current) if ANALYTIC_BRANCH in (current.history or {}) else current
        self.counts['candidate_calls'] += 1
        proposal, info = self.candidate(scene, candidate_input.clone(), dt, force=force, torque=torque)
        if direction is not None:
            depth = contacts.geometry(scene, proposal)[-1]
            retained = all(bool(((depth > 0.) & patch).any()) for patch in direction)
            if not bool(info['accepted'].all()) or not retained:
                return self.analytic_step(scene, current, dt, 'rigid_grasp_retention', force, torque)
        info['inertial_route'] = 'inertial'
        return proposal, info

    def __call__(self, scene, current, dt, *, learned, force, torque):
        if torch.is_grad_enabled() or not learned:
            raise RuntimeError('Inertial fallback is an inference experiment')
        if self.rigid_grasp_owner is not None:
            return self.rigid_grasp_step(scene, current, dt, force, torque)
        if scene.metadata.get('contract')!='elastic_surface_joint_contact_v38' or not len(scene.tets):
            raise ValueError('The guarded route is admitted for volumetric surface/joint scenes')
        # Below the configured lift, contact-only proposals are ineligible.
        # Skip their geometry query and defer to the ordinary analytic step.
        if self.minimum_contact_lift and not self.material_lifted(scene, current):
            return self.analytic_step(scene, current, dt, 'material_lift_clearance', force, torque)

        contacts = scene.candidates
        soft = contacts.soft
        points,_,depth = soft.geometry(current,scene.body_com,jacobian=False)
        moving = scene.movable[soft.ports.owners[:,0]] & (contacts.soft_material.stiffness>0)
        active = (depth > 0.) & moving
        from .material_momentum_readout import needs_finer_material_step
        if needs_finer_material_step(scene, current, dt, depth=depth):
            self.counts['moving_contact_timestep_subdivisions'] += 1
            return current, {'accepted': False, 'inertial_route': 'moving_contact_subdivision'}
        support_near = False
        if self.support_analytic_dt is not None:
            owners = soft.ports.owners[:, 0]
            actuated = actuated_nodes(scene)
            passive = moving & ~actuated[owners]
            support_near = bool(((depth > soft.shape_margin - self.support_approach_margin) & passive).any())
            if self.passive_support_only and not support_near and contacts.rigid_count:
                # A driven pad can encounter the carrier before the held
                # material reaches its support surface.
                rigid = contacts.rigid
                pair = rigid.owners
                driven_passive = (actuated[pair].sum(-1) == 1) & scene.movable[pair].all(-1)
                rigid_depth = rigid.geometry(scene, current)[-1]
                support_near = bool(((rigid_depth > rigid.physical_margin - .002)
                                     & driven_passive & (rigid.material > 0.)).any())
        if self.passive_support_only and not support_near:
            # Keep the reactive learned grasp and free-flight path, including
            # its own admission rules and adaptive retries.
            self.counts['candidate_calls'] += 1
            candidate_input = physical_view(current) if ANALYTIC_BRANCH in (current.history or {}) else current
            proposal, info = self.candidate(scene, candidate_input.clone(), dt, force=force, torque=torque)
            info['inertial_route'] = 'inertial'
            return proposal, info
        approach = self.approach_fraction * scene.geometry_oracle.motion_budget
        reason = 'moving_material_contact' if bool(((depth>-approach)&moving).any()) else None
        if support_near:
            reason = 'near_passive_support'
        passive_chart = None
        coupled_chart = None
        coupled_support = getattr(scene, 'coupled_stack_support', None)
        if support_near and (coupled_support is not None or getattr(scene, 'passive_volume_support', None) is not None):
            from .passive_volume_support import support_chart
            weights = scene.material_momentum_geometry['weights']
            rate = current.v[:, :len(weights)]
            center_rate = (rate * weights[None, :, None]).sum(1)
            if bool(((rate.norm(dim=-1).amax(-1) <= .12) & (center_rate.norm(dim=-1) <= .035)).all()):
                chart = support_chart(scene, current, contacts, depth, points)
                if chart is not None and bool((volume_ratio(scene, current) >= .65).all()):
                    if coupled_support is not None:
                        from .coupled_stack_support import stack_chart
                        owner = chart[3]
                        if bool((current.v[:, owner].norm(dim=-1) <= .02).all()) and bool(
                                (current.omega[:, owner].norm(dim=-1) <= .15).all()):
                            coupled_chart = stack_chart(scene, current, contacts, chart)
                    if coupled_support is None or coupled_chart is not None:
                        passive_chart = chart
                        reason = None
        owner = self.grasp_anchor_owner(scene,soft,active,depth,moving) if self.grasp_drift_limit else None
        local_center = None
        current_drift_valid = True
        if owner is not None:
            history = current.history or {}
            position = self.local_material_center(scene,current,owner)
            if GRASP_OWNER in history and torch.equal(history[GRASP_OWNER],owner):
                local_center = history[GRASP_LOCAL_CENTER]
                # Leave enough margin for the next proposal. Otherwise a
                # contact already near the drift bound repeatedly spends a
                # backbone call before the analytic branch restores it.
                current_drift_valid = bool(((position-local_center).norm(dim=-1)
                                            <= .90*self.grasp_drift_limit).all())
            else:
                local_center = position
        steady = False
        retry = 0
        streak = 0
        if reason and self.steady_contact and dt <= 1 / 120 + 1e-12:
            pending = (current.history or {}).get(CONTACT_RETRY_STEPS)
            remaining = int(pending.item()) if pending is not None else 0
            if self.refresh_steps and CONTACT_STREAK in (current.history or {}):
                streak = int(current.history[CONTACT_STREAK].item())
            if remaining:
                retry = remaining - 1
                reason = 'contact_probe_cooldown'
            elif self.refresh_steps and streak >= self.refresh_steps:
                reason = 'periodic_analytic_refresh'
            elif not current_drift_valid:
                reason = 'cumulative_grasp_drift_preflight'
            else:
                tolerance = float(scene.metadata.get('training_contact_tolerance_m', .002))
                if (bool(active.any()) and not bool(((depth - soft.shape_margin > tolerance) & active).any())
                        and (not self.contact_only or self.settled_grasp(
                            current,soft,active,points,
                            owner if self.grasp_drift_limit else self.grasp_anchor_owner(scene,soft,active,depth,moving)))):
                    ratio = volume_ratio(scene,current)
                    steady = bool(((ratio >= self.minimum_contact_volume + .02) & (ratio <= 1.35)).all())
                if steady:
                    reason = None
                    self.counts['steady_contact_proposals'] += 1
        if self.contact_only and not steady and reason is None:
            reason = 'analytic_carrier_for_initial_grasp'
        from_analytic = ANALYTIC_BRANCH in (current.history or {})
        if reason is None and not steady and from_analytic and self.reentry_interval is not None:
            # Reserve headroom for the new step. Repeatedly proposing a
            # rejected response near the admission boundary doubles calls.
            ratio = volume_ratio(scene,current)
            low,high = self.reentry_interval
            if bool(((ratio<low)|(ratio>high)).any()):
                reason = 'material_volume_headroom'
        if reason is None:
            self.counts['candidate_calls'] += 1
            candidate_input = physical_view(current) if from_analytic else current
            def admit(trial):
                determinant=volume_ratio(scene,trial)
                admissible=((determinant>=self.minimum_contact_volume)&(determinant<=1.35)).all(-1)
                if not bool(admissible.all()):
                    self.counts['steady_ray_material_volume'] += 1
                    return admissible
                if local_center is not None:
                    position = self.local_material_center(scene,trial,owner)
                    retained = (position-local_center).norm(dim=-1) <= self.grasp_drift_limit
                    if not bool(retained.all()):
                        self.counts['cumulative_grasp_drift'] += 1
                        return retained
                rejection=self.contact_admission(scene,contacts,current,trial,moving,active,points,depth,tolerance)
                if rejection:
                    self.counts[rejection] += 1
                    return torch.zeros_like(admissible)
                return admissible
            if steady:
                scene.inertial_steady_admission=admit
            if passive_chart is not None:
                scene.passive_support_chart = passive_chart
            if coupled_chart is not None:
                scene.coupled_stack_chart = coupled_chart
            try:
                proposal,info = self.candidate(scene,candidate_input.clone(),dt,force=force,torque=torque)
            finally:
                if steady:
                    del scene.inertial_steady_admission
                if passive_chart is not None:
                    del scene.passive_support_chart
                if coupled_chart is not None:
                    del scene.coupled_stack_chart
            if not bool(info['accepted'].all()):
                reason = 'geometric_guard'
                if steady:
                    self.record_steady_rejection(info)
            elif passive_chart is not None:
                from .passive_volume_support import supported_endpoint
                determinant = volume_ratio(scene, proposal)
                minimum, maximum = self.volume_interval
                if not bool(((determinant >= minimum) & (determinant <= maximum)).all()):
                    reason = 'material_volume'
                elif coupled_chart is not None:
                    from .coupled_stack_support import accepted
                    if not accepted(scene, proposal, contacts, coupled_chart):
                        reason = 'coupled_stack_terminal_guard'
                elif not supported_endpoint(scene, proposal, contacts, passive_chart):
                    reason = 'passive_terminal_guard'
            elif not steady and info.get('active_dynamic_particle_body_rows',0):
                reason = 'new_moving_material_contact'
            elif not steady:
                determinant = volume_ratio(scene,proposal)
                minimum,maximum = self.volume_interval
                if bool(((determinant<minimum)|(determinant>maximum)).any()):
                    reason = 'material_volume'
            if reason is None:
                self.counts['inertial_admissions'] += 1
                info['inertial_route'] = 'inertial_steady_contact' if steady else 'inertial'
                if passive_chart is not None:
                    info['inertial_route'] = ('inertial_coupled_stack' if coupled_chart is not None else 'inertial_passive_support')
                if steady and self.refresh_steps:
                    proposal.history = {**(proposal.history or {}), CONTACT_STREAK:
                                        torch.full_like(info['accepted'], streak + 1, dtype=torch.long)}
                if local_center is not None:
                    proposal.history = {**(proposal.history or {}),GRASP_OWNER:owner,GRASP_LOCAL_CENTER:local_center}
                return proposal,info

        return self.analytic_step(scene, current, dt, reason, force, torque, owner=owner, local_center=local_center,
                                  retry=CONTACT_RETRY_INTERVAL if steady else retry, support_near=support_near)

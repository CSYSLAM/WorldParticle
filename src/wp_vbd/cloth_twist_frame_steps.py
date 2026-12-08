"""Vary the solver interval without changing the authored display interval."""
import math
from collections import Counter

import torch

from .mixed_contact_runtime import MixedStepRejected


class ClothTwistFrameSteps:
    def __init__(self, example, solver, wp, maximum_substeps=3, *, minimum_substeps=2,
                 match_native_pin_phase=False, reuse_accepted_count=False, profile_rejections=False,
                 split_rejected_interval=False, native_pin_substeps=None):
        if example.graph or example.model.body_count or solver.adaptive_stepper is not None:
            raise ValueError('Adaptive cloth frames require uncaptured particle-only stepping')
        if not 1 <= minimum_substeps <= maximum_substeps:
            raise ValueError('Invalid adaptive cloth substep interval')
        if split_rejected_interval and not match_native_pin_phase:
            raise ValueError('Local interval refinement requires native pin phase alignment')
        self.example = example
        self.solver = solver
        self.wp = wp
        n = solver.scene.metadata['particle_count']
        self.mobile = solver.scene.movable[:n]
        self.clock = wp.to_torch(example.t)
        self.pin_speed = (float(wp.to_torch(example.roots_to_ps).norm(dim=-1).amax())
                          * abs(example.rot_angular_velocity))
        self.maximum_substeps = maximum_substeps
        self.minimum_substeps = minimum_substeps
        self.native_pin_substeps = example.sim_substeps if native_pin_substeps is None else native_pin_substeps
        if type(self.native_pin_substeps) is not int or self.native_pin_substeps < 1:
            raise ValueError('A positive native pin substep count is required')
        self.native_pin_phases = self._native_phases() if match_native_pin_phase else None
        self.reuse_accepted_count = reuse_accepted_count
        self.split_rejected_interval = split_rejected_interval
        self.local_refinements = 0
        self.uniform_fallbacks = 0
        self.accepted_intervals = ()
        self.last_count = minimum_substeps
        self.frames_at_count = 0
        self.frames_by_substeps = dict.fromkeys(range(minimum_substeps, maximum_substeps + 1), 0)
        self.retries = 0
        self.last_rejected_diagnostic = None
        self.rejected_frame_checks = Counter() if profile_rejections else None

    def accepted_state(self):
        return {
            'last_count': self.last_count,
            'frames_at_count': self.frames_at_count,
            'frames_by_substeps': dict(self.frames_by_substeps),
            'retries': self.retries,
            'local_refinements': self.local_refinements,
            'uniform_fallbacks': self.uniform_fallbacks,
            'accepted_intervals': self.accepted_intervals,
        }

    def restore_accepted_state(self, payload, frames, *, refine_cadence=False):
        histogram = payload['frames_by_substeps']
        count = payload['last_count']
        consecutive = payload['frames_at_count']
        intervals = tuple(payload['accepted_intervals'])
        compatible = (histogram.keys() <= set(range(1, self.maximum_substeps + 1))
                      and (refine_cadence or self.frames_by_substeps.keys() <= histogram.keys()))
        if (not compatible or sum(histogram.values()) != frames
                or count not in histogram or not 0 < consecutive <= histogram[count]
                or len(intervals) != count or not all(math.isfinite(dt) and dt > 0 for dt in intervals)
                or abs(sum(intervals) - self.example.frame_dt) > 1e-12):
            raise ValueError('Saved adaptive cadence does not describe a complete accepted frame')
        self.frames_by_substeps = {**self.frames_by_substeps, **histogram}
        self.last_count, self.frames_at_count = count, consecutive
        self.accepted_intervals = intervals
        self.retries = payload['retries']
        self.local_refinements = payload['local_refinements']
        self.uniform_fallbacks = payload['uniform_fallbacks']

    def _record_rejected_frame(self):
        if self.rejected_frame_checks is None:
            return
        report = self.last_rejected_diagnostic or {}
        for checks in report.get('direct_trial_checks', ()):
            for name, value in checks.items():
                if isinstance(value, bool) or (isinstance(value, torch.Tensor) and value.dtype == torch.bool):
                    self.rejected_frame_checks[name] += int(not bool(torch.as_tensor(value).all()))

    def _native_phases(self):
        import numpy as np

        example = self.example
        step = np.float32(example.frame_dt / self.native_pin_substeps)
        time = np.float32(0.)
        samples = []
        while time <= example.rot_end_time:
            samples.append(float(time))
            time += step
        return samples, float(time), self.native_pin_substeps

    def _preferred_substeps(self):
        example = self.example
        velocity = self.wp.to_torch(example.state_0.particle_qd).norm(dim=-1)
        speed = float(torch.where(self.mobile, velocity, 0.).amax())
        if float(self.clock[0]) <= example.rot_end_time:
            speed = max(speed, self.pin_speed)
        # A speed forecast only chooses which certified step to try first.
        # Each actual proposal still spends the same full geometry envelope.
        limit = .9 * self.solver.oracle.motion_budget
        if not math.isfinite(speed):
            return self.maximum_substeps
        needed = math.ceil(speed * example.frame_dt / limit)
        preferred = max(self.minimum_substeps, needed)
        if self.reuse_accepted_count:
            # Periodically try the next coarser count after twelve frames
            # at one cadence. A failed interval is still rolled back in full.
            test_coarser = self.frames_at_count > 0 and self.frames_at_count % 12 == 0
            allowed = self.last_count - int(test_coarser)
            preferred = max(preferred, allowed)
        return min(self.maximum_substeps, preferred)

    def _advance(self, substeps):
        example = self.example
        dt = example.frame_dt / substeps
        if self.native_pin_phases is not None:
            phases, final_clock, native_substeps = self.native_pin_phases
            previous_steps = round(example.sim_time / example.frame_dt) * native_substeps
            if previous_steps < len(phases):
                final_sample = min(previous_steps + native_substeps, len(phases)) - 1
                self.clock.fill_(max(0., phases[final_sample] - (substeps - 1) * dt))
            else:
                self.clock.fill_(final_clock)
        elif example.sim_time and dt != example.sim_dt and float(self.clock[0]) <= example.rot_end_time:
            # Newton evaluates the pin phase at the beginning of each step.
            # Keep the last applied sample fixed when the interval changes.
            self.clock.add_(dt - example.sim_dt)
        example.sim_dt = self.solver.dt = dt
        example.sim_substeps = substeps
        example.step()

    def _advance_locally(self, substeps):
        import numpy as np

        example = self.example
        before = example.sim_time
        interval = example.frame_dt / substeps
        phases, final_clock, native_substeps = self.native_pin_phases
        source_step = round(before / example.frame_dt) * native_substeps
        moving = source_step < len(phases)
        if moving:
            endpoint = min(source_step + native_substeps, len(phases)) - 1
            sample = np.float32(max(0., phases[endpoint] - (substeps - 1) * interval))
            samples = []
            for _ in range(substeps):
                samples.append(float(sample))
                sample += np.float32(interval)
        else:
            samples = [final_clock] * substeps
        pending = [(interval, sample) for sample in reversed(samples)]
        accepted = []
        while pending:
            dt, pin_sample = pending.pop()
            rewind = self._snapshot()
            self.clock.fill_(pin_sample)
            example.sim_substeps = 1
            example.sim_dt = self.solver.dt = dt
            try:
                example.simulate()
            except MixedStepRejected:
                self.last_rejected_diagnostic = self.solver.last_diagnostic
                self._record_rejected_frame()
                rewind()
                if (len(accepted) + len(pending) + 2 > self.maximum_substeps
                        or dt <= example.frame_dt / self.maximum_substeps):
                    raise
                self.local_refinements += 1
                # Align the last half with the original phase. The first
                # half advances the same pin path at its own endpoint.
                half = dt * .5
                pending.extend(((half, pin_sample),
                                (half, max(0., pin_sample - half) if moving else final_clock)))
            else:
                accepted.append(dt)
        example.sim_time = before + example.frame_dt
        return tuple(accepted)

    def _snapshot(self):
        example = self.example
        buffers = (example.state_0, example.state_1)
        native = [(view, view.clone()) for buffer in buffers for name in ('particle_q', 'particle_qd', 'particle_f')
                  if (value := getattr(buffer, name, None)) is not None
                  for view in (self.wp.to_torch(value),)]
        solver = self.solver
        # Substeps publish new history tensors. The top-level dictionary can
        # change during validation, so retain its independent mapping.
        baseline = (solver.history.copy(), solver.steps, solver.physical_time, solver.previous_dt,
                    solver.last_diagnostic)
        phase = self.clock.clone()
        sim_time, dt, substeps = example.sim_time, example.sim_dt, example.sim_substeps

        def restore():
            example.state_0, example.state_1 = buffers
            for target, value in native:
                target.copy_(value)
            solver.history, solver.steps, solver.physical_time, solver.previous_dt, solver.last_diagnostic = baseline
            solver.history = solver.history.copy()
            solver.invalidate_resident_state()
            self.clock.copy_(phase)
            example.sim_time, example.sim_dt, example.sim_substeps = sim_time, dt, substeps
            solver.dt = dt
        return restore

    def advance(self):
        self.last_rejected_diagnostic = None
        restore = self._snapshot()
        preferred = self._preferred_substeps()
        if self.split_rejected_interval:
            try:
                self.accepted_intervals = self._advance_locally(preferred)
            except MixedStepRejected:
                restore()
                self.uniform_fallbacks += 1
            except BaseException:
                restore()
                raise
            else:
                return self._record_accepted(len(self.accepted_intervals))
        for count in range(preferred, self.maximum_substeps + 1):
            try:
                self._advance(count)
            except MixedStepRejected:
                self.last_rejected_diagnostic = self.solver.last_diagnostic
                self._record_rejected_frame()
                restore()
                if count == self.maximum_substeps:
                    raise
                self.retries += 1
            except BaseException:
                restore()
                raise
            else:
                self.accepted_intervals = (self.example.sim_dt,) * count
                return self._record_accepted(count)

    def _record_accepted(self, count):
        self.frames_by_substeps[count] += 1
        self.frames_at_count = self.frames_at_count + 1 if count == self.last_count else 1
        self.last_count = count
        return count

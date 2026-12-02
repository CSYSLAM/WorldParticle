"""Vary the solver interval without changing the authored display interval."""
import torch

from .mixed_contact_runtime import MixedStepRejected


class ClothTwistFrameSteps:
    def __init__(self, example, solver, wp):
        if example.graph or example.model.body_count or solver.adaptive_stepper is not None:
            raise ValueError('Adaptive cloth frames require uncaptured particle-only stepping')
        self.example = example
        self.solver = solver
        self.wp = wp
        n = solver.scene.metadata['particle_count']
        self.mobile = solver.scene.movable[:n]
        self.clock = wp.to_torch(example.t)
        self.pin_speed = (float(wp.to_torch(example.roots_to_ps).norm(dim=-1).amax())
                          * abs(example.rot_angular_velocity))
        self.frames_by_substeps = {2: 0, 3: 0}
        self.retries = 0

    def _preferred_substeps(self):
        example = self.example
        velocity = self.wp.to_torch(example.state_0.particle_qd).norm(dim=-1)
        speed = float(torch.where(self.mobile, velocity, 0.).amax())
        if float(self.clock[0]) <= example.rot_end_time:
            speed = max(speed, self.pin_speed)
        # A speed forecast only chooses which certified step to try first.
        # Each actual proposal still spends the same full geometry envelope.
        limit = .9 * self.solver.oracle.motion_budget
        return 2 if speed * (example.frame_dt / 2) <= limit else 3

    def _advance(self, substeps):
        example = self.example
        dt = example.frame_dt / substeps
        if example.sim_time and dt != example.sim_dt and float(self.clock[0]) <= example.rot_end_time:
            # Newton evaluates the pin phase at the beginning of each step.
            # Keep the last applied sample fixed when the interval changes.
            self.clock.add_(dt - example.sim_dt)
        example.sim_dt = self.solver.dt = dt
        example.sim_substeps = substeps
        example.step()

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
        preferred = self._preferred_substeps()
        if preferred == 3:
            self._advance(3)
        else:
            restore = self._snapshot()
            try:
                self._advance(2)
            except MixedStepRejected:
                restore()
                self.retries += 1
                try:
                    self._advance(3)
                except MixedStepRejected:
                    restore()
                    raise
        accepted = self.example.sim_substeps
        self.frames_by_substeps[accepted] += 1
        return accepted

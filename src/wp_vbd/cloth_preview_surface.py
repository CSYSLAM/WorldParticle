"""Reconstruct and check the original display surface of a coarse cloth state."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .shell_crossing_guard import ShellCrossingGuard


class OriginalClothSurface:
    def __init__(self, *, rest, faces, pins, resolution, maximum_depth, frames, output, device, native,
                 linear_triangles=False, conforming=False):
        samples = 2 * (resolution - 1) + 1 if conforming else 50
        if rest.shape != (samples**2, 3):
            raise ValueError(f'Expected a complete {samples} by {samples} display mesh')
        if conforming:
            from .cloth_twist_preview import checkerboard_triangles

            if not linear_triangles or not np.array_equal(faces, checkerboard_triangles(samples)):
                raise ValueError('Conforming subdivision requires the matching checkerboard faces')
        self.resolution = resolution
        self.samples = samples
        self.native = native
        self.linear_triangles = linear_triangles
        self.conforming = conforming
        self.checked_frames = 0
        self.guard = ShellCrossingGuard(torch.as_tensor(faces, dtype=torch.long, device=device),
                                        maximum_depth, capture_cuda=str(device).startswith('cuda'))
        steps = torch.linspace(0., resolution - 1, samples, device=device, dtype=torch.float64)
        lower = steps.floor().long().clamp_max(resolution - 2)
        base = (lower[:, None] * resolution + lower).flatten()
        self.parents = torch.stack((base, base + 1, base + resolution, base + resolution + 1), dim=-1)
        vertical, horizontal = torch.meshgrid(steps - lower, steps - lower, indexing='ij')
        self.parent_weights = torch.stack(((1. - vertical) * (1. - horizontal), (1. - vertical) * horizontal,
                                         vertical * (1. - horizontal), vertical * horizontal), dim=-1).flatten(0, 1)
        if linear_triangles:
            v, u = vertical, horizontal
            zero = torch.zeros_like(v)
            first = torch.where((u >= v)[..., None], torch.stack((1. - u, u - v, zero, v), -1),
                                torch.stack((1. - v, zero, v - u, u), -1))
            second = torch.where((u + v <= 1.)[..., None], torch.stack((1. - u - v, u, v, zero), -1),
                                 torch.stack((zero, 1. - v, 1. - u, u + v - 1.), -1))
            even = ((lower[:, None] + lower[None]) % 2 == 0)[..., None]
            self.parent_weights = torch.where(even, first, second).flatten(0, 1)
        self.native_parent_weights = self.parent_weights.float()
        self.repair_trials = self.repaired_queries = 0
        self.separation_trials = self.separations_passed = 0
        self.refined_query_cache_hits = None
        output = Path(output)
        self.positions = np.lib.format.open_memmap(
            output / 'refined_particle_position.npy', mode='w+', dtype=np.float32, shape=(frames + 1, len(rest), 3))
        np.savez_compressed(output / 'refined_static.npz', rest=rest, faces=faces, pinned=pins)

    @torch.no_grad()
    def reconstruct(self, field, wp):
        return self.refine(wp.to_torch(field))

    def refine(self, field):
        if self.linear_triangles:
            return (field.float()[self.parents] * self.native_parent_weights[..., None]).sum(1).contiguous()
        coarse = field[:self.resolution**2].float().reshape(self.resolution, self.resolution, 3)
        grid = F.interpolate(coarse.permute(2, 0, 1)[None], (50, 50), mode='bilinear', align_corners=True)[0]
        return grid.permute(1, 2, 0).reshape(-1, 3).contiguous()

    def separate(self, scene, previous, pose, affected, peers):
        from .shell_crossing_separation import separating_axes

        count = self.resolution**2
        pair = self.guard.faces[torch.stack((affected, peers[affected]), dim=-1)]
        origin = self.refine(previous).double()[pair]
        axes = separating_axes(origin)
        axes = torch.cat((axes, -axes), dim=1)
        ahead, behind = torch.einsum('fac,fsvc->fasv', axes, origin).unbind(2)
        former = behind.amin(-1) - ahead.amax(-1)
        valid = (former > 1e-8) & (axes.square().sum(-1) > .5)
        closest, side = former.masked_fill(axes.square().sum(-1) <= .5, -torch.inf).max(-1, keepdim=True)
        retained = ~valid.any(-1, keepdim=True) & (closest >= -self.guard.maximum_depth)
        valid = valid | torch.zeros_like(valid).scatter(1, side, retained)
        inverse = scene.movable[:count] / scene.mass[:count].clamp_min(1e-20)
        index = torch.arange(len(pair), device=pose.device)
        current = pose.clone()
        maximum = .28 * scene.geometry_oracle.motion_budget
        for _ in range(6):
            points = self.refine(current).double()
            ahead, behind = torch.einsum('fac,fsvc->fasv', axes, points[pair]).unbind(2)
            front, front_id = ahead.max(-1)
            back, back_id = behind.min(-1)
            margin = (.00002 + front - back).clamp_min(0.)
            distance, axis = margin.masked_fill(~valid, torch.inf).min(-1)
            a = pair[index, 0, front_id[index, axis]]
            b = pair[index, 1, back_id[index, axis]]
            parents_a, parents_b = self.parents[a], self.parents[b]
            rows = current.new_zeros(len(pair), count)
            rows.scatter_add_(1, parents_a, -self.parent_weights[a].to(rows))
            rows.scatter_add_(1, parents_b, self.parent_weights[b].to(rows))
            motion = rows * inverse
            mobility = (motion * rows).sum(-1)
            impulse = distance.masked_fill(~torch.isfinite(distance), 0.) / mobility.clamp_min(1e-20)
            normal = axes[index, axis].to(rows)
            shift = (.80 * (motion.T @ (impulse[:, None] * normal))
                     / (motion.abs() > 1e-8).sum(0).clamp_min(1)[:, None])
            total = current[:count] + shift - pose[:count]
            current[:count] = pose[:count] + total * (maximum / total.norm(dim=-1, keepdim=True).clamp_min(maximum))
        return current

    @torch.no_grad()
    def admission(self, coarse_guard, *, cache_reconstructed=False, defer_reconstructed_decision=False):
        from .data import State

        prior_valid = coarse_guard.valid
        prior_transport = coarse_guard.crossing_transport_candidates
        self.guard.screen_endpoint_crossings = True
        refined_queries = OrderedDict() if cache_reconstructed else None
        if refined_queries is not None:
            self.guard._checked_poses = OrderedDict()
            self.refined_query_cache_hits = 0
        if defer_reconstructed_decision:
            self.deferred_reconstructed_queries = 0

        def reconstructed_for_query(points):
            # Only use immutable solver proposals here. Native Warp
            # endpoint storage can be updated without a Torch version change.
            if refined_queries is None or points.is_inference():
                return self.refine(points).double()
            key = (points.data_ptr(), points._version, points.shape, points.stride())
            if key in refined_queries:
                refined_queries.move_to_end(key)
                self.refined_query_cache_hits += 1
                return refined_queries[key][1]
            refined = self.refine(points).double()
            refined_queries[key] = points, refined
            if len(refined_queries) > 12:
                refined_queries.popitem(last=False)
            return refined

        def valid(points, *, native_float32=False):
            clear = prior_valid(points, native_float32=native_float32)
            if defer_reconstructed_decision and points.is_cuda and coarse_guard._recent_crossing is None:
                # Compute both exact verdicts before the caller reads their conjunction.
                reconstructed = reconstructed_for_query(points)
                peers = self.guard._checked_peers(reconstructed, False)
                self.deferred_reconstructed_queries += 1
                return clear & (~(peers >= 0).any())[None]
            if not bool(clear.all()):
                return clear
            return self.guard.valid(reconstructed_for_query(points))

        def shorter_transport(scene, reference, trial, **settings):
            yield from prior_transport(scene, reference, trial, **settings)
            if not settings.get('exhausted', False):
                return
            pose = trial.x[0]
            peers = self.guard._checked_peers(reconstructed_for_query(pose), False)
            affected = torch.where(peers >= 0)[0]
            if not 0 < len(affected) <= 96:
                return
            involved = self.guard.faces[torch.cat((affected, peers[affected]))].flatten()
            owners = self.parents[involved].flatten().unique()
            local = pose.new_zeros(len(pose)).index_fill(0, owners, 1.)
            adjoining = scene.triangles[(local[scene.triangles] > 0.).any(-1)].flatten()
            extended = pose.new_zeros(len(pose)).index_fill(0, adjoining, .5)
            field = (pose - reference.x[0]) * (local.maximum(extended) * scene.movable)[:, None]
            for fraction in (.5, .8, 1.):
                self.repair_trials += 1
                shortened = pose - fraction * field
                if bool(valid(shortened, native_float32=True).all()):
                    self.repaired_queries += 1
                    yield State(shortened[None], trial.q, trial.v, trial.omega, trial.history)
            self.separation_trials += 1
            separated = self.separate(scene, reference.x[0], pose, affected, peers)
            if bool(valid(separated, native_float32=True).all()):
                self.separations_passed += 1
                yield State(separated[None], trial.q, trial.v, trial.omega, trial.history)

        coarse_guard.valid = valid
        coarse_guard.crossing_transport_candidates = shorter_transport

    @torch.no_grad()
    def endpoint(self, index, particles, wp):
        refined = self.reconstruct(particles, wp)
        if not bool(self.guard.valid(refined.double()).all()):
            raise ValueError(f'Reconstructed original surface crosses its depth bound at frame {index}')
        self.positions[index] = refined.detach().cpu().numpy()
        self.checked_frames += 1
        if self.native is not None:
            wp.to_torch(self.native.particle_q).copy_(refined)

    def scalar_report(self):
        report = {'particles': self.samples**2, 'states_geometry_checked': self.checked_frames,
                'surface_kind': 'conforming_coarse_subdivision' if self.conforming else 'original_50_by_50',
                'interpolation': 'coarse_triangle_barycentric' if self.linear_triangles else 'bilinear',
                'maximum_endpoint_crossing_depth_m': self.guard.maximum_depth,
                'crossing_graph_replays': self.guard.graph_replays,
                'crossing_capture_error': self.guard.capture_error,
                'fine_contact_repair_trials': self.repair_trials,
                'fine_contact_repair_passed_geometry': self.repaired_queries,
                'fine_contact_separation_trials': self.separation_trials,
                'fine_contact_separations_passed_geometry': self.separations_passed,
                'positions': 'refined_particle_position.npy', 'topology': 'refined_static.npz',
                'terminal_velocity': 'refined_final_particle_velocity.npy'}
        if self.refined_query_cache_hits is not None:
            report['refined_query_cache_hits'] = self.refined_query_cache_hits
        if hasattr(self, 'deferred_reconstructed_queries'):
            report['deferred_reconstructed_queries'] = self.deferred_reconstructed_queries
        return report

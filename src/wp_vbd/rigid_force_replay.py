"""CUDA replay for fixed-witness rigid contact forces and row checks."""
from collections import OrderedDict
from dataclasses import replace

import torch

from .rigid_contact_rows import _evaluate_forces


class RigidForceReplay:
    def __init__(self):
        self.entries = OrderedDict()
        self.hits = self.captures = self.evictions = 0

    def __call__(self, position, rotation, previous_position, previous_rotation, body_com, point_local,
                 offset_local, normal, depth, surface_velocity, context, previous_points):
        if (not position.is_cuda or torch.is_grad_enabled() or not depth.numel()
                or previous_points is None or torch.cuda.is_current_stream_capturing()):
            return _evaluate_forces(position, rotation, previous_position, previous_rotation, body_com,
                                    point_local, offset_local, normal, depth, surface_velocity, context,
                                    previous_points)
        batched = (position, rotation, previous_position, previous_rotation, depth, context.material,
                   context.rho_n, context.rho_t, context.damping, context.mu, context.dual,
                   context.friction_c0, context.friction_epsilon, *previous_points)
        shared = (body_com, point_local, offset_local, normal, surface_velocity)
        values = tuple(value.movedim(1, 0) for value in batched) + shared
        count = depth.shape[1]
        rows = 64 * ((count + 63) // 64)
        current = torch.cuda.current_stream(position.device)
        key = (position.device, current.cuda_stream, rows, context.dt, context.mode,
               tuple((value.shape[1:], value.dtype) for value in values))
        if key not in self.entries:
            if len(self.entries) >= 8:
                current.synchronize()
                self.entries.popitem(last=False)
                self.evictions += 1
            buffers = tuple(value.new_zeros((rows, *value.shape[1:])) for value in values)
        else:
            self.entries.move_to_end(key)
            buffers, output, graph = self.entries[key]
            self.hits += 1
        # Copy all live witness fields together. Padding stays row-local and
        # the graph still owns its staging buffers for their entire lifetime.
        destinations = [buffer[:count] for buffer in buffers[:len(values)]]
        torch._foreach_copy_(destinations, values)
        if key not in self.entries:
            position, rotation, previous_position, previous_rotation, depth, material, rho_n, rho_t, damping, mu, dual, friction_c0, epsilon, old_skeleton, old_surface = (
                buffer.movedim(0, 1) for buffer in buffers[:len(batched)])
            body_com, point_local, offset_local, normal, surface_velocity = buffers[len(batched):]
            static_context = replace(context, material=material, rho_n=rho_n, rho_t=rho_t, damping=damping,
                                     mu=mu, dual=dual, friction_c0=friction_c0, friction_epsilon=epsilon)
            inputs = (position, rotation, previous_position, previous_rotation, body_com, point_local,
                      offset_local, normal, depth, surface_velocity, static_context, (old_skeleton, old_surface))
            pair_sign = normal.new_tensor([-1., 1.])
            stream = torch.cuda.Stream(device=position.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                _evaluate_forces(*inputs, pair_sign=pair_sign)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = _evaluate_forces(*inputs, pair_sign=pair_sign)
            current.wait_stream(stream)
            self.entries[key] = ((*buffers, pair_sign), output, graph)
            self.captures += 1
        graph.replay()
        # Every wrench and validity predicate belongs to its source row.
        # Copy the live rows so the next replay cannot change this result.
        return {name: field[:, :count].clone() for name, field in output.items()}

    def report(self):
        return dict(hits=self.hits, captures=self.captures, evictions=self.evictions)

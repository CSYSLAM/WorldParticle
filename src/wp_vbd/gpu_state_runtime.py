"""Owned resident state with explicit native-compatible quantization.

Callers must invalidate on resets/teleports of dynamic bodies. Kinematic
commands and fixed particle pins are refreshed from native input each read.
The cache is published only after a complete accepted interval succeeds.
"""
import torch

from .data import State
from . import math3d as so3
from .native_array import native_tensor


class GPUState:
    def __init__(self, scene, *, precision='native_compatible_quantization'):
        if precision not in ('native_compatible_quantization', 'resident_fp64'):
            raise ValueError('Explicit resident precision contract required')
        self.scene = scene
        self.precision = precision
        self.fixed = scene.fixed_particle_ids
        n,b = scene.metadata['particle_count'],scene.metadata['body_count']
        self.prescribed = torch.where(~scene.movable[n:n+b])[0]
        self.native_owner = None
        self.state = None
        self.hits = self.misses = self.publications = 0

    def invalidate(self):
        self.native_owner = self.state = None

    def publish(self, native, value):
        scene = self.scene
        n, b = scene.metadata['particle_count'], scene.metadata['body_count']
        if self.precision == 'resident_fp64':
            state = value.detach()
        else:
            # Reproduce the old native write -> read quantization and COM
            # conversion, including normalization *after* FP32 q rounding.
            x, q, v, omega = value.x.detach().clone(), value.q.detach().clone(), value.v.detach().clone(), value.omega.detach().clone()
            if n:
                x[:, :n] = value.x[:, :n].float().double()
                v[:, :n] = value.v[:, :n].float().double()
            if b:
                sl = slice(n, n+b)
                origin = value.x[:, sl] - so3.rotate(value.q[:, sl], scene.body_com[sl])
                q[:, sl] = so3.normalize(value.q[:, sl].float().double())
                x[:, sl] = origin.float().double() + so3.rotate(q[:, sl], scene.body_com[sl])
                v[:, sl] = value.v[:, sl].float().double()
                omega[:, sl] = value.omega[:, sl].float().double()
            state = State(x, q, v, omega, value.history)
        self.native_owner, self.state = native, state
        self.publications += 1

    def read(self, native, wp, history):
        if native is not self.native_owner or self.state is None:
            self.misses += 1
            return None
        scene, source = self.scene, self.state
        n, b = scene.metadata['particle_count'], scene.metadata['body_count']
        fixed = self.fixed
        x, q, v, omega = source.x, source.q, source.v, source.omega
        if len(fixed):
            x = x.index_copy(1, fixed, native_tensor(wp, native.particle_q)[fixed].double()[None])
            v = v.index_copy(1, fixed, native_tensor(wp, native.particle_qd)[fixed].double()[None])
        if b:
            indices = self.prescribed
            if len(indices):
                pose = native_tensor(wp, native.body_q)[indices].double()
                rotation = so3.normalize(pose[:, 3:])
                target = n+indices
                x = x.index_copy(1, target, (pose[:, :3]+so3.rotate(rotation, scene.body_com[target]))[None])
                q = q.index_copy(1, target, rotation[None])
                speed = native_tensor(wp, native.body_qd)[indices].double()
                v = v.index_copy(1, target, speed[None, :, :3])
                omega = omega.index_copy(1, target, speed[None, :, 3:])
        self.hits += 1
        return State(x, q, v, omega, history)

    def report(self):
        return dict(precision=self.precision, hits=self.hits, misses=self.misses, publications=self.publications,
                    scope='Owned dynamic states; explicit invalidation on reset; prescribed inputs refreshed')

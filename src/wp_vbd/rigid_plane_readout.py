"""Learned normal response on the invariant subspace of centered plane impacts."""

import torch
from torch import nn

from . import math3d as so3
from .data import State


class RigidPlaneReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.rate = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer('domain_min', torch.zeros(5, 4, dtype=torch.float64))
        self.register_buffer('domain_max', torch.zeros(5, 4, dtype=torch.float64))
        self.register_buffer('trained_dt', torch.zeros((), dtype=torch.float64))

    def covers(self, size, coefficients, kind, dt):
        features = torch.cat((size[..., None], coefficients.expand(*size.shape, 3)), -1)
        low, high = self.domain_min[kind], self.domain_max[kind]
        return ((features >= low - 1e-6) & (features <= high + 1e-6)).all(-1) & ((self.trained_dt - dt).abs() < 1e-9)

    def forward(self, gap, speed, acceleration, size, coefficients, kind, dt):
        """Predict normal contact impulse over a ballistic interval."""
        scale = (size * acceleration.abs()).sqrt().clamp_min(.1)
        free_speed = speed + dt * acceleration
        free_gap = gap + dt * free_speed
        features = torch.stack((torch.asinh(gap / (dt * scale)), speed / scale,
                                torch.asinh(free_gap / (dt * scale)), *coefficients.expand(*gap.shape, 3).unbind(-1),
                                size.log(), torch.full_like(gap, 500 * dt)), -1)
        features = torch.cat((features, kind.expand(*features.shape[:-1], 5)), -1)
        fraction = 1.25 * self.rate(features.to(self.rate[0].weight)).squeeze(-1).sigmoid().to(gap)
        velocity = free_speed + (free_gap < 0.) * (-free_speed).clamp_min(0.) * fraction
        # The support distance is geometric. One unilateral bound prevents
        # crossing the plane, independent of the learned impulse magnitude.
        position = (gap + dt * velocity).clamp_min(0.)
        velocity = torch.where(position > 0., velocity, velocity.clamp_min(0.))
        return position, velocity


class RigidPlaneGeometry:
    """Conservative geometry witness for a centered body and one infinite plane."""

    @staticmethod
    def static_plane(model, newton):
        import numpy as np

        collidable = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        static = np.flatnonzero(collidable & (model.shape_body.numpy() < 0))
        if (len(static) == 1 and model.shape_type.numpy()[static[0]] == int(newton.GeoType.PLANE)
                and np.all(model.shape_scale.numpy()[static[0], :2] == 0.)):
            return int(static[0])
        return None

    def __init__(self, model, scene, newton):
        import numpy as np

        self.scene = scene
        shape_type, owner, scale, pose = (getattr(model, name).numpy() for name in
                                         ('shape_type', 'shape_body', 'shape_scale', 'shape_transform'))
        collidable = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        plane = self.static_plane(model, newton)
        if plane is None:
            raise ValueError('Plane readout requires one infinite static collision plane')
        self.plane = plane
        types = [int(getattr(newton.GeoType, name)) for name in ('SPHERE', 'CAPSULE', 'ELLIPSOID', 'CYLINDER', 'BOX')]
        center = model.body_com.numpy()
        dynamic = model.body_flags.numpy() == int(newton.BodyFlags.DYNAMIC)
        margin = model.shape_margin.numpy()
        eligible = np.zeros(scene.n, dtype=bool)
        dimensions = np.ones((scene.n, 3), dtype=np.float64)
        orientation = np.tile([0., 0., 0., 1.], (scene.n, 1))
        kind = np.zeros(scene.n, dtype=np.int64)
        coefficients = np.zeros((scene.n, 3), dtype=np.float64)
        ke, kd, mu = (getattr(model, name).numpy() for name in ('shape_material_ke', 'shape_material_kd', 'shape_material_mu'))
        for body in range(scene.world):
            shapes = np.flatnonzero(collidable & (owner == body))
            if not dynamic[body] or len(shapes) != 1:
                continue
            i = int(shapes[0])
            if (shape_type[i] not in types or margin[i] + margin[plane] != 0.
                    or np.linalg.norm(pose[i, :3] - center[body]) > 1e-7):
                continue
            eligible[body] = ke[i] > 0. and ke[plane] > 0.
            dimensions[body], orientation[body] = scale[i], pose[i, 3:]
            kind[body] = types.index(int(shape_type[i]))
            coefficients[body] = (.5 * (ke[plane] + ke[i]), .5 * (kd[plane] + kd[i]), np.sqrt(mu[plane]*mu[i]))
        tensor = scene.rest_x.new_tensor
        self.eligible = torch.as_tensor(eligible,device=scene.device) & scene.movable
        self.size, self.shape_rotation, self.coefficients = map(tensor,(dimensions,orientation,coefficients))
        self.kind = torch.as_tensor(kind,device=scene.device)
        self.type_features = torch.nn.functional.one_hot(self.kind,5).to(scene.rest_x)
        self.normal = so3.rotate(so3.normalize(tensor(pose[plane,3:])),tensor([0.,0.,1.]))
        self.level = tensor(pose[plane,:3]) @ self.normal

    def normal_coordinates(self, state):
        local_normal = so3.rotate(so3.conjugate(so3.multiply(state.q,self.shape_rotation)),self.normal.expand_as(state.x))
        absolute = local_normal.abs()
        axial = absolute[...,2].clamp_max(1.)
        a,b,_ = self.size.unbind(-1)
        extents = torch.stack((a.expand_as(axial),a + b*axial,(local_normal*self.size).norm(dim=-1),
                               b*axial + a*(1.-axial.square()).clamp_min(0.).sqrt(),(absolute*self.size).sum(-1)),-1)
        support = extents.gather(-1,self.kind.expand(*axial.shape)[...,None]).squeeze(-1).clamp_min(1e-6)
        axial_alignment = absolute[..., :2].amax(-1) <= 1e-7
        face_alignment = absolute.sort(dim=-1).values[..., 1] <= 1e-7
        aligned = (self.kind == 0) | torch.where((self.kind == 1) | (self.kind == 3),
                                                 axial_alignment, face_alignment)
        return state.x @ self.normal - self.level - support,state.v @ self.normal,support,aligned

    def material(self, dt):
        ke,kd,mu = self.coefficients.unbind(-1)
        mass = self.scene.mass.clamp_min(1e-12)
        return torch.stack((torch.log1p(ke*dt**2/mass),torch.log1p(kd*dt/mass),mu),-1)

    def propose(self, head, start, general_endpoint, force, torque, dt, contacts, depth):
        scene = self.scene
        gap,speed,size,aligned = self.normal_coordinates(start)
        acceleration = scene.gravity + force / scene.mass.clamp_min(1e-12)[None,:,None]
        normal_acceleration = acceleration @ self.normal
        tangent_speed = start.v - speed[...,None]*self.normal
        tangent_acceleration = acceleration - normal_acceleration[...,None]*self.normal
        mask = self.eligible & aligned & (tangent_speed.norm(dim=-1)<=1e-6) & (start.omega.norm(dim=-1)<=1e-6)
        mask = mask & (tangent_acceleration.norm(dim=-1)<=1e-6) & (torque.norm(dim=-1)<=1e-8)
        coefficients = self.material(dt)
        mask = mask & head.covers(size, coefficients, self.kind, dt)
        new_gap,rate = head(gap,speed,normal_acceleration,size,coefficients,self.type_features,dt)
        delta = (new_gap-gap)[...,None]*self.normal
        travel = scene.geometry_oracle.motion(start,general_endpoint)[1]
        sweep = torch.maximum(travel,delta.norm(dim=-1))
        # Expanded collision witnesses may be speculative. Exclude any
        # non-plane pair that either proposal can bring into contact.
        plane_row = (contacts.shapes==self.plane).any(-1)
        conflict = ~plane_row & (depth + sweep[:,contacts.owners].sum(-1) + 1e-6 >= 0.)
        conflict = conflict | (plane_row & (contacts.surface_velocity.abs().amax(-1) > 0.))
        counts = torch.stack((conflict, plane_row.expand_as(conflict)), -1).long()
        owners = contacts.owners.flatten()
        incident = counts.new_zeros((*mask.shape, 2)).index_add(1, owners, counts.repeat_interleave(2, dim=1))
        blocked, plane_count = incident.unbind(-1)
        crosses_plane = gap + dt * (speed + dt * normal_acceleration) < 0.
        # Require a native witness before responding to contact. The query
        # respects filters and collision groups even for coincident geometry.
        mask = mask & (blocked==0) & (~crosses_plane | (plane_count>0))
        mask = mask & (delta.norm(dim=-1)<=scene.geometry_oracle.motion_budget)
        x = torch.where(mask[...,None],start.x+delta,general_endpoint.x)
        q = torch.where(mask[...,None],start.q,general_endpoint.q)
        velocity = torch.cat((rate[...,None]*self.normal,torch.zeros_like(start.omega)),-1)
        return State(x,q,general_endpoint.v,general_endpoint.omega),velocity,mask,mask & crosses_plane

"""Owned FREE/ROD COM scene with material relations and fresh shape contacts."""
from types import SimpleNamespace

import numpy as np
import torch

from .rigid_contact_scene import RigidContactScene
from .rod_adapter import export_model as export_rods
from .unified_graph import build_topology

CONTRACT = 'rod_shape_contact_com_v40'


def export_model(model, configuration, identifier, newton, dt, device='cpu'):
    if configuration.get('rigid_contact_history'):
        raise ValueError('Cross-step contact cache needs its explicit history contract')
    if np.any(model.body_flags.numpy() != int(newton.BodyFlags.DYNAMIC)):
        raise ValueError('Proxy/flagged kinematic ownership needs its explicit adapter')
    allowed = [int(getattr(newton.GeoType, key)) for key in
               ('PLANE', 'SPHERE', 'BOX', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID')]
    if np.any(~np.isin(model.shape_type.numpy(), allowed)):
        raise ValueError('First rod/contact path admits analytic shapes only')
    rod, rod_metadata = export_rods(model, configuration, identifier, newton, dt)
    for name in ('joint_stiffness', 'rod_damping', 'rod_dahl_eps', 'rod_dahl_tau'):
        if not np.isfinite(rod[name]).all() or np.any(rod[name] < 0):
            raise ValueError('Finite nonnegative rod material required: '+name)
    values = {key: getattr(model, native).numpy().copy() for key, native in
              (('mass', 'body_mass'), ('inertia', 'body_inertia'), ('inverse_inertia', 'body_inv_inertia'),
               ('inverse_mass', 'body_inv_mass'), ('body_com', 'body_com'), ('rest_pose', 'body_q'))}
    values['gravity'] = rod['gravity']; values['reference_length'] = rod['reference_length']
    bounds = np.zeros(model.body_count, np.float64)
    for body, transform, radius, margin in zip(model.shape_body.numpy(), model.shape_transform.numpy(),
                                              model.shape_collision_radius.numpy(), model.shape_margin.numpy()):
        if body >= 0:
            bounds[body] = max(bounds[body], np.linalg.norm(transform[:3]-values['body_com'][body])+radius+margin)
    values['body_radius'] = bounds
    alpha = configuration.get('rigid_avbd_contact_alpha')
    if alpha is None: alpha = configuration.get('rigid_avbd_alpha') or 0.
    metadata = {**rod_metadata, 'contract': CONTRACT, 'history_contract': 'rod_contact_transaction_v40',
                'body_position_representation': 'com', 'contact_alpha': alpha,
                'friction_epsilon': configuration['friction_epsilon'],
                'contacts': 'fresh_analytic_rigid_shape', 'cross_step_contact_history': False,
                'scope': 'FREE/ROD forest and owned analytic contacts; no retained collision cache, finite non-ROD joints or external ownership.'}
    return RodContactScene(values, metadata, rod, device)


class RodContactScene(RigidContactScene):
    def __init__(self, values, metadata, rod, device='cpu'):
        integer = {'joints', 'source_joint_ids', 'object_id'}
        keys = ('joints', 'source_joint_ids', 'object_id', 'anchor_p', 'anchor_c', 'anchor_qp', 'anchor_qc',
                'rod_rest_bend', 'rod_rest_twist', 'joint_stiffness', 'rod_damping',
                'rod_dahl_eps', 'rod_dahl_tau', 'rod_inverse_mass', 'rod_inverse_inertia')
        self.rod = SimpleNamespace(**{key: torch.as_tensor(rod[key], device=device,
                                     dtype=torch.long if key in integer else torch.float64) for key in keys})
        super().__init__(values, metadata, device)
        self._prepare_forest()

    def _prepare_forest(self):
        parents = list(range(self.n)); incoming = set()
        for parent, child in self.rod.joints.cpu().tolist():
            if child in incoming or parent == child:
                raise ValueError('ROD material prefix requires a directed forest')
            incoming.add(child); parents[child] = parent
        for node in range(self.n):
            seen = set(); current = node
            while parents[current] != current:
                if current in seen: raise ValueError('Cyclic rod material modes require a separate cyclic basis')
                seen.add(current); current = parents[current]
        self.rod_parent = torch.tensor(parents, device=self.device)
        ancestors = self.rod_parent; self.rod_prefix_ancestors = []
        for _ in range(max(1, (self.n-1).bit_length())):
            self.rod_prefix_ancestors.append(ancestors)
            ancestors = ancestors[ancestors]
        if bool((~self.movable[self.rod.joints[:, 1]]).any()):
            raise ValueError('A prescribed interior/terminal rod body needs a two-boundary material basis')

    def all_relations(self, owners, active):
        kinds = torch.cat((torch.full((len(owners),), 7, device=self.device, dtype=torch.long),
                           torch.full((len(self.rod.joints),), 4, device=self.device, dtype=torch.long)))
        material = (self.rod.joint_stiffness+self.rod.rod_damping).sum(-1) > 0
        return torch.cat((owners, self.rod.joints)), kinds, torch.cat((active, material))

    def update_graph(self, owners, active):
        self.kind = torch.full_like(self.kind, 3); self.kind[-1] = 2
        self.object_id = torch.cat((self.rod.object_id, self.rod.object_id.new_tensor([int(self.rod.object_id.max())+1])))
        owners, kinds, enabled = self.all_relations(owners, active)
        signature = (tuple(map(tuple, owners.tolist())), tuple(enabled.tolist()))
        if self._graph_signature == signature: return
        self._graph_signature = signature; self.topology_generation += 1
        graph = build_topology(self.kind, self.movable, self.object_id, torch.nn.functional.pad(owners, (0, 2), value=-1),
                               kinds, potential_active=enabled, generation=self.topology_generation)
        self.layout = graph.layout; self.layout.legacy_kind = torch.where(kinds == 7, 6, 3)
        self.interaction_id = graph.interaction_id
        self.interaction_entities = [torch.where(self.interaction_id == key)[0] for key in torch.unique(self.interaction_id).tolist()]
        for key in ('_protected_topology', '_hierarchy_plans', '_transport_plans', '_vector_active_components', '_hierarchy_material_masks'):
            if hasattr(self, key): delattr(self, key)

    def initial_state(self, model, wp):
        from .rod_contact_system import initial_history
        from .data import State
        state = super().initial_state(model, wp)
        return State(state.x, state.q, state.v, state.omega, initial_history(self, state))

"""Shared typed graph preconditioner for an implicit dynamics residual."""

import torch
from torch import nn


class ResidualOptimizer(nn.Module):
    """Predict a positive local and graph preconditioner at each iterate."""

    def __init__(self, width=64, *, history_response=False, history_preconditioner=False,
                 fixed_relation_slots=False):
        super().__init__()
        if history_preconditioner and not history_response:
            raise ValueError('The history preconditioner requires the history readout')
        self.history_preconditioner = history_preconditioner
        self.fixed_relation_slots = fixed_relation_slots
        self.node = nn.Embedding(4, width)
        self.kind = nn.Embedding(16, width)
        self.encode = nn.Linear(12, width)
        self.relation = nn.Sequential(nn.Linear(width + 5, width), nn.SiLU(), nn.Linear(width, width))
        self.node_gain = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.relation_gain = nn.Linear(width, 1)
        self.history_gain = nn.Linear(2 * width, 2) if history_response else None
        nn.init.normal_(self.node_gain[-1].weight, std=.01)
        nn.init.zeros_(self.node_gain[-1].bias)
        nn.init.normal_(self.relation_gain.weight, std=.01)
        nn.init.constant_(self.relation_gain.bias, -4.)
        if self.history_gain is not None:
            self.reset_history_gain()

    def reset_history_gain(self):
        nn.init.zeros_(self.history_gain.weight)
        # A small positive coefficient starts near the model without history
        # and still has a nonzero derivative under the positive parameterization.
        nn.init.constant_(self.history_gain.bias, -4. if self.history_preconditioner else 0.)

    def step_features(self, scene, reference):
        """Features that are constant across the learned iterations of one step."""
        units = reference.new_tensor([scene.length] * 3 + [1.] * 3)
        return units, torch.log1p(scene.mass), self.node(scene.kind)[None]

    def forward(self, scene, residual, physical, inverse, relation, previous_residual,
                accepted_displacement, feedback, dt, *, step_features=None):
        # Force and displacement are paired in work-conjugate coordinates.
        if step_features is None or any(value.device != residual.device for value in step_features):
            step_features = self.step_features(scene, residual)
        units, log_mass, node_embedding = step_features
        if units.dtype != residual.dtype:
            units = residual.new_tensor([scene.length] * 3 + [1.] * 3)
        normalized = physical / units
        previous = -(inverse @ previous_residual[..., None]).squeeze(-1) / units
        travel = accepted_displacement / units
        features = torch.stack((
            normalized[..., :3].square().sum(-1),
            normalized[..., 3:].square().sum(-1),
            previous[..., :3].square().sum(-1),
            previous[..., 3:].square().sum(-1),
            travel[..., :3].square().sum(-1),
            travel[..., 3:].square().sum(-1),
            (normalized[..., :3] * previous[..., :3]).sum(-1),
            (normalized[..., 3:] * previous[..., 3:]).sum(-1),
            (normalized[..., :3] * travel[..., :3]).sum(-1),
            (normalized[..., 3:] * travel[..., 3:]).sum(-1),
            log_mass.expand_as(feedback),
            feedback,
        ), -1)
        latent = node_embedding + self.encode(torch.asinh(features * 10).to(self.encode.weight.dtype))
        # Zero-weight relations remain present in the physical query and
        # acceptance checks. They carry no neural message or graph action.
        active_rows = (relation[..., 27] > 0).any(0)
        layout = scene.layout
        if self.fixed_relation_slots and not torch.is_grad_enabled():
            # Fixed-shape inference keeps contact slots in order and clears
            # unused rows before arithmetic, including stale NaN features.
            relation = torch.where(active_rows[None, :, None], relation, 0.)
            incidence = layout.incidence
            relation_kind = layout.relation_kind
        else:
            selected = torch.where(active_rows)[0]
            relation = relation[:, selected]
            incidence = layout.incidence[selected]
            relation_kind = layout.relation_kind[selected]
        ids = incidence.clamp_min(0)
        members = incidence >= 0
        mobile = members & scene.movable[ids]
        mobile_count = mobile.sum(-1)
        count = mobile_count.clamp_min(1)[None, :, None]
        flat_ids = ids.flatten()
        active = relation[..., 27:28].clamp(0, 1)
        shape = relation[..., :9].square().sum(-1)
        rate = relation[..., 18:27].square().sum(-1)
        parameters = relation[..., 9:18].sum(-1)
        row_input = torch.stack((shape, rate, parameters, mobile_count.expand_as(shape) / 4,
                                 shape.new_full(shape.shape, dt)), -1)
        summed = (latent[:, ids] * mobile[None, :, :, None]).sum(2)
        rows = self.relation(torch.cat((summed / count + self.kind(relation_kind)[None],
                                        torch.asinh(row_input).to(latent.dtype)), -1))
        signal = (active.to(rows.dtype) * rows)[:, :, None, :] * mobile[None, :, :, None]
        pooled = torch.zeros_like(latent).index_add(1, flat_ids, signal.flatten(1, 2))
        degree = active.new_zeros(len(active), scene.n, 1).index_add(
            1, flat_ids, (active[:, :, None, :] * mobile[None, :, :, None]).flatten(1, 2))
        local = torch.cat((latent, pooled / degree.to(pooled.dtype).clamp_min(1)), -1)
        gain = .1 + 1.8 * torch.sigmoid(self.node_gain(local))

        # B is the degree-normalized, per-relation centering operator. This
        # adds -S B^T W B S r to the local descent direction, with W >= 0.
        # Average xyz diagonals within each block to preserve rotation symmetry.
        diagonal = inverse.diagonal(dim1=-2, dim2=-1).unflatten(-1, (2, 3)).mean(-1)
        scale = diagonal.clamp_min(1e-30).sqrt().repeat_interleave(3, dim=-1) * scene.dof
        normalization = degree.clamp_min(1).rsqrt()
        whitened = scale * residual * normalization
        slots = whitened[:, ids] * mobile[None, :, :, None]
        centered = (slots - slots.sum(2, keepdim=True) / count[:, :, None, :]) * mobile[None, :, :, None]
        weighted = centered * (active * torch.sigmoid(self.relation_gain(rows)))[:, :, None, :]
        graph = torch.zeros_like(residual).index_add(1, flat_ids, weighted.flatten(1, 2))
        update = gain * physical - scale * normalization * graph
        if self.history_gain is None:
            return update

        if self.history_preconditioner:
            # Use history as two rank-one directions in work-conjugate
            # coordinates. Nonnegative gains give nonpositive residual work
            # for every node and no history motion at a solved node.
            to_whitened = units * scene.dof / scale.clamp_min(1e-15)
            history = torch.stack((previous, travel), dim=-1) * to_whitened[..., None]
            motion_scale = (normalized * to_whitened).square().sum(-1, keepdim=True)[..., None]
            length = (history.square().sum(-2, keepdim=True) + motion_scale + 1e-20).sqrt()
            directions = history / length
            work_residual = scale * residual
            projections = (directions * work_residual[..., None]).sum(-2)
            gains = .25 * torch.sigmoid(self.history_gain(local))
            correction = -scale * (directions * (gains * projections)[..., None, :]).sum(-1)
            return update + correction

        # Read vector history in the current motion units. Each history
        # direction vanishes with the local residual scale, including in an
        # exactly solved component with a nonzero previous accepted step.
        magnitude = torch.linalg.vector_norm(normalized, dim=-1, keepdim=True)
        history = torch.stack((previous, travel), dim=-1)
        history_norm = (history.square().sum(-2, keepdim=True) + magnitude[..., None].square() + 1e-20).sqrt()
        coefficients = self.history_gain(local).tanh().unsqueeze(-2)
        response = ((history / history_norm * coefficients).sum(-1) * magnitude) * units * scene.dof

        # The learned history may oppose the current descent direction. It
        # can spend at most half the descent of the preconditioned proposal.
        # The nonlinear merit and path checks still govern the accepted step.
        budget = (-(residual * update).sum((1, 2))).clamp_min(0) * .5
        uphill = (residual * response).sum((1, 2))
        limited = uphill > budget
        one = torch.ones_like(budget)
        denominator = torch.where(limited, uphill, one).clamp_min(torch.finfo(budget.dtype).eps ** 2)
        factor = torch.where(limited, budget, one) / denominator
        return update + factor[:, None, None] * response

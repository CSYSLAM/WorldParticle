"""Causal, restartable latent dynamics on accepted physical states only.

History is carried by State, never a per-scene mutable cache. Physical
backends see their original history contract through physical_view().
"""
import math

import torch
from torch import nn

from .data import State

PREFIX = '_learned_time_'
KEYS = frozenset(PREFIX + name for name in ('tokens', 'age', 'valid'))
ANALYTIC_BRANCH = '_learned_route_analytic'
CONTACT_RETRY_STEPS = '_learned_route_contact_retry'
CONTACT_STREAK = '_learned_route_contact_streak'
GRASP_OWNER = '_learned_route_grasp_owner'
GRASP_LOCAL_CENTER = '_learned_route_grasp_center'
ROUTE_KEYS = frozenset((ANALYTIC_BRANCH, CONTACT_RETRY_STEPS, CONTACT_STREAK, GRASP_OWNER, GRASP_LOCAL_CENTER))


def split_history(state):
    history = state.history or {}
    found = {key for key in history if key.startswith(PREFIX)}
    if found and found != KEYS:
        raise ValueError('Complete learned temporal history must be restored; partial/unknown fields are invalid')
    if not found and not ROUTE_KEYS.intersection(history):
        return state, {}
    physical = {key: value for key, value in history.items() if key not in KEYS and key not in ROUTE_KEYS}
    return State(state.x, state.q, state.v, state.omega, physical or None), {key: history[key] for key in found}


def physical_view(state):
    return split_history(state)[0]


class CausalRead(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, query, past, mask):
        # Query is the present only. Every key is either accepted past or
        # present; no unknown future slot or stochastic sampling at inference.
        rows, slots, width = past.shape
        q = self.query(self.norm(query)).reshape(rows, 1, self.heads, width // self.heads).transpose(1, 2)
        k, v = self.key_value(self.norm(past)).reshape(rows, slots, 2, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        from .attention import scaled_attention
        value = scaled_attention(q, k, v, mask[:, None, None, :])
        query = query + self.out(value.transpose(1, 2).reshape(rows, width))
        return query + self.ff(query)


class TemporalDynamics(nn.Module):
    def __init__(self, width=648, hidden=128, slots=8, history_noise=.03):
        super().__init__()
        if hidden % 4 or slots < 1 or not math.isfinite(history_noise) or history_noise < 0:
            raise ValueError('Four-head temporal width, positive history length and finite nonnegative noise required')
        self.hidden, self.slots, self.history_noise = hidden, slots, float(history_noise)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.SiLU())
        self.time = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, hidden))
        # Material, excitation and dt are typed physical features. Actuation
        # also enters through the shared spatial latent's drive relations.
        self.condition = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.reads = nn.ModuleList([CausalRead(hidden), CausalRead(hidden)])
        self.output = nn.Linear(hidden, 2 * width)
        self.norm = nn.LayerNorm(width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def initial(self, state):
        b, n = state.x.shape[:2]
        history_device = getattr(getattr(self, 'cuda_replay', None), 'history_device', state.x.device)
        options = dict(device=history_device, dtype=self.output.weight.dtype)
        return {PREFIX + 'tokens': torch.zeros(b, n, self.slots, self.hidden, **options),
                PREFIX + 'age': torch.zeros(b, self.slots, **options),
                PREFIX + 'valid': torch.zeros(b, self.slots, device=history_device, dtype=torch.bool)}

    def prepare(self, state, history):
        if not history:
            return self.initial(state)
        b, n = state.x.shape[:2]
        expected = {PREFIX + 'tokens': (b, n, self.slots, self.hidden),
                    PREFIX + 'age': (b, self.slots), PREFIX + 'valid': (b, self.slots)}
        if set(history) != KEYS or any(history[key].shape != shape for key, shape in expected.items()):
            raise ValueError('Learned temporal state shape/version does not match model and physical nodes')
        history_device = getattr(getattr(self, 'cuda_replay', None), 'history_device', state.x.device)
        if history[PREFIX + 'valid'].dtype != torch.bool or any(v.device != history_device for v in history.values()):
            raise ValueError('Learned history must use the configured device and a boolean mask')
        return history

    def forward(self, latent, features, state, dt, history):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Actual positive physical dt is required')
        history = self.prepare(state, history)
        features = features.nodes, features.strain_nodes, features.volume_nodes
        values = (latent, *features, *(history[PREFIX + name] for name in ('tokens', 'age', 'valid')))
        replay = getattr(self, 'cuda_replay', None)
        if replay is None:
            modified, tokens, age, valid = self._forward(dt, *values)
        else:
            modified, tokens, age, valid = replay(dt, *values)
        return modified, {PREFIX + 'tokens': tokens, PREFIX + 'age': age, PREFIX + 'valid': valid}

    def _forward(self, dt, latent, nodes, strain, volume, old_tokens, old_age, old_valid):
        current = self.project(latent)
        b, n, width = current.shape
        past = old_tokens.to(current)
        explicit_interval = isinstance(dt, torch.Tensor)
        age = old_age.to(current) + (dt[0] if explicit_interval else dt)
        sigma = current.new_zeros(b, self.slots + 1)
        if self.training and self.history_noise:
            sigma[:, :-1] = torch.rand(b, self.slots, device=current.device) * self.history_noise
            past = past + torch.randn_like(past) * sigma[:, None, :-1, None]
        tokens = torch.cat((past, current[:, :, None]), 2)
        ages = torch.cat((age, age.new_zeros(b, 1)), 1)
        log_interval = (dt[1].expand_as(ages) if explicit_interval
                        else ages.new_full(ages.shape, math.log(dt * 180)))
        timing = torch.stack((torch.log1p(ages * 60), log_interval, sigma), -1)
        tokens = tokens + self.time(timing)[:, None]
        condition = torch.cat((nodes, strain, volume), -1)
        gain, bias = self.condition(condition.to(current)).chunk(2, -1)
        query = current * (1 + .1 * gain.tanh()) + .1 * bias.tanh()
        valid = torch.cat((old_valid, torch.ones(b, 1, device=current.device, dtype=torch.bool)), 1)
        mask = valid[:, None].expand(-1, n, -1).reshape(b * n, -1)
        for read in self.reads:
            query = read(query.reshape(b * n, width), tokens.reshape(b * n, self.slots + 1, width), mask).reshape(b, n, width)
        gamma, beta = self.output(query).chunk(2, -1)
        modified = latent + .1 * gamma.tanh() * self.norm(latent) + .1 * beta.tanh()
        # Stored tokens describe the actual own-state spatial encoding, not
        # reference states. Truncated history gradients follow the AR design.
        next_tokens = torch.cat((old_tokens[:, :, 1:], current.detach()[:, :, None]), 2)
        next_age = torch.cat((age[:, 1:], age.new_zeros(b, 1)), 1).detach()
        next_valid = torch.cat((old_valid[:, 1:], valid[:, -1:]), 1)
        return modified, next_tokens, next_age, next_valid

    def commit(self, state, old, pending, accepted):
        old = self.prepare(state, old)
        accepted = accepted.to(old[PREFIX + 'valid'].device, non_blocking=True)
        memory = {}
        for key in KEYS:
            mask = accepted.reshape(len(accepted), *([1] * (old[key].ndim - 1)))
            memory[key] = torch.where(mask, pending[key], old[key]).detach()
        return State(state.x, state.q, state.v, state.omega, {**(state.history or {}), **memory})

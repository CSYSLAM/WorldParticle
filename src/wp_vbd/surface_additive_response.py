"""Zero-output-compatible surface increments over a frozen shared model.

Reuse the current spatial/temporal latent and A1 contact ledger. This module
has no dynamics, scene-name routing, accepted-state filtering or encoder call.
"""
import math
import torch
from torch import nn
from .surface_dynamics_decoder import SurfaceDynamicsDecoder
from .surface_material_features import normalized_material


def terminal_velocity_with_fixed_displacement(previous,defect,requested,budget,quadrature_fraction):
    """Move an endpoint velocity inside the existing velocity/quadrature lens.

    Keep d/h = previous + quadrature_fraction*defect exactly unchanged.
    The requested and previous velocities already share the same trust ball.
    A scalar quadratic caps their convex interpolation so the implied genuine
    integration defect retains its old budget as well. No state filtering,
    physics solve, host transfer, or assumption of zero Native defect.
    """
    scale=torch.where(budget>0,budget,torch.ones_like(budget))
    step=(requested-previous)/scale
    old_defect=quadrature_fraction*defect/scale
    aa=step.square().sum(-1,keepdim=True)
    bb=-2*(old_defect*step).sum(-1,keepdim=True)
    cc=(old_defect.square().sum(-1,keepdim=True)-quadrature_fraction**2).clamp_max(0)
    discriminant=(bb.square()-4*aa*cc).clamp_min(1e-24)
    maximum=(-bb+discriminant.sqrt())/(2*aa).clamp_min(1e-24)
    fraction=torch.where(aa>1e-24,maximum.clamp(0,1),torch.ones_like(maximum))
    return previous+fraction*(requested-previous)


class CoupledMaterialAdapter(nn.Module):
    """Nonlinear material-conditioned coefficients over existing features.

    Zero output preserves the entire parent model. Only driven-body free
    material uses this adapter; it does not assemble forces or solve physics.
    """
    def __init__(self,hidden,global_width=0):
        super().__init__()
        self.feature=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden))
        self.physics=nn.Linear(27,hidden)
        self.physical_material=None
        self.global_context=(nn.Sequential(nn.LayerNorm(global_width),nn.Linear(global_width,hidden))
                             if global_width else None)
        self.output=nn.Linear(hidden,21)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.tangent_output=None
        self.terminal_normal_output=None
        self.terminal_tangent_output=None
        self.suspended_output = None
        self.suspended_lift_ratio = .8
        self.suspended_requires_lift = True
        self.supported_grasp_fraction = 1.

    def enable_tangent_output(self):
        self.tangent_output=nn.Linear(self.output.in_features,20).to(self.output.weight)
        nn.init.zeros_(self.tangent_output.weight);nn.init.zeros_(self.tangent_output.bias)

    def enable_terminal_outputs(self):
        if self.tangent_output is None:raise ValueError('Terminal material readout requires the full normal/tangent frame')
        from copy import deepcopy
        # Retain identical GEMM dimensions, including unused frozen rows.
        # Copy again after loading a parent checkpoint when migrating.
        self.terminal_normal_output=deepcopy(self.output)
        self.terminal_tangent_output=deepcopy(self.tangent_output)

    def enable_suspended_output(self, lift_ratio, *, require_lift=True, supported_fraction=1.):
        if not 0 <= lift_ratio <= 4:
            raise ValueError('Suspended lift threshold must be in [0, 4] rest radii')
        if not 0. < supported_fraction <= 1.:
            raise ValueError('Supported grasp response fraction must lie in (0, 1]')
        self.suspended_lift_ratio = lift_ratio
        self.suspended_requires_lift = require_lift
        self.supported_grasp_fraction = supported_fraction
        self.suspended_output = nn.Linear(self.output.in_features, 40).to(self.output.weight)
        nn.init.zeros_(self.suspended_output.weight)
        nn.init.zeros_(self.suspended_output.bias)

    def enable_physical_material(self):
        self.physical_material=nn.Linear(4,self.output.in_features,bias=False).to(self.output.weight)
        nn.init.zeros_(self.physical_material.weight)

    def forward(self,value,material,location,scalars,*,global_latent=None,physical_material=None):
        return self.output(self.conditioned_features(value,material,location,scalars,
            global_latent=global_latent,physical_material=physical_material))

    def conditioned_features(self,value,material,location,scalars,*,global_latent=None,physical_material=None):
        # Restore log-frequency magnitudes separately from the frozen
        # spatial embedding so material conditioning can actually adapt.
        physical=torch.cat((8*material,location,scalars),-1).to(value)
        combined=self.feature(value)+self.physics(physical)
        if self.physical_material is not None:
            if physical_material is None:raise ValueError('Physical material descriptors are required')
            combined=combined+self.physical_material(8*physical_material.to(value))
        if self.global_context is not None:
            if global_latent is None or global_latent.shape[:-1]!=value.shape[:-1]:
                raise ValueError('Full material adaptation requires aligned current shared latent features')
            combined=combined+self.global_context(global_latent.to(value))
        return torch.nn.functional.silu(combined)


class SurfaceAdditiveResponse(nn.Module):
    def __init__(self, width, hidden=128, layers=3, budget_factor=6., gated=False, chart_gate=False,contact_features=False,body_contact=False,free_adapter=False,free_consistent=False,free_candidate_distance=0.,free_chart=False,contact_material=False,coupled_free=False,coupled_defect_factor=.25,contact_proposal_slip=False,chart_mode='legacy_blend',chart_min_fraction=1/6,chart_version=1,coupled_free_adapter=False,coupled_global_context=False,coupled_adapter_integrated=False,coupled_adapter_balanced=False,coupled_adapter_contact_slip=False,coupled_legacy_free_scale=1.,coupled_material_contact_hops=2,coupled_adapter_contact_transport=False,coupled_adapter_contact_post_map=False,coupled_adapter_full_material=False):
        super().__init__()
        if chart_mode not in ('legacy_blend', 'bounded_defect') or (chart_mode != 'legacy_blend' and not chart_gate):
            raise ValueError('A supported surface integration chart and its initialized gate are required')
        self.chart_mode = chart_mode
        if chart_version not in (1, 2, 3) or (chart_version != 1 and chart_mode != 'bounded_defect'):
            raise ValueError('Endpoint charts require the bounded-defect mode')
        self.chart_version = chart_version
        if not math.isfinite(chart_min_fraction) or not 0 <= chart_min_fraction <= 1:
            raise ValueError('Chart budget minimum fraction must lie in[0,1]')
        self.chart_min_fraction = float(chart_min_fraction)
        if not math.isfinite(budget_factor) or not 1 <= budget_factor <= 8:
            raise ValueError('Surface increment budget must be within [1,8]')
        self.budget_factor = float(budget_factor)
        if not math.isfinite(coupled_defect_factor) or not .25<=coupled_defect_factor<=1.:
            raise ValueError('Coupled integration-defect factor must be within[.25,1]')
        if coupled_defect_factor!=.25 and not coupled_free:
            raise ValueError('Expanded defect authority requires the separate coupled free readout')
        self.coupled_defect_factor=float(coupled_defect_factor)
        if contact_proposal_slip and not contact_features:
            raise ValueError('Proposal slip correction requires the explicit contact readout')
        self.contact_proposal_slip=bool(contact_proposal_slip)
        self.free_consistent=bool(free_consistent)
        self.free_candidate_distance=float(free_candidate_distance)
        if not 0<=self.free_candidate_distance<=.012:raise ValueError('Free-region candidate distance must be in[0,12mm]')
        if self.free_consistent and not chart_gate:raise ValueError('Free-region integration needs the explicit position/velocity chart')
        self.input = nn.Sequential(nn.LayerNorm(width+37), nn.Linear(width+37, hidden), nn.SiLU())
        self.geometry = nn.Sequential(nn.Linear(19, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.messages = nn.ModuleList([nn.Sequential(nn.LayerNorm(2*hidden+8),
            nn.Linear(2*hidden+8, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.updates = nn.ModuleList([nn.Sequential(nn.LayerNorm(2*hidden),
            nn.Linear(2*hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(hidden+4), nn.Linear(hidden+4, hidden),
            nn.SiLU(), nn.Linear(hidden, 20))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.gate=None
        self.last_gate=None
        self.chart_gate=None
        self.last_chart_correction=None
        self.contact_input=None
        self.contact_output=None
        self.contact_material_output=None
        self.body_contact=None
        self.free_output=None
        self.free_chart_output=None
        self.coupled_free_output=None
        self.coupled_free_adapter=None
        self.coupled_contact_adapter=None
        self.coupled_contact_port_solve=False
        self.coupled_contact_port_version=1
        self.independent_material_residual=False
        self.independent_residual_fraction=.25
        self.independent_residual_quadrature_fraction=.25
        self.independent_residual_support_gate=False
        self.independent_residual_free_drape_gate=False
        self.independent_residual_free_drape_version=1
        self.independent_normal_projection=False
        self.independent_tangent_fraction=0.
        self.last_independent_gain=None
        self.coupled_contact_normal=False
        self.coupled_contact_normal_version=1
        self.coupled_adapter_integrated=bool(coupled_adapter_integrated)
        self.coupled_adapter_balanced=bool(coupled_adapter_balanced)
        self.coupled_adapter_contact_slip=bool(coupled_adapter_contact_slip)
        self.coupled_adapter_contact_transport=bool(coupled_adapter_contact_transport)
        self.coupled_adapter_contact_post_map=bool(coupled_adapter_contact_post_map)
        if self.coupled_adapter_contact_post_map and not self.coupled_adapter_contact_transport:
            raise ValueError('Post-map contact composition requires interval transport')
        if self.coupled_adapter_contact_transport and not self.coupled_adapter_contact_slip:
            raise ValueError('Interval contact transport requires the learned current-slip fraction')
        if self.coupled_adapter_contact_slip and not (self.coupled_adapter_integrated and contact_features):
            raise ValueError('New contact-slip adaptation requires integrated velocity and current contact features')
        self.last_adapter_contact=None
        self.last_contact_packet=None
        self.coupled_legacy_free_scale=float(coupled_legacy_free_scale)
        self.coupled_adapter_full_material=bool(coupled_adapter_full_material)
        if self.coupled_adapter_full_material and not (self.coupled_adapter_contact_post_map and
                self.coupled_legacy_free_scale==0 and not self.coupled_adapter_balanced):
            raise ValueError('Full material integration requires complete old-bulk replacement, mapped contact trust and an open material subsystem')
        self.last_integrated_fields=None
        self.coupled_material_quadrature=False
        self.coupled_material_unit_version=1
        if not isinstance(coupled_material_contact_hops,int) or not 0<=coupled_material_contact_hops<=4:
            raise ValueError('Use0..4 protected mesh rings around actual coupled contacts')
        if coupled_material_contact_hops!=2 and not self.coupled_adapter_integrated:
            raise ValueError('Changing coupled material support requires integrated adaptation')
        self.coupled_material_contact_hops=coupled_material_contact_hops
        if not math.isfinite(self.coupled_legacy_free_scale) or not 0<=self.coupled_legacy_free_scale<=1:
            raise ValueError('A legacy free-material scale in[0,1] is required')
        if self.coupled_legacy_free_scale!=1 and not self.coupled_adapter_integrated:
            raise ValueError('Replacing the old free material field requires the new integrated adapter')
        if self.coupled_adapter_balanced and not self.coupled_adapter_integrated:
            raise ValueError('Internal material balance requires the integrated new adapter')
        if self.coupled_adapter_integrated and not coupled_free_adapter:
            raise ValueError('Integrated material adaptation requires the initialized optional adapter')
        if self.coupled_adapter_integrated and contact_proposal_slip:
            raise ValueError('Integrated material adaptation currently preserves the fixed seed-contact context')
        if coupled_global_context and not coupled_free_adapter:
            raise ValueError('Full shared material context requires the optional coupled adapter')
        if coupled_free_adapter and not coupled_free:
            raise ValueError('Material-conditioned adaptation requires the initialized coupled free readout')
        if coupled_free:
            if not chart_gate or free_consistent:
                raise ValueError('Coupled free correction requires the learned integration chart')
            self.coupled_free_output=nn.Linear(hidden,21)
            nn.init.zeros_(self.coupled_free_output.weight);nn.init.zeros_(self.coupled_free_output.bias)
            if coupled_free_adapter:self.coupled_free_adapter=CoupledMaterialAdapter(hidden,width if coupled_global_context else 0)
        if free_chart and (not free_adapter or not chart_gate or free_consistent):
            raise ValueError('Learned free integration requires the free adapter and learned chart, without a forced integration policy')
        if free_adapter:
            self.free_output=nn.Sequential(nn.LayerNorm(hidden+4),nn.Linear(hidden+4,hidden),nn.SiLU(),nn.Linear(hidden,20))
            nn.init.zeros_(self.free_output[-1].weight);nn.init.zeros_(self.free_output[-1].bias)
        if free_chart:
            # Share the free material feature map. This scalar learns a
            # bounded position/velocity integration adjustment; it never
            # overrides the already learned contact-neighborhood chart.
            self.free_chart_output=nn.Linear(hidden+2,1)
            nn.init.zeros_(self.free_chart_output.weight);nn.init.zeros_(self.free_chart_output.bias)
        self.last_body_position=None
        self.last_body_velocity=None
        if contact_features:
            self.contact_input=nn.Sequential(nn.LayerNorm(12),nn.Linear(12,hidden))
            nn.init.zeros_(self.contact_input[-1].weight);nn.init.zeros_(self.contact_input[-1].bias)
            self.contact_output=nn.Sequential(nn.LayerNorm(hidden+16),nn.Linear(hidden+16,64),nn.SiLU(),nn.Linear(64,2))
            nn.init.zeros_(self.contact_output[-1].weight);nn.init.zeros_(self.contact_output[-1].bias)
        if body_contact:
            if not contact_features:raise ValueError('Coupled body output requires explicit current contact descriptors')
            from .surface_body_response import SurfaceBodyResponse
            self.body_contact=SurfaceBodyResponse(width,hidden)
        if contact_material:
            if not contact_features:
                raise ValueError('Contact material correction requires current contact descriptors')
            self.contact_material_output=nn.Sequential(nn.LayerNorm(hidden+16),nn.Linear(hidden+16,64),
                nn.SiLU(),nn.Linear(64,20))
            nn.init.zeros_(self.contact_material_output[-1].weight)
            nn.init.zeros_(self.contact_material_output[-1].bias)
        if gated:
            # Only invariant physical/current-latent features, never scene
            # names. Zero amplitude preserves the base even with pretrained
            # material directions. Clamping includes a live derivative at0.
            self.gate=nn.Sequential(nn.LayerNorm(width+60),nn.Linear(width+60,64),nn.SiLU(),nn.Linear(64,2))
            nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        if chart_gate:
            self.chart_gate=nn.Sequential(nn.LayerNorm(width+62),nn.Linear(width+62,64),nn.SiLU(),nn.Linear(64,1))
            nn.init.zeros_(self.chart_gate[-1].weight);nn.init.zeros_(self.chart_gate[-1].bias)

    def enable_material_quadrature(self):
        if not self.coupled_adapter_full_material:
            raise ValueError('New material quadrature requires the full material/port architecture')
        self.coupled_material_quadrature=True

    def enable_separate_contact_adapter(self):
        if not (self.coupled_adapter_full_material and self.coupled_adapter_contact_post_map):
            raise ValueError('Separate contact conditioning requires the full material/port architecture')
        import copy
        self.coupled_contact_adapter=copy.deepcopy(self.coupled_free_adapter)

    def enable_contact_port_solve(self,version=1):
        if not (self.coupled_adapter_full_material and self.coupled_adapter_contact_post_map):
            raise ValueError('Weighted port response requires full material and mapped contact composition')
        self.coupled_contact_port_solve=True
        if version not in (1,2,3):raise ValueError('Unknown weighted contact port version')
        self.coupled_contact_port_version=version

    def enable_physical_material_features(self):
        if not self.independent_material_residual and (not self.coupled_adapter_full_material or self.coupled_contact_adapter is None):
            raise ValueError('Physical material inputs require full material with a separate contact adapter')
        self.coupled_free_adapter.enable_physical_material()
        self.coupled_material_unit_version=2

    def enable_independent_material_residual(
            self, fraction=.25, quadrature_fraction=.25, support_gate=False, free_drape_gate=False,
            free_drape_version=1, normal_projection=False, tangent_fraction=0., terminal_velocity=False,
            suspended_output=False, suspended_lift_ratio=.8, *, suspended_requires_lift=True,
            supported_grasp_fraction=1.):
        if self.coupled_free_adapter is None or self.coupled_adapter_full_material or self.coupled_adapter_integrated:
            raise ValueError('Independent residual requires a fresh adapter over an unchanged material prior')
        if self.coupled_adapter_contact_slip or self.coupled_legacy_free_scale!=1:
            raise ValueError('Independent residual must retain the parent contact and material paths')
        if not 0<fraction<=1:raise ValueError('Residual trust fraction must lie in(0,1]')
        if not 0<quadrature_fraction<=1:raise ValueError('Residual quadrature fraction must lie in(0,1]')
        self.independent_material_residual=True;self.independent_residual_fraction=float(fraction)
        self.independent_residual_quadrature_fraction=float(quadrature_fraction)
        self.independent_residual_support_gate=bool(support_gate)
        if free_drape_gate and not support_gate:
            raise ValueError('Free-drape adaptation requires current robot load-support activation')
        self.independent_residual_free_drape_gate=bool(free_drape_gate)
        if free_drape_version not in (1,2) or free_drape_version!=1 and not free_drape_gate:
            raise ValueError('A supported free-drape gate version and initialized gate are required')
        self.independent_residual_free_drape_version=free_drape_version
        self.independent_normal_projection=bool(normal_projection)
        if not 0<=tangent_fraction<=fraction or tangent_fraction and not normal_projection:
            raise ValueError('Tangent complement requires normal projection and a trust fraction within the normal budget')
        self.independent_tangent_fraction=float(tangent_fraction)
        if tangent_fraction:self.coupled_free_adapter.enable_tangent_output()
        if terminal_velocity:
            if not normal_projection or not tangent_fraction or not quadrature_fraction:
                raise ValueError('Independent terminal velocity requires the full material frame and nonzero quadrature budget')
            self.coupled_free_adapter.enable_terminal_outputs()
        if suspended_output:
            if terminal_velocity or not (support_gate and free_drape_gate and normal_projection and tangent_fraction):
                raise ValueError('Suspended refinement requires the complete bounded free-drape frame')
            self.coupled_free_adapter.enable_suspended_output(
                suspended_lift_ratio, require_lift=suspended_requires_lift,
                supported_fraction=supported_grasp_fraction)

    def enable_contact_normal_response(self,version=1):
        if not self.coupled_contact_port_solve or self.coupled_contact_adapter is None:
            raise ValueError('Learned normal transport requires weighted ports and separate contact conditioning')
        if version not in (1,2,3):raise ValueError('Unknown normal contact response version')
        self.coupled_contact_normal=True
        self.coupled_contact_normal_version=version

    def encode_messages(self, value, source, target, degree, geometry):
        for message, update in zip(self.messages, self.updates, strict=True):
            sent = message(torch.cat((value[:, source], value[:, target], geometry), -1))
            received = torch.zeros_like(value).index_add(1, target, sent) / degree[None, :, None]
            value = value + .1 * update(torch.cat((value, received), -1))
        return value

    def forward(self, scene, state, start, dt, features, latent, contact, output_ids, velocity_budget,
                *,base_position=None,base_velocity=None,seed_velocity=None,angular_budget=None,causal_confidence=None,
                field_observer=None):
        self.last_independent_gain=None
        ids, source, target, degree, rest, outputs = SurfaceDynamicsDecoder.graph(scene, output_ids)
        flags = SurfaceDynamicsDecoder.contact_flags(scene, state, contact)[:, ids].to(latent)
        normal_context = SurfaceDynamicsDecoder.normal_context(scene, state, start,
            features, ids, flags, contact,return_anchor=self.coupled_adapter_full_material,
            return_unit_normal=self.independent_normal_projection)
        location,scalars,normal=normal_context[:3]
        material = normalized_material(scene, features, dt)
        node = torch.cat((latent[:, ids], features.strain_nodes[:, ids],
                          features.nodes[:, ids], material[:, ids], flags), -1)
        value = self.input(node) + self.geometry(location)
        context=slip=None
        if self.contact_input is not None:
            context,slip=SurfaceDynamicsDecoder.contact_context(scene,state,start,dt,features,ids,
                contact,seed_velocity,return_tangent=True)
            value=value+self.contact_input(context)*flags[...,:1]
        edge = state.x[:, ids[source]] - state.x[:, ids[target]]
        length = edge.norm(dim=-1).clamp_min(1e-12)
        rate = ((start.v[:, ids[source]]-start.v[:, ids[target]])*edge).sum(-1)/length
        strain = .5*(features.strain_nodes[:, ids[source]]+features.strain_nodes[:, ids[target]])
        edge_material = .5*(material[:, ids[source]]+material[:, ids[target]])
        geometry = torch.cat(((length/rest).log()[..., None], (rate*dt/rest)[..., None],
                              strain, edge_material), -1).to(value)
        messages = getattr(self, 'message_device_bridge', self.encode_messages)
        value = messages(value, source, target, degree, geometry)
        coefficients = self.output(torch.cat((value, scalars), -1)[:, outputs]).tanh().to(state.x.dtype)
        self.last_gate=None
        if self.gate is not None:
            amplitude=self.gate(torch.cat((node,location,scalars),-1)[:,outputs]).clamp(0,4).to(state.x.dtype)
            self.last_gate=amplitude
            coefficients=torch.cat((coefficients[...,:10]*amplitude[...,:1],coefficients[...,10:]*amplitude[...,1:]),-1)
        coupling_active=False
        if self.coupled_free_output is not None:
            from .surface_body_response import components
            coupling_active=bool(components(scene)[1])
        free_gain=None
        if self.free_output is not None or self.free_consistent or coupling_active:
            hops=self.coupled_material_contact_hops if coupling_active else 2
            protected,outer=SurfaceDynamicsDecoder.contact_neighborhood(scene,state,contact,output_ids,hops,outer_ring=True,
                minimum_depth=-self.free_candidate_distance if self.free_candidate_distance else 1e-7)
            free_gain=(~outer).to(state.x)+.5*(outer&~protected).to(state.x)
            if coupling_active and self.coupled_adapter_full_material:
                # A barycentric contact constrains a point, not all vertices
                # of its incident triangle. Contact trust acts on ports later.
                free_gain=torch.ones_like(free_gain)
        free_hidden=None
        coupled_free=None
        integrated_adapter_delta=None
        adapter_contact_gain=None
        adapter_normal_gain=None
        material_velocity_logits=None
        material_quadrature_logits=None
        self.last_adapter_contact=None
        self.last_contact_packet=None
        self.last_integrated_fields=None
        if self.free_output is not None:
            free_hidden=self.free_output[0](torch.cat((value,scalars),-1)[:,outputs])
            free_hidden=self.free_output[2](self.free_output[1](free_hidden))
            free=self.free_output[3](free_hidden).tanh().to(state.x.dtype)
            # Preserve the learned contact path. This masks only the new
            # readout's increment, never physical DOFs or accepted states.
            coefficients=coefficients+free*free_gain[...,None]
        if coupling_active:
            # Retain the original input for existing free-adapter weights.
            # A new free-only expert can instead reuse the pretrained graph
            # directly, without requiring a robot correction or random MLP.
            coupled_features=free_hidden if free_hidden is not None else value[:,outputs]
            coupled_logits=self.coupled_free_output(coupled_features)
            if self.coupled_free_adapter is not None and not self.independent_material_residual:
                adapter_logits=self.coupled_free_adapter(coupled_features,
                    material[:,output_ids],location[:,outputs],scalars[:,outputs],
                    global_latent=latent[:,output_ids],
                    physical_material=(normalized_material(scene,features,dt,version=2)[:,output_ids]
                        if self.coupled_material_unit_version==2 else None))
                if self.coupled_adapter_integrated:
                    baseline_coupled=coupled_logits.tanh().to(state.x.dtype)
                    if self.coupled_adapter_full_material:
                        material_velocity_logits=adapter_logits[...,:10]
                    if self.coupled_material_quadrature:
                        # Reserve row10 for the independent contact fraction;
                        # the final ten rows predict bounded quadrature only.
                        material_quadrature_logits=adapter_logits[...,11:21]
                    if self.coupled_adapter_contact_slip:
                        contact_logits=adapter_logits
                        if self.coupled_contact_adapter is not None:
                            contact_logits=self.coupled_contact_adapter(coupled_features,
                                material[:,output_ids],location[:,outputs],scalars[:,outputs],
                                global_latent=latent[:,output_ids])
                        adapter_contact_gain=contact_logits[...,10:11].tanh().clamp(0,1).to(state.x.dtype)
                        if self.coupled_contact_normal:
                            adapter_normal_gain=contact_logits[...,11:12].tanh().to(state.x.dtype)
                            if self.coupled_contact_normal_version>=3:
                                adapter_normal_gain=adapter_normal_gain.clamp_min(0)
                    # ABI-compatible21-channel head: in this mode only its
                    # velocity coefficients are active. Independent new
                    # position defects/chart changes cannot bypass momentum.
                    adapter_logits=torch.cat((adapter_logits[...,:10],torch.zeros_like(adapter_logits[...,10:])), -1)
                coupled_logits=coupled_logits+(torch.zeros_like(adapter_logits) if self.coupled_adapter_full_material else adapter_logits)
            coupled_free=coupled_logits.tanh().to(state.x.dtype)
            if self.coupled_adapter_integrated:
                integrated_adapter_delta=coupled_free-baseline_coupled
            if causal_confidence is not None:
                coupled_free=coupled_free*causal_confidence.to(coupled_free)[:,None,None]
                if integrated_adapter_delta is not None:
                    integrated_adapter_delta=integrated_adapter_delta*causal_confidence.to(coupled_free)[:,None,None]
            coefficients=coefficients+coupled_free[...,:20]*free_gain[...,None]
        if self.contact_material_output is not None and contact is not None:
            from .surface_body_response import components
            # A topology-conditioned coupling expert. Pure prescribed
            # sheets have no driven articulation, so neither this field
            # nor the body field depends on these expert parameters.
            if components(scene)[1]:
                protected,outer=SurfaceDynamicsDecoder.contact_neighborhood(scene,state,contact,output_ids,2,
                    outer_ring=True,minimum_depth=-.004)
                gain=protected.to(state.x)+.5*(outer&~protected).to(state.x)
                coupled=self.contact_material_output(torch.cat((value,context,scalars),-1)[:,outputs]).tanh().to(state.x.dtype)
                if causal_confidence is not None:
                    coupled=coupled*causal_confidence.to(coupled)[:,None,None]
                coefficients=coefficients+coupled*gain[...,None]
        contact_coefficients=None
        if self.contact_output is not None and not self.contact_proposal_slip:
            contact_coefficients=self.contact_output(torch.cat((value,context,scalars),-1)[:,outputs]).tanh().to(state.x.dtype)
        polar = features.polar[:, output_ids]
        material_directions = features.material_directions[:, output_ids]
        unit = lambda v: v/(v.square().sum(-1, keepdim=True)+1e-10).sqrt()
        directions = torch.cat((unit(polar), unit(material_directions), normal[:, outputs]), -2)
        material_directions_full=directions
        if self.coupled_adapter_full_material:
            # Incremental polar channel5 is the angular-force cross product,
            # zero for angular-free cloth particles. Give the new law a
            # current load-support direction instead, retaining both normal
            # bending directions. No retained anchor or prescribed pull.
            anchor=normal_context[3][:,outputs]
            support=unit(-anchor)*location[:,outputs,-1:].to(anchor)
            material_directions_full=torch.cat((directions[...,:5,:],support.unsqueeze(-2),directions[...,6:,:]),-2)
        limit = self.budget_factor*velocity_budget[:, output_ids]
        def bounded(first,exclude_coupled=False,exclude_integrated_adapter=False):
            selected=coefficients[...,first:first+10]
            if exclude_coupled:
                selected=selected-coupled_free[...,first:first+10]*free_gain[...,None]
            if exclude_integrated_adapter:
                selected=selected-integrated_adapter_delta[...,first:first+10]*free_gain[...,None]
            vector=(selected[...,None]*directions).sum(-2)
            if contact_coefficients is not None:
                # A real seed-relative slip vector remains available even
                # when an initially unstressed sheet has a rank-deficient
                # elastic/force basis. Coefficients and the full field are
                # still learned and bounded; no friction impulse is solved.
                vector=vector-contact_coefficients[...,first//10:first//10+1]*unit(slip[:,outputs])
            if field_observer is not None:
                field_observer(first,exclude_coupled,vector,limit)
            field = vector*limit
            return field*(limit/(field.norm(dim=-1, keepdim=True)+limit).clamp_min(1e-30))
        if self.contact_proposal_slip:
            if base_velocity is None or seed_velocity is None:
                raise ValueError('Proposal slip requires both the existing N and A1 velocity fields')
            initial_impulse=bounded(0)
            proposal=seed_velocity+base_velocity
            extra=torch.zeros_like(proposal).index_copy(1,output_ids,
                torch.cat((initial_impulse,torch.zeros_like(initial_impulse)),-1))
            proposal_context,slip=SurfaceDynamicsDecoder.contact_context(scene,state,start,dt,features,
                ids,contact,proposal+extra,return_tangent=True,friction_only=True)
            contact_coefficients=self.contact_output(torch.cat((value,proposal_context,scalars),-1)[:,outputs]).tanh().to(state.x.dtype)
            # The velocity channel can oppose the predicted tangential slip.
            # Keep the independent quadrature-defect coefficient signed.
            contact_coefficients=torch.cat((contact_coefficients[...,:1].clamp_min(0),
                                             contact_coefficients[...,1:]),-1)
        impulse = bounded(0)
        defect = bounded(10)*(.25*dt)
        if coupled_free is not None and self.coupled_defect_factor!=.25:
            # Expand only the NEW coupling residual's quadrature authority.
            # The frozen material baseline, endpoint velocity and protected
            # contact region retain their previous output at zero residual.
            difference=bounded(10)-bounded(10,exclude_coupled=True)
            defect=defect+(self.coupled_defect_factor-.25)*dt*difference
        displacement = .5*dt*impulse + defect
        material_quadrature=None
        if integrated_adapter_delta is not None:
            # Add a symplectic kick/drift ONLY for the new adapter:
            # delta_x_new = h*delta_v_new. Parent position, quadrature,
            # contact and body paths remain exact at zero adapter output.
            baseline_impulse=bounded(0,exclude_integrated_adapter=True)
            parent_displacement=.5*dt*baseline_impulse+defect
            added_impulse=impulse-baseline_impulse
            if self.coupled_adapter_full_material:
                # The new full material law is independent of saturated
                # legacy coefficients, which are being removed entirely.
                vector=(material_velocity_logits.tanh().to(state.x.dtype)[...,None]*material_directions_full).sum(-2)
                field=vector*limit
                added_impulse=field*(limit/(field.norm(dim=-1,keepdim=True)+limit).clamp_min(1e-30))
                if causal_confidence is not None:
                    added_impulse=added_impulse*causal_confidence.to(field)[:,None,None]
                impulse=baseline_impulse+added_impulse
                displacement=parent_displacement+dt*added_impulse
            elif self.coupled_adapter_balanced:
                from .material_internal_balance import internal_velocity
                added_impulse=internal_velocity(scene,state,output_ids,added_impulse,free_gain,2*limit)
                impulse=baseline_impulse+added_impulse
                displacement=.5*dt*baseline_impulse+defect+dt*added_impulse
            else:
                displacement=displacement+.5*dt*added_impulse
            if material_quadrature_logits is not None:
                vector=(material_quadrature_logits.tanh().to(state.x.dtype)[...,None]*material_directions_full).sum(-2)
                field=vector*limit
                field=field*(limit/(field.norm(dim=-1,keepdim=True)+limit).clamp_min(1e-30))
                material_quadrature=.25*dt*field
                if causal_confidence is not None:
                    material_quadrature=material_quadrature*causal_confidence.to(field)[:,None,None]
                displacement=displacement+material_quadrature
        empty = torch.zeros_like(state.x)
        displacement = empty.index_copy(1, output_ids, displacement)
        impulse = empty.index_copy(1, output_ids, impulse)
        zero = torch.zeros_like(displacement)
        position = torch.cat((displacement, zero), -1)
        velocity = torch.cat((impulse, zero), -1)
        if integrated_adapter_delta is not None and self.coupled_adapter_full_material:
            material_kick=torch.cat((dt*added_impulse,torch.zeros_like(added_impulse)),-1)
            material_position=material_kick
            if material_quadrature is not None:
                material_position=material_position+torch.cat((material_quadrature,torch.zeros_like(material_quadrature)),-1)
            material_fields=torch.stack((material_position,material_kick),-2)
            self.last_integrated_fields=torch.zeros_like(position).unsqueeze(-2).expand(-1,-1,2,-1).clone().index_copy(1,output_ids,material_fields)
        self.last_body_position=self.last_body_velocity=None
        if self.body_contact is not None:
            if angular_budget is None:raise ValueError('The coupled body head requires the existing A1 angular scale')
            body_position,body_velocity=self.body_contact(scene,state,dt,features,latent,contact,ids,context,
                velocity_budget,angular_budget,self.budget_factor)
            # These are joint body increments. The caller includes them
            # in the existing N-only relative contact map, separately
            # from the new material slip/opening residual.
            self.last_body_position=body_position
            self.last_body_velocity=body_velocity
        self.last_chart_correction=None
        if self.chart_gate is not None:
            from .surface_motion_readout import coupled_increment
            if self.chart_mode == 'legacy_blend':
                chart=coupled_increment(scene,start,base_position,base_velocity,seed_velocity,dt,output_ids)
            # The deployed A1 seed velocity is its position difference/h.
            # Endpoint versions therefore carry h*dv. Keep the historical
            # version1 arithmetic exact for all existing checkpoints.
            integral_fraction=.5 if self.chart_version == 1 else 1.
            defect=base_position[:,output_ids,:3]-integral_fraction*dt*base_velocity[:,output_ids,:3]
            integral=integral_fraction*dt*base_velocity[:,output_ids,:3]
            scale=(dt*velocity_budget[:,output_ids]).clamp_min(1e-12)
            ratio=torch.log1p(defect.norm(dim=-1,keepdim=True)/scale).clamp_max(16)/16
            cosine=(defect*integral).sum(-1,keepdim=True)/(defect.norm(dim=-1,keepdim=True)*integral.norm(dim=-1,keepdim=True)).clamp_min(1e-20)
            chart_input=torch.cat((node[:,outputs],location[:,outputs],scalars[:,outputs],ratio.to(node),cosine.to(node)),-1)
            activation=self.chart_gate(chart_input).clamp(0,1).to(state.x.dtype)
            if self.free_chart_output is not None:
                adjustment=.25*self.free_chart_output(torch.cat((free_hidden,ratio.to(free_hidden),cosine.to(free_hidden)),-1)).tanh().to(state.x.dtype)
                activation=(activation+adjustment*free_gain[...,None]).clamp(0,1)
            if coupled_free is not None:
                activation=(activation+.25*coupled_free[...,20:]*free_gain[...,None]).clamp(0,1)
            if self.free_consistent:
                activation=activation+(1-activation)*free_gain[...,None]
            if self.chart_mode == 'bounded_defect':
                # Learn the positive quadrature budget instead of retaining
                # an unbounded fraction of the scene-size position prior.
                # Both endpoints are O(h^2) at finite acceleration. Endpoint
                # velocity and material impulse remain network predictions.
                # Preserve the first bounded version's exact arithmetic.
                # New checkpoints can permit a zero quadrature budget.
                budget_scale=((1.+5.*activation)/6. if self.chart_min_fraction == 1/6 else
                              self.chart_min_fraction+(1-self.chart_min_fraction)*activation)
                chart=coupled_increment(scene,start,base_position,base_velocity,seed_velocity,dt,output_ids,
                    version=self.chart_version,defect_budget_scale=budget_scale)
                change=(chart-base_position)[:,output_ids]
            else:
                change=(chart-base_position)[:,output_ids]*activation
            self.last_chart_correction=torch.zeros_like(base_position).index_copy(1,output_ids,change)
        if integrated_adapter_delta is not None and self.coupled_legacy_free_scale!=1:
            # Experimental replacement of the OLD bulk prior only. Contact
            # neighborhoods keep the parent; the new integrated velocity
            # and current-contact traction remain active. Pure prescribed
            # sheets have no driven body and never enter this branch.
            parent_position=base_position[:,output_ids,:3]+parent_displacement
            if self.last_chart_correction is not None:
                parent_position=parent_position+self.last_chart_correction[:,output_ids,:3]
            parent_velocity=base_velocity[:,output_ids,:3]+baseline_impulse
            gain=(1-self.coupled_legacy_free_scale)*free_gain[...,None]
            position=position.index_add(1,output_ids,torch.cat((-gain*parent_position,torch.zeros_like(parent_position)),-1))
            velocity=velocity.index_add(1,output_ids,torch.cat((-gain*parent_velocity,torch.zeros_like(parent_velocity)),-1))
        if adapter_contact_gain is not None and self.coupled_adapter_contact_post_map:
            # Consume this interval's network coefficients AFTER the parent
            # contact map, before its one existing residual penetration guard.
            # Otherwise mapping the parent separately changes the motion on
            # which the learned cancellation was computed.
            self.last_contact_packet=dict(gain=adapter_contact_gain,features=features,
                graph_ids=ids,outputs=outputs,output_ids=output_ids,cap=2*limit,
                normal_gain=adapter_normal_gain,normal_version=self.coupled_contact_normal_version)
            self.last_contact_packet['port_version']=self.coupled_contact_port_version
        if adapter_contact_gain is not None and not self.coupled_adapter_contact_post_map:
            proposal=seed_velocity+base_velocity+velocity
            if self.last_body_velocity is not None:proposal=proposal+self.last_body_velocity
            proposal_motion=None
            if self.coupled_adapter_contact_transport:
                motion_fields=base_position+position
                if self.last_chart_correction is not None:motion_fields=motion_fields+self.last_chart_correction
                if self.last_body_position is not None:motion_fields=motion_fields+self.last_body_position
                proposal_motion=seed_velocity+motion_fields/dt
                proposal_context,proposal_slip,motion_slip=SurfaceDynamicsDecoder.contact_context(
                    scene,state,start,dt,features,ids,contact,proposal,return_tangent=True,
                    friction_only=True,paired_velocity=proposal_motion)
                motion_slip=motion_slip[:,outputs]
            else:
                proposal_context,proposal_slip=SurfaceDynamicsDecoder.contact_context(scene,state,start,dt,features,
                    ids,contact,proposal,return_tangent=True,friction_only=True)
            tangent=proposal_slip[:,outputs]
            correction=-adapter_contact_gain*tangent
            # This interval's current slip only; no retained pose target.
            cap=2*limit
            correction=correction*(cap/correction.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
            velocity=velocity.index_add(1,output_ids,torch.cat((correction,torch.zeros_like(correction)),-1))
            position_correction=correction
            if self.coupled_adapter_contact_transport:
                # The parent has independent position/endpoint fields.
                # Cancel CURRENT interval slip using its own displacement/h,
                # rather than leaving the parent's quadrature drift intact.
                # Same learned fraction, active contacts and one A1 ledger;
                # no saved target, attachment, contact query or extra solve.
                position_correction=-adapter_contact_gain*motion_slip
                position_correction=position_correction*(cap/position_correction.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
            position=position.index_add(1,output_ids,torch.cat((dt*position_correction,torch.zeros_like(correction)),-1))
            self.last_adapter_contact=dict(gain=adapter_contact_gain,proposal_velocity=proposal,
                tangent=tangent,context=proposal_context[:,outputs],ids=output_ids,
                proposal_motion=proposal_motion,motion_tangent=motion_slip if self.coupled_adapter_contact_transport else None)
        if coupling_active and self.independent_material_residual:
            # Preserve the entire pretrained material/contact function.
            # The new field lives outside the old saturated coefficient map,
            # starts at zero, and cannot directly move the held neighborhood.
            condition=self.coupled_free_adapter.conditioned_features(coupled_features,material[:,output_ids],
                location[:,outputs],scalars[:,outputs],global_latent=latent[:,output_ids],
                physical_material=(normalized_material(scene,features,dt,version=2)[:,output_ids]
                    if self.coupled_material_unit_version==2 else None))
            logits=self.coupled_free_adapter.output(condition)
            residual_limit=self.independent_residual_fraction*limit
            def field(values,*,tangent=False):
                vector=(values.tanh().to(state.x.dtype)[...,None]*directions).sum(-2)
                if self.independent_normal_projection:
                    # All current physical directions may carry bending
                    # information, even when n.g and n.anchor vanish. The
                    # new field still has exactly zero tangent component.
                    axis=normal_context[-1][:,outputs]
                    projected=(vector*axis).sum(-1,keepdim=True)*axis
                    vector=vector-projected if tangent else projected
                bound=self.independent_tangent_fraction*limit if tangent else residual_limit
                value=vector*bound
                return value*(bound/(value.norm(dim=-1,keepdim=True)+bound).clamp_min(1e-30))
            gain=free_gain[...,None]
            if self.independent_residual_support_gate:
                # Existing smooth load-support presence: only current A1
                # robot contact loads and fixed supports contribute. Free
                # pregrasp motion keeps the parent; unloading removes this
                # optional correction without any retained anchor or query.
                gain=gain*location[:,outputs,-1:].to(gain)
            if self.independent_residual_free_drape_gate:
                from .surface_residual_activation import free_drape_confidence
                gain=gain*free_drape_confidence(scene,contact,output_ids,state.x,
                    version=self.independent_residual_free_drape_version)
            self.last_independent_gain=gain.detach()
            suspended = self.coupled_free_adapter.suspended_output
            adjustment = None
            supported_adjustment = None
            if suspended is not None:
                from .surface_residual_activation import suspended_grasp_confidence
                require_lift = self.coupled_free_adapter.suspended_requires_lift
                confidence = suspended_grasp_confidence(scene, contact, output_ids, start.x,
                    lift_ratio=self.coupled_free_adapter.suspended_lift_ratio,
                    require_lift=require_lift).to(condition)
                if require_lift:
                    adjustment = suspended(condition).tanh() * confidence
                    logits = logits + torch.cat((adjustment[..., :10], torch.zeros_like(logits[..., 10:11]),
                                                 adjustment[..., 10:20]), -1)
                else:
                    supported_adjustment = suspended(condition)
            kick_field=field(logits[...,:10])
            defect_field=field(logits[...,11:21])
            if self.coupled_free_adapter.tangent_output is not None:
                tangent=self.coupled_free_adapter.tangent_output(condition)
                if adjustment is not None:
                    tangent = tangent + adjustment[..., 20:]
                def complement(normal,values):
                    extra=field(values,tangent=True)
                    # The orthogonal complement shares one total trust
                    # ball with the retained normal field. A zero new head
                    # preserves the complete parent, without extra solves.
                    used=normal.square().sum(-1,keepdim=True)/residual_limit.square().clamp_min(1e-30)
                    remaining=residual_limit*(1-used).clamp_min(1e-12).sqrt()
                    return normal+extra*(remaining/extra.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
                kick_field=complement(kick_field,tangent[...,:10])
                defect_field=complement(defect_field,tangent[...,10:20])
            position_kick=kick_field
            if self.coupled_free_adapter.terminal_normal_output is not None:
                requested=field(self.coupled_free_adapter.terminal_normal_output(condition)[...,:10])
                requested=complement(requested,self.coupled_free_adapter.terminal_tangent_output(condition)[...,:10])
                kick_field=terminal_velocity_with_fixed_displacement(kick_field,defect_field,requested,
                    residual_limit,self.independent_residual_quadrature_fraction)
            kick=kick_field*gain
            defect=self.independent_residual_quadrature_fraction*dt*defect_field*gain
            if supported_adjustment is not None:
                from .material_internal_balance import internal_velocity

                # Contact and table guards still admit the shared model's
                # proposal. Only this learned field uses the opposed load.
                supported_gain = free_gain * confidence[..., 0].to(free_gain)
                fraction = self.coupled_free_adapter.supported_grasp_fraction
                supported_kick = complement(field(supported_adjustment[..., :10]),
                                            supported_adjustment[..., 20:30])
                supported_defect = complement(field(supported_adjustment[..., 10:20]),
                                              supported_adjustment[..., 30:40])
                kick = kick + fraction * internal_velocity(
                    scene, start, output_ids, supported_gain[..., None] * supported_kick,
                    supported_gain, residual_limit)
                balanced_defect = internal_velocity(
                    scene, start, output_ids, supported_gain[..., None] * supported_defect,
                    supported_gain, residual_limit)
                defect = defect + fraction * self.independent_residual_quadrature_fraction * dt * balanced_defect
            separate_terminal=self.coupled_free_adapter.terminal_normal_output is not None
            position_kick=position_kick*gain if separate_terminal else kick
            if causal_confidence is not None:
                kick=kick*causal_confidence.to(kick)[:,None,None]
                defect=defect*causal_confidence.to(defect)[:,None,None]
                position_kick=(position_kick*causal_confidence.to(position_kick)[:,None,None]
                               if separate_terminal else kick)
            extra=torch.zeros_like(position).index_copy(1,output_ids,
                torch.cat((dt*position_kick+defect,torch.zeros_like(kick)),-1))
            position=position+extra
            velocity=velocity+torch.zeros_like(velocity).index_copy(1,output_ids,
                torch.cat((kick,torch.zeros_like(kick)),-1))
        return position, velocity

    def contact_fields(self,scene,state,start,dt,fields,seed_velocity,contact,*,mass_inverse=None):
        """Current learned traction over the ACTUAL mapped-parent proposal."""
        packet=self.last_contact_packet
        if packet is None:raise ValueError('No current learned contact packet')
        if self.coupled_contact_port_solve:
            if mass_inverse is None:raise ValueError('Weighted port response requires the existing physical inverse masses')
            from .material_contact_ports import correct
            correction,self.last_adapter_contact=correct(scene,state,start,dt,fields,seed_velocity,contact,mass_inverse,packet)
            return correction
        gain=packet['gain'];outputs=packet['outputs'];output_ids=packet['output_ids'];cap=packet['cap']
        proposal=seed_velocity+fields[:,:,1]/dt
        motion=seed_velocity+fields[:,:,0]/dt
        context,tangent,transport=SurfaceDynamicsDecoder.contact_context(scene,state,start,dt,
            packet['features'],packet['graph_ids'],contact,proposal,return_tangent=True,
            friction_only=True,paired_velocity=motion)
        tangent=tangent[:,outputs];transport=transport[:,outputs]
        def bounded(value):
            value=-gain*value
            return value*(cap/value.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
        velocity=bounded(tangent);position=bounded(transport)
        self.last_adapter_contact=dict(gain=gain,proposal_velocity=proposal,proposal_motion=motion,
            tangent=tangent,motion_tangent=transport,context=context[:,outputs],ids=output_ids,
            composition='mapped_parent_then_learned_contact_then_existing_gap_guard')
        zero=torch.zeros_like(position)
        extra=torch.stack((torch.cat((position,zero),-1),torch.cat((velocity,zero),-1)),-2)*dt
        return torch.zeros_like(fields).index_copy(1,output_ids,extra)

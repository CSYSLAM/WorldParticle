"""Direct same-interval state correction using one shared latent (v33)."""
import math
import torch
from torch import nn

from .heterogeneous_backbone import build_plan, partition_generation
from .force_features import inputs


class DirectResponse(nn.Module):
    input_contract = 'direct_response_v33'

    def __init__(self, width=648, maximum_fraction=.08, excitation_gated=False, seed_preconditioned=False, velocity_ratio=1., global_gain_limit=2., actuator_trust=False, contact_trust=False,incremental_motion=False,material_strain=False,material_boundary=False,contact_increment_projection=False,independent_velocity=False,volume_strain=False,positive_volume=False,volume_deficit_floor=None,surface_time=False,temporal_dynamics=False,temporal_width=128,temporal_slots=8,temporal_noise=.03,grasp_mode_projection=False,learned_slip_correction=False,grasp_slip_expert=False,grasp_expert_mode='interface',complete_grasp_friction=False,surface_motion_budget=False,surface_defect_factor=1.5,surface_motion_version=1,surface_expert=False,surface_material_conditioning=False,surface_direction_readout=False,surface_velocity_budget_factor=1.,surface_direction_version=1,surface_direction_boundary=False,surface_residual_endpoint=False,surface_residual_endpoint_factor=6.,surface_residual_contact_hops=-1,surface_residual_contact_authority=False,surface_material_endpoint_filter=False,boundary_acceleration=False):
        super().__init__()
        self.excitation_gated = bool(excitation_gated)
        self.seed_preconditioned = bool(seed_preconditioned)
        self.actuator_trust=bool(actuator_trust)
        self.contact_trust=bool(contact_trust)
        self.grasp_mode_projection=bool(grasp_mode_projection)
        if self.grasp_mode_projection and not self.contact_trust:raise ValueError('Grasp mode projection requires contact-aware fields')
        self.contact_increment_projection=bool(contact_increment_projection)
        self.independent_velocity=bool(independent_velocity)
        self.learned_slip_correction=bool(learned_slip_correction)
        self.complete_grasp_friction=bool(complete_grasp_friction)
        if self.complete_grasp_friction and (not (self.contact_trust and self.contact_increment_projection and self.independent_velocity) or grasp_slip_expert):
            raise ValueError('Physical grasp completion requires independent contact fields and no competing learned expert')
        if self.learned_slip_correction and not (self.contact_trust and self.contact_increment_projection and self.independent_velocity):
            raise ValueError('Learned slip correction requires contact trust, increment projection and independent seed velocity')
        self.grasp_slip_expert=None
        if grasp_slip_expert:
            if not (self.contact_trust and self.contact_increment_projection and self.independent_velocity):
                raise ValueError('Grasp expert requires contact trust, increment projection and independent seed velocity')
            from .grasp_slip_expert import GraspSlipExpert
            self.grasp_slip_expert=GraspSlipExpert(width,mode=grasp_expert_mode)
        if self.contact_increment_projection and not self.contact_trust:raise ValueError('Contact increment projection requires the contact-map path')
        self.incremental_motion=bool(incremental_motion)
        self.boundary_acceleration=bool(boundary_acceleration)
        self.material_strain=bool(material_strain)
        self.surface_time=bool(surface_time)
        self.surface_motion_budget=bool(surface_motion_budget)
        self.surface_defect_factor=float(surface_defect_factor)
        self.surface_motion_version=int(surface_motion_version)
        self.surface_velocity_budget_factor=float(surface_velocity_budget_factor)
        self.surface_direction_version=int(surface_direction_version)
        self.surface_residual_endpoint=bool(surface_residual_endpoint)
        self.surface_residual_endpoint_factor=float(surface_residual_endpoint_factor)
        self.surface_residual_contact_hops=int(surface_residual_contact_hops)
        self.surface_residual_contact_authority=bool(surface_residual_contact_authority)
        self.surface_residual_normal_authority=True
        self.surface_residual_contact_mode='legacy'
        self.surface_gap_tolerance=.0015
        self.surface_legacy_scale=1.
        self.panel_flow = None
        self.panel_flow_fraction = 0.
        self.surface_material_endpoint_filter=bool(surface_material_endpoint_filter)
        self.surface_integrated_residual=False
        if self.surface_material_endpoint_filter and not self.surface_residual_endpoint:
            raise ValueError('Anisotropic material authority applies only to the new surface endpoint residual')
        if self.surface_residual_contact_authority and not (self.surface_residual_endpoint and self.contact_trust and self.contact_increment_projection):
            raise ValueError('Separate surface residual authority requires the endpoint/contact-increment path')
        if not -1<=self.surface_residual_contact_hops<=4:raise ValueError('Residual contact trust must be disabled or use 0..4 mesh rings')
        if self.surface_residual_endpoint and (not surface_direction_readout or self.surface_direction_version!=6 or not self.independent_velocity or not self.surface_motion_budget):
            raise ValueError('Residual surface endpoints require the mesh decoder and coupled independent endpoint velocity')
        if not math.isfinite(self.surface_residual_endpoint_factor) or not 1<=self.surface_residual_endpoint_factor<=8:
            raise ValueError('Residual surface endpoint factor must be within [1,8]')
        self.surface_direction_boundary=bool(surface_direction_boundary)
        if self.surface_direction_version not in (1,2,3,4,5,6):raise ValueError('Unknown surface direction version')
        if not math.isfinite(self.surface_velocity_budget_factor) or not 1<=self.surface_velocity_budget_factor<=8:
            raise ValueError('Surface velocity budget factor must be finite and in [1,8]')
        if self.surface_motion_version not in (1,2,3):raise ValueError('Unknown surface motion chart version')
        if self.surface_motion_budget and not (self.surface_time and self.independent_velocity):
            raise ValueError('Coupled surface motion requires typed surface and independent endpoint readouts')
        if not math.isfinite(self.surface_defect_factor) or self.surface_defect_factor<=0:
            raise ValueError('Positive finite surface defect scale required')
        self.temporal=None
        self.temporal_input={}
        self.temporal_pending=None
        if temporal_dynamics:
            if not material_strain or not volume_strain:raise ValueError('Temporal dynamics requires typed material and volume features')
            from .temporal_dynamics import TemporalDynamics
            self.temporal=TemporalDynamics(width,temporal_width,temporal_slots,temporal_noise)
        if self.surface_time and not self.material_strain:raise ValueError('Surface timing requires material strain features')
        self.volume_strain=bool(volume_strain)
        self.positive_volume=bool(positive_volume)
        self.volume_deficit_floor=volume_deficit_floor
        if (self.positive_volume or volume_deficit_floor is not None) and not self.volume_strain:raise ValueError('Volume constraints require volume readout')
        if volume_deficit_floor is not None and (not math.isfinite(volume_deficit_floor) or not 0<volume_deficit_floor<=1):raise ValueError('Volume deficit floor must be in (0,1]')
        if self.volume_strain and not self.material_strain:raise ValueError('Volume readout requires material strain directions')
        self.material_boundary=bool(material_boundary)
        if self.material_boundary and not self.material_strain:raise ValueError('Material boundary handling requires material directions')
        if self.material_strain and not self.incremental_motion:raise ValueError('Material directions require incremental-motion excitation')
        if self.incremental_motion and not self.seed_preconditioned:
            raise ValueError('Incremental motion directions require seed-conditioned forces')
        if self.incremental_motion:self.input_contract='direct_response_incremental_motion_v36'
        if self.material_strain:self.input_contract='direct_response_material_strain_v37'
        if self.volume_strain:self.input_contract='direct_response_material_volume_v39'
        if self.actuator_trust and not self.seed_preconditioned:
            raise ValueError('Actuator response trust requires the existing seed compliance cache')
        if self.seed_preconditioned and not self.excitation_gated:
            raise ValueError('Cached seed response requires excitation-scaled output directions')
        if self.seed_preconditioned and not self.incremental_motion:self.input_contract='direct_response_seed_conditioned_v35'
        self.maximum_fraction = float(maximum_fraction)
        self.velocity_ratio=float(velocity_ratio)
        self.global_gain_limit=float(global_gain_limit)
        if not math.isfinite(self.global_gain_limit) or self.global_gain_limit<2:
            raise ValueError('A finite positive geometric response gain limit of at least two required')
        if not math.isfinite(self.velocity_ratio) or not 0<=self.velocity_ratio<=1:
            raise ValueError('A finite endpoint-velocity ratio between zero and one required')
        if not math.isfinite(self.maximum_fraction) or not 0<=self.maximum_fraction<=1:
            raise ValueError('A finite bounded direct-correction fraction required')
        self.adapter = nn.Sequential(nn.Linear(28, 128), nn.SiLU(), nn.Linear(128, 28))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.local = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12))
        self.global_gain = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.velocity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12))
        self.step_scale = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        for head in (self.local, self.global_gain, self.velocity, self.step_scale):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        if self.material_strain:
            self.strain_node_adapter=nn.Linear(2,28,bias=False)
            nn.init.zeros_(self.strain_node_adapter.weight)
            self.strain_relation_gain=nn.Parameter(torch.zeros(2))
            self.material_local=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,2))
            self.material_velocity=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,2))
            for head in (self.material_local,self.material_velocity):
                nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        if self.volume_strain:
            self.volume_node_adapter=nn.Linear(2,28,bias=False)
            self.volume_relation_adapter=nn.Linear(2,8,bias=False)
            self.volume_local=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,1))
            self.volume_velocity=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,1))
            nn.init.zeros_(self.volume_node_adapter.weight);nn.init.zeros_(self.volume_relation_adapter.weight)
            for head in (self.volume_local,self.volume_velocity):
                nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
            if self.positive_volume:self.volume_gain=nn.Parameter(torch.zeros(()))
        if self.surface_time:
            self.surface_position=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,6))
            self.surface_velocity=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,6))
            for head in (self.surface_position,self.surface_velocity):
                nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        self.surface_expert=None
        self.surface_additive=None
        self.surface_direction_head=None
        if surface_direction_readout:
            if not self.surface_time:raise ValueError('Typed surface directions require the surface readout')
            if self.surface_direction_version==6:
                from .surface_dynamics_decoder import SurfaceDynamicsDecoder
                self.surface_direction_head=SurfaceDynamicsDecoder(width,residual_endpoint=self.surface_residual_endpoint)
            else:
                self.surface_direction_head=(nn.Sequential(nn.LayerNorm(width+34),nn.Linear(width+34,128),nn.SiLU(),nn.Linear(128,16))
                    if self.surface_direction_version==5 else nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,16 if self.surface_direction_version==4 else 4)))
            nn.init.zeros_(self.surface_direction_head[-1].weight);nn.init.zeros_(self.surface_direction_head[-1].bias)
        self.surface_material_adapter=None
        if surface_material_conditioning:
            if not self.surface_time:raise ValueError('Surface material conditioning requires typed surface readouts')
            self.surface_material_adapter=nn.Linear(4,width+2,bias=False)
            nn.init.zeros_(self.surface_material_adapter.weight)
        if surface_expert:
            if not self.surface_time:raise ValueError('Surface dynamics expert requires typed surface readouts')
            self.surface_expert=nn.Sequential(nn.LayerNorm(width+2),nn.Linear(width+2,128),nn.SiLU(),nn.Linear(128,12))
            nn.init.zeros_(self.surface_expert[-1].weight);nn.init.zeros_(self.surface_expert[-1].bias)
        self.last_latent = None
        self.last_velocity = None
        self.last_scale = None
        self.last_proposal = None
        self.last_seed_pose = None
        self.last_surface_raw_delta=None
        self.last_surface_residual_fields=None
        self.last_surface_additive_fields=None
        self.last_surface_original_velocity=None
        self.last_surface_original_raw_delta=None
        self.last_surface_readout_logits=None
        self.last_contact_trust=None
        self.last_unfiltered_update=None
        self.last_material_boundary=None
        self.last_seed_velocity=None

    def project_parameters(self):
        """Projected optimization keeps the zero-initialized gate trainable.

        A nonnegative smooth amplitude cannot have a nonzero derivative at
        a zero minimum. Instead the scalar gate is constrained after Adam;
        its gradient remains live at zero on the next training sample.
        """
        if self.positive_volume:
            with torch.no_grad():self.volume_gain.clamp_(0,1)

    @staticmethod
    def excitation_basis(polar):
        """Keep geometric directions, but give them no independent forcing.

        All scales are dimensionless physical displacements over this h.
        Uniform/dynamic motion remains available for learned time correction;
        only the zero-residual, zero-motion limit must be a fixed point.
        No scalar readback, solve, extra backbone or contact query is needed.
        """
        force, shift, velocity, geometry, gravity, neighbor = polar.unbind(-2)
        activity = (force.norm(dim=-1, keepdim=True)
                    + (shift-velocity).norm(dim=-1, keepdim=True)
                    + velocity.norm(dim=-1, keepdim=True)
                    + neighbor.norm(dim=-1, keepdim=True))
        geometry = geometry * (activity / (1 + activity))
        gravity = gravity * (activity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp_max(1)
        return torch.stack((force, shift, velocity, geometry, gravity, neighbor), -2)

    def encode_features(self,backbone,scene,features,*,retain_latent=False):
        """Trainable spatial encoding of weight-independent physical inputs."""
        smooth=getattr(backbone,'smooth_surface_pooling',False)
        key = (id(scene), partition_generation(scene), backbone.maximum_super_tokens,smooth)
        if not hasattr(scene, '_direct_hierarchy_plans'):
            scene._direct_hierarchy_plans = {}
        if key not in scene._direct_hierarchy_plans:
            scene._direct_hierarchy_plans = {key: build_plan(scene, backbone.maximum_super_tokens,smooth_surface_pooling=smooth)}
        nodes=features.nodes+self.adapter(features.nodes);relation=features.relation
        if self.material_strain:
            nodes=nodes+self.strain_node_adapter(features.strain_nodes)
            relation=relation+torch.nn.functional.pad(features.strain_relation*self.strain_relation_gain,(6,0))
        if self.volume_strain:
            nodes=nodes+self.volume_node_adapter(features.volume_nodes)
            relation=relation+self.volume_relation_adapter(features.volume_relation)
        stage_bias=getattr(self,'analytic_seed_bias',None)
        add_stage_bias = stage_bias is not None and not getattr(scene, 'inertial_response_features', False)
        plan = scene._direct_hierarchy_plans[key]
        encoded = backbone(scene, nodes, relation, features.material, features.mask, features.active,
                           plan=plan, retain_latent=retain_latent and not add_stage_bias)
        alignment = getattr(self, 'spatial_alignment', None)
        if alignment is not None:
            encoded = alignment(encoded.to(alignment.weight)).to(encoded)
        if add_stage_bias:
            encoded=encoded+stage_bias.to(encoded)
        return encoded

    def forward(self, backbone, scene, state, start, dt, *, residual=None, contact=None, seed_inverse=None, mass_inverse=None,
                prepared_features=None,prepared_latent=None,prepared_final_latent=None,geometric_plans=None,apply_contact=True):
        self.last_proposal = None
        self.last_seed_pose = None
        self.last_contact_trust=None
        self.last_unfiltered_update=None
        self.last_material_boundary=None
        self.last_seed_velocity=None
        self.last_surface_raw_delta=None
        self.last_surface_residual_fields=None
        if self.surface_additive is not None:
            self.surface_additive.last_contact_packet=None
            self.surface_additive.last_adapter_contact=None
            self.surface_additive.last_integrated_fields=None
        self.last_surface_additive_fields=None
        self.last_surface_original_velocity=None
        self.last_surface_original_raw_delta=None
        self.last_surface_readout_logits=None
        if self.training and torch.is_grad_enabled():
            self.last_seed_pose = {'x':state.x.detach(), 'q':state.q.detach()}
        if self.seed_preconditioned and seed_inverse is None and prepared_features is None:
            raise ValueError('The direct seed must supply its local preconditioner')
        features = prepared_features if prepared_features is not None else inputs(scene, state, start, dt, seed_residual=residual, contact=contact,
                          seed_inverse=seed_inverse if self.seed_preconditioned else None,
                          incremental_motion=self.incremental_motion,material_strain=self.material_strain,volume_strain=self.volume_strain,
                          volume_deficit_floor=self.volume_deficit_floor,
                          boundary_acceleration=self.boundary_acceleration)
        if prepared_final_latent is not None:
            if prepared_latent is not None or prepared_features is None:
                raise ValueError('Frozen final latents require raw prepared features and no other latent')
            latent=prepared_final_latent
            self.temporal_pending=None
        else:
            retain_latent = getattr(self.temporal, 'retain_spatial_latent', False)
            latent = (self.encode_features(backbone, scene, features, retain_latent=retain_latent)
                      if prepared_latent is None else prepared_latent)
            if self.temporal is not None:
                latent,self.temporal_pending=self.temporal(latent,features,start,dt,self.temporal_input)
        self.last_latent = latent
        if self.excitation_gated and not self.incremental_motion:
            # The encoder still sees the original geometric features. Only
            # the output basis changes, for BOTH position and velocity heads.
            from types import SimpleNamespace
            features = SimpleNamespace(**{**vars(features), 'polar':self.excitation_basis(features.polar)})
        coefficients = self.local(latent).tanh().to(state.x.dtype)
        scale = (2 * self.step_scale(latent).sigmoid()).to(state.x.dtype)
        local = self._readout(coefficients, features, scene.length) * self.maximum_fraction * scale
        def material_readout(head):
            coeff=head(torch.cat((latent,features.strain_nodes),-1)).tanh().to(state.x.dtype)
            translation=(coeff[...,None]*features.material_directions).sum(-2)*scene.length
            return torch.cat((translation,torch.zeros_like(translation)),-1)
        material_local=material_readout(self.material_local)*self.maximum_fraction*scale if self.material_strain else None
        def volume_readout(head):
            raw=head(torch.cat((latent,features.volume_nodes),-1))
            amplitude=(self.volume_gain.clamp(0,1)*raw.sigmoid() if self.positive_volume and head is self.volume_local else raw.tanh()).to(state.x.dtype)
            translation=amplitude*features.volume_direction*scene.length
            return torch.cat((translation,torch.zeros_like(translation)),-1)
        if self.volume_strain:material_local=material_local+volume_readout(self.volume_local)*self.maximum_fraction*scale
        # Geometry-only low-frequency aggregation: its basis and metric are
        # independent of all physical H terms. No online amplitude solve.
        from .geometric_response import split_response
        boundary=None
        if self.material_boundary:
            from .actuated_response import material_boundary_nodes
            boundary=material_boundary_nodes(scene,contact,state.x)
            self.last_material_boundary={'active_real_nodes':boundary.sum().detach(),
                'scope':'Only extra learned material increment is masked; physical state/DOFs/A1 and original readouts are unchanged'}
            delta=split_response(scene,state,local,latent,self.global_gain,gain_limit=self.global_gain_limit,plans=geometric_plans)
            extra=split_response(scene,state,material_local,latent,self.global_gain,gain_limit=self.global_gain_limit,plans=geometric_plans)
            if self.training and torch.is_grad_enabled():self.last_unfiltered_update=(delta+extra)*scene.dof[None]
            # Apply AFTER the global geometric split: a global mode could
            # otherwise put a removed material increment back on the boundary.
            delta=delta+extra*(~boundary)[...,None]
        else:
            if material_local is not None:local=local+material_local
            delta = split_response(scene, state, local, latent, self.global_gain,gain_limit=self.global_gain_limit,plans=geometric_plans)
        surface_ids=None
        if self.surface_time:
            version=(id(scene.kind),scene.kind._version,id(scene.movable),scene.movable._version)
            if getattr(scene,'_surface_time_version',None)!=version:
                # Static asset preprocessing, not a per-step dynamic selection.
                scene._surface_time_ids=torch.where((scene.kind==1)&scene.movable)[0]
                scene._surface_time_version=version
            surface_ids=scene._surface_time_ids
        from . import math3d as so3
        if self.independent_velocity:
            from .force_features import physical_displacement
            seed_v=physical_displacement(scene,state,start)/dt
            seed_w=so3.log(so3.multiply(state.q,so3.conjugate(start.q)))/dt
            self.last_seed_velocity=torch.cat((seed_v,seed_w),-1)
        with torch.no_grad():
            if self.last_seed_velocity is not None:
                seed_v=self.last_seed_velocity[...,:3].detach();seed_w=self.last_seed_velocity[...,3:].detach()
            else:
                seed_v = (state.x-start.x)/dt
                if self.seed_preconditioned and (scene.metadata.get('history_contract')=='rod_compliant_alm_v1'
                        or scene.metadata.get('contract')=='rod_compliant_alm_v1'):
                    seed_v=seed_v+(so3.rotate(state.q,scene.body_com)-so3.rotate(start.q,scene.body_com))/dt
                seed_w = so3.log(so3.multiply(state.q,so3.conjugate(start.q)))/dt
            if self.last_seed_pose is not None:
                self.last_seed_pose.update(v=seed_v.detach(),omega=seed_w.detach())
            linear_scale = (seed_v-start.v).norm(dim=-1,keepdim=True)
            gravity=scene.gravity.norm(dim=-1)
            if gravity.ndim:gravity=gravity[...,None]
            linear_scale = linear_scale + gravity*dt + 1e-6*scene.length/dt
            if self.surface_velocity_budget_factor!=1 and surface_ids is not None and len(surface_ids):
                linear_scale=linear_scale.index_copy(1,surface_ids,
                    linear_scale[:,surface_ids]*self.surface_velocity_budget_factor)
            angular_scale = (seed_w-start.omega).norm(dim=-1,keepdim=True) + 1e-6/dt
            if getattr(scene,'inertial_response_features',False):
                # The A1 readout only corrects velocity left over after the
                # solve. Direct integration must also express the impulse
                # from a collision or an actuated joint in this interval.
                force_motion=features.polar[...,0,:].norm(dim=-1,keepdim=True).to(linear_scale)
                torque_motion=features.axial[...,0,:].norm(dim=-1,keepdim=True).to(angular_scale)
                linear_scale=linear_scale+force_motion.clamp_max(.05)*scene.length/dt
                angular_scale=angular_scale+torque_motion.clamp_max(.15)/dt
        surface_input=(torch.cat((latent[:,surface_ids],features.strain_nodes[:,surface_ids]),-1)
                       if surface_ids is not None and len(surface_ids) else None)
        if self.surface_material_adapter is not None and surface_input is not None:
            from .surface_material_features import normalized_material
            material=normalized_material(scene,features,dt)[:,surface_ids]
            surface_input=surface_input+self.surface_material_adapter(material)
        surface_extra=self.surface_expert(surface_input) if self.surface_expert is not None and surface_input is not None else None
        direction_input=surface_input
        if self.surface_direction_head is not None and surface_input is not None and self.surface_direction_version==5:
            from .surface_material_features import normalized_material
            direction_input=torch.cat((surface_input,features.nodes[:,surface_ids],normalized_material(scene,features,dt)[:,surface_ids]),-1)
        surface_direction=None
        normal_context=None;normal_outputs=None;normal_direction=None;contact_direction=None
        if self.surface_direction_head is not None and surface_input is not None:
            if self.surface_direction_version==6:
                head=self.surface_direction_head
                if head.normal_bending is not None:
                    normal_ids,_,_,_,_,normal_outputs=head.graph(scene,surface_ids)
                    roles=head.contact_flags(scene,state,contact)[:,normal_ids]
                    normal_context=head.normal_context(scene,state,start,features,normal_ids,roles,contact)
                logits=head(scene,state,start,dt,features,latent,self.surface_material_adapter,contact,surface_ids,normal_context=normal_context,seed_velocity=self.last_seed_velocity)
            else:logits=self.surface_direction_head(direction_input)
            if self.surface_residual_endpoint:self.last_surface_readout_logits=logits
            if self.surface_direction_version==6 and head.contact_response is not None:
                offset=36 if normal_context is not None else 32
                channels=2 if head.contact_response_version==3 else 16
                contact_direction=logits[...,offset:offset+channels].contiguous().tanh().to(state.x.dtype)
                if head.contact_response_version==3:
                    contact_direction=torch.cat((contact_direction[...,:1].clamp_min(0),contact_direction[...,1:]),-1)
            if normal_context is not None:
                # Preserve the legacy contiguous 32-channel arithmetic.
                # Extra channels must not change its CUDA reduction layout.
                normal_direction=logits[...,32:36].contiguous().tanh().to(state.x.dtype)
                surface_direction=logits[...,:32].contiguous().tanh().to(state.x.dtype)
            elif contact_direction is not None:surface_direction=logits[...,:32].contiguous().tanh().to(state.x.dtype)
            else:surface_direction=logits.tanh().to(state.x.dtype)
            if getattr(self,'surface_causal_warmup',False):
                from .temporal_dynamics import PREFIX
                valid=self.temporal_input.get(PREFIX+'valid')
                confidence=(valid.to(surface_direction).mean(-1) if valid is not None else surface_direction.new_zeros(len(surface_direction)))
                surface_direction=surface_direction*confidence[:,None,None]
                if normal_direction is not None:normal_direction=normal_direction*confidence[:,None,None]
                if contact_direction is not None:contact_direction=contact_direction*confidence[:,None,None]
        grip_defect_scale=None
        if surface_direction is not None and self.surface_direction_boundary:
            from .actuated_response import material_boundary_nodes
            grip_boundary=material_boundary_nodes(scene,contact,state.x)[:,surface_ids]
            if self.surface_residual_endpoint:
                # Preserve the old typed boundary behavior. The separate
                # residual may learn seed-slip cancellation at the grip;
                # the existing contact map still owns its Coulomb bound.
                surface_direction=torch.cat((surface_direction[...,:16].masked_fill(grip_boundary[...,None],0.),surface_direction[...,16:]),-1)
            else:surface_direction=surface_direction.masked_fill(grip_boundary[...,None],0.)
            contact_velocity_factor=getattr(self,'surface_contact_velocity_factor',1.)
            ratio=torch.where(grip_boundary,contact_velocity_factor/self.surface_velocity_budget_factor,1.)[...,None]
            linear_scale=linear_scale.index_copy(1,surface_ids,linear_scale[:,surface_ids]*ratio)
            contact_defect_factor=getattr(self,'surface_contact_defect_factor',1.5)
            grip_defect_scale=torch.where(grip_boundary,contact_defect_factor/self.surface_defect_factor,1.)[...,None]
        def directional_field(first,offset_override=None,coefficients=None):
            direction=features.material_directions[:,surface_ids]
            if self.surface_direction_version>=2:
                # A1 activity was already multiplied into this geometry.
                # Reapplying its tiny resolved motion prevents N correcting
                # an under-resolved bending response. Decode direction
                # independently of amplitude; the physical O(h) endpoint
                # bound and O(h²) motion chart still limit the prediction.
                activity=features.polar[:,surface_ids,:3].norm(dim=-1).sum(-1)
                direction=direction/activity.clamp_min(1e-6)[...,None,None]
                direction=direction/(direction.square().sum(-1,keepdim=True)+1e-4).sqrt()
            channels=2;offset=first
            if self.surface_direction_version>=4:
                polar=features.polar[:,surface_ids]
                polar=polar/(polar.square().sum(-1,keepdim=True)+1e-10).sqrt()
                direction=torch.cat((polar,direction),-2);channels=8;offset=0 if first==0 else 8
            if offset_override is not None:offset=offset_override
            values=surface_direction if coefficients is None else coefficients
            translation=(values[...,offset:offset+channels,None]*direction).sum(-2)
            if self.surface_direction_version<3:translation=translation*scene.length
            field=torch.cat((translation,torch.zeros_like(translation)),-1)
            return state.x.new_zeros((*state.x.shape[:-1],6)).index_copy(1,surface_ids,field)
        def surface_readout(head):
            raw=head(surface_input)
            if surface_extra is not None:raw=raw+(surface_extra[...,:6] if head is self.surface_position else surface_extra[...,6:])
            coeff=raw.tanh().to(state.x.dtype)
            translation=(coeff[...,None]*features.polar[:,surface_ids]).sum(-2)*scene.length
            field=torch.cat((translation,torch.zeros_like(translation)),-1)
            return state.x.new_zeros((*state.x.shape[:-1],6)).index_copy(1,surface_ids,field)
        if surface_ids is not None and len(surface_ids):
            extra=surface_readout(self.surface_position)*self.maximum_fraction*scale
            if surface_direction is not None:
                if self.surface_direction_version>=3:
                    if self.maximum_fraction>0:extra=extra+directional_field(0)*(2*dt*linear_scale)
                else:extra=extra+directional_field(0)*self.maximum_fraction*scale
            # A local timing residual, outside the old global gain map.
            delta=delta+extra
            if self.last_unfiltered_update is not None:self.last_unfiltered_update=self.last_unfiltered_update+extra*scene.dof[None]
        velocity = self._readout(self.velocity(latent).tanh().to(state.x.dtype), features, scene.length)
        if self.material_strain:
            extra_velocity=material_readout(self.material_velocity)
            if self.volume_strain:extra_velocity=extra_velocity+volume_readout(self.volume_velocity)
            if boundary is not None:extra_velocity=extra_velocity*(~boundary)[...,None]
            velocity=velocity+extra_velocity
        if surface_ids is not None and len(surface_ids):velocity=velocity+surface_readout(self.surface_velocity)
        if surface_direction is not None and self.surface_direction_version<3:velocity=velocity+directional_field(2)
        raw_velocity = velocity * self.maximum_fraction * self.velocity_ratio / dt
        if surface_direction is not None and self.surface_direction_version>=3 and self.maximum_fraction>0:
            raw_velocity=raw_velocity+directional_field(2)*(2*linear_scale*self.velocity_ratio)
        if self.actuator_trust:
            from .actuated_response import trusted_response
            delta=trusted_response(scene,state,delta,dt,seed_inverse)
            raw_velocity=trusted_response(scene,state,raw_velocity,dt,seed_inverse)
        def bound(value, limit):
            norm=value.norm(dim=-1,keepdim=True)
            return value*(limit/(norm.clamp_min(1e-12)+limit))
        # Endpoint compensation scales with this interval's change in speed,
        # rather than the scene-size/h scale alone (which can be enormous).
        self.last_velocity = torch.cat((bound(raw_velocity[...,:3],linear_scale),
                                        bound(raw_velocity[...,3:],angular_scale)),-1)
        base_surface_velocity=self.last_velocity if self.surface_residual_contact_authority else None
        self.last_surface_original_velocity=base_surface_velocity
        residual_position=None
        if self.surface_residual_endpoint and surface_direction is not None and self.maximum_fraction>0:
            from .surface_motion_readout import bounded_endpoint_residual
            limit=self.surface_residual_endpoint_factor*linear_scale[:,surface_ids]
            extra=directional_field(2,offset_override=16)*(self.surface_residual_endpoint_factor*linear_scale)
            if self.surface_material_endpoint_filter:
                from .surface_motion_readout import material_endpoint_field
                extra=material_endpoint_field(scene,state,features,dt,surface_ids,extra,contact)
            if self.actuator_trust:extra=trusted_response(scene,state,extra,dt,seed_inverse)
            extra=extra[:,surface_ids,:3]
            if self.surface_residual_contact_hops>=0:
                protected,fringe=self.surface_direction_head.contact_neighborhood(scene,state,contact,surface_ids,self.surface_residual_contact_hops,outer_ring=True)
                trust=torch.where(protected,0.,torch.where(fringe,.5,1.)).to(extra)
                extra=extra*trust[...,None]
            normal_trust=None
            if normal_context is not None:
                protected,fringe=self.surface_direction_head.contact_neighborhood(scene,state,contact,surface_ids,2,outer_ring=True)
                normal_trust=torch.where(protected,0.,torch.where(fringe,.5,1.)).to(extra)
                normal_directions=normal_context[2][:,normal_outputs]
                normal_velocity=(normal_directions*normal_direction[...,:2,None]).sum(-2)
                extra=extra+normal_velocity*limit*normal_trust[...,None]
            old=self.last_velocity[:,surface_ids]
            contact_trust=None
            contact_slip=None
            if contact_direction is not None:
                active,fringe=head.driven_contact_neighborhood(scene,state,contact,surface_ids)
                contact_trust=torch.where(active,1.,torch.where(fringe,.5,0.)).to(extra)
                if head.contact_response_version==3:
                    contact_slip=-head.contact_tangent.to(extra)
                    contact_slip=contact_slip*(limit/contact_slip.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
                    extra=extra+contact_slip*contact_direction[...,:1]*contact_trust[...,None]
                else:
                    contact_extra=directional_field(0,offset_override=0,coefficients=contact_direction)[:,surface_ids,:3]
                    extra=extra+contact_extra*limit*contact_trust[...,None]
            new=bounded_endpoint_residual(old[...,:3],extra,limit)
            self.last_velocity=self.last_velocity.index_copy(1,surface_ids,torch.cat((new,old[...,3:]),-1))
            if surface_direction.shape[-1]>=32:
                # A separate O(h²) integration defect can match genuine
                # native within-step curvature beyond the midpoint impulse.
                residual_position=directional_field(0,offset_override=24)*(.25*dt*self.surface_residual_endpoint_factor*linear_scale)
                if normal_context is not None:
                    normal_position=(normal_directions*normal_direction[...,2:4,None]).sum(-2)
                    value=normal_position*(.25*dt*limit)*normal_trust[...,None]
                    residual_position=residual_position.index_add(1,surface_ids,torch.cat((value,torch.zeros_like(value)),-1))
                if self.surface_material_endpoint_filter:
                    residual_position=material_endpoint_field(scene,state,features,dt,surface_ids,residual_position,contact)
                if self.actuator_trust:residual_position=trusted_response(scene,state,residual_position,dt,seed_inverse)
                if self.surface_residual_contact_hops>=0:residual_position=residual_position*torch.ones_like(residual_position[...,0]).index_copy(1,surface_ids,trust)[...,None]
                if contact_direction is not None:
                    if head.contact_response_version==3:
                        value=contact_slip*contact_direction[...,:1]*contact_direction[...,1:2]*(.25*dt)*contact_trust[...,None]
                    else:
                        value=directional_field(0,offset_override=8,coefficients=contact_direction)[:,surface_ids,:3]
                        value=value*(.25*dt*limit)*contact_trust[...,None]
                    residual_position=residual_position.index_add(1,surface_ids,torch.cat((value,torch.zeros_like(value)),-1))
        if self.surface_motion_budget:
            from .surface_motion_readout import coupled_increment
            base_raw_delta=delta
            if self.surface_residual_contact_authority:self.last_surface_original_raw_delta=base_raw_delta
            if self.surface_integrated_residual:
                # Integrate ONLY the new endpoint impulse. Otherwise the
                # existing raw-position defect subtracts almost all of its
                # same-step motion when the old position heads are frozen.
                if base_surface_velocity is None or self.surface_motion_version!=1:
                    raise ValueError('Integrated residual needs separate midpoint contact authority')
                delta=delta+.5*dt*(self.last_velocity-base_surface_velocity)
            if residual_position is not None:delta=delta+residual_position
            self.last_surface_raw_delta=delta
            delta=coupled_increment(scene,start,delta,self.last_velocity,self.last_seed_velocity,dt,
                surface_ids,factor=self.surface_defect_factor,version=self.surface_motion_version,
                defect_budget_scale=grip_defect_scale)
            if self.surface_residual_contact_authority and surface_ids is not None and len(surface_ids):
                base_delta=coupled_increment(scene,start,base_raw_delta,base_surface_velocity,self.last_seed_velocity,dt,
                    surface_ids,factor=self.surface_defect_factor,version=self.surface_motion_version,
                    defect_budget_scale=grip_defect_scale)
                self.last_surface_residual_fields=torch.stack((delta-base_delta,(self.last_velocity-base_surface_velocity)*dt),-2)*scene.dof[None,:,None,:]
            if self.training and torch.is_grad_enabled():self.last_unfiltered_update=delta*scene.dof[None]
        if self.surface_legacy_scale!=1 and surface_ids is not None and len(surface_ids):
            # Explicit experimental replacement of the old surface prior.
            # Other types and the shared encoder retain their old outputs.
            delta=delta.index_copy(1,surface_ids,delta[:,surface_ids]*self.surface_legacy_scale)
            self.last_velocity=self.last_velocity.index_copy(1,surface_ids,
                self.last_velocity[:,surface_ids]*self.surface_legacy_scale)
        if self.surface_additive is not None and surface_ids is not None and len(surface_ids) and self.maximum_fraction>0:
            # This is added after the entire legacy chart, not inside its
            # bounds. Zero output therefore leaves old position/velocity
            # arithmetic unchanged. Only the added field gets new authority.
            coupling_confidence=None
            if getattr(self,'surface_coupling_causal_warmup',False):
                from .temporal_dynamics import PREFIX
                valid=self.temporal_input.get(PREFIX+'valid')
                from .surface_body_response import components
                if prepared_final_latent is not None and valid is None and components(scene)[1]:
                    raise ValueError('Cached final latents need explicit history validity for coupling warmup')
                coupling_confidence=(valid.to(latent).mean(-1) if valid is not None else latent.new_zeros(len(latent)))
            extra_position,extra_velocity=self.surface_additive(scene,state,start,dt,features,
                latent,contact,surface_ids,linear_scale,base_position=delta,base_velocity=self.last_velocity,
                seed_velocity=self.last_seed_velocity,angular_budget=angular_scale,
                causal_confidence=coupling_confidence)
            body_position=self.surface_additive.last_body_position
            body_velocity=self.surface_additive.last_body_velocity
            body_fields=None
            if body_position is not None:
                delta=delta+body_position;self.last_velocity=self.last_velocity+body_velocity
                body_fields=torch.stack((body_position,body_velocity*dt),-2)*scene.dof[None,:,None,:]
            extra_fields=torch.stack((extra_position,extra_velocity*dt),-2)*scene.dof[None,:,None,:]
            self.last_surface_residual_fields=extra_fields
            if self.surface_additive.last_integrated_fields is not None:
                # The replaced old material field belongs to the BASE
                # before contact mapping, not a negative residual applied
                # after that nonlinear map. Only the new h*delta_v is extra.
                self.last_surface_residual_fields=self.surface_additive.last_integrated_fields
            chart=self.surface_additive.last_chart_correction
            if chart is not None:delta=delta+chart
            self.last_surface_additive_fields=(extra_fields if chart is None else
                extra_fields+torch.stack((chart,torch.zeros_like(chart)),-2)*scene.dof[None,:,None,:])
            if body_fields is not None:self.last_surface_additive_fields=self.last_surface_additive_fields+body_fields
            delta=delta+extra_position
            self.last_velocity=self.last_velocity+extra_velocity
            if self.training and torch.is_grad_enabled():self.last_unfiltered_update=delta*scene.dof[None]
        if (self.panel_flow is not None and apply_contact and surface_ids is not None and len(surface_ids)
                and self.maximum_fraction > 0):
            delta, self.last_velocity = self.panel_flow.correction(
                scene, state, start, dt, contact, surface_ids, delta, self.last_velocity,
                self.last_seed_velocity, self.panel_flow_fraction)
        volumetric_budget = None
        volumetric = getattr(self, 'volumetric', None)
        if volumetric is not None and scene.inertial_coupled_readout:
            from .volumetric_response import material_groups
            plan = material_groups(scene)
            if plan is not None:
                shift, rate_dt = volumetric(scene, latent, features, dt, plan)
                delta = delta + torch.cat((shift, torch.zeros_like(shift)), -1)
                self.last_velocity = self.last_velocity + torch.cat((rate_dt, torch.zeros_like(rate_dt)), -1) / dt
                volumetric_budget = torch.maximum(shift.norm(dim=-1, keepdim=True),
                                                  rate_dt.norm(dim=-1, keepdim=True))
        if apply_contact and self.contact_trust and contact is not None:
            if mass_inverse is None:raise ValueError('Contact trust requires the existing inertial whitening cache')
            from .contact_response_trust import filter_fields_with_surface_residual
            if self.training and torch.is_grad_enabled() and self.last_unfiltered_update is None:
                self.last_unfiltered_update=delta*scene.dof[None]
            fields=torch.stack((delta,self.last_velocity*dt),-2)*scene.dof[None,:,None,:]
            expert_target=None;expert_audit=None
            if self.grasp_slip_expert is not None:
                extra,expert_audit=self.grasp_slip_expert(scene,state,start,latent,dt,contact,self.last_seed_velocity)
                if expert_audit is not None:fields=fields+extra;expert_target=extra
            grasp_audit=None
            if self.grasp_mode_projection:
                from .grasp_mode_projection import project
                fields,grasp_audit=project(scene,state,fields,contact)
            fields,self.last_contact_trust=filter_fields_with_surface_residual(scene,state,start,
                fields,dt,contact,mass_inverse,
                surface_residual=self.last_surface_residual_fields,
                surface_contact_response=(self.surface_additive if self.surface_additive is not None and
                    self.surface_additive.last_contact_packet is not None else None),
                surface_residual_normal_authority=self.surface_residual_normal_authority,
                surface_residual_mode=self.surface_residual_contact_mode,
                surface_gap_tolerance=self.surface_gap_tolerance,
                preserve_relative=self.contact_increment_projection,
                allow_seed_slip_correction=self.learned_slip_correction or expert_target is not None,
                seed_velocity=self.last_seed_velocity,correction_target_fields=expert_target,
                expert_object_motion=self.grasp_slip_expert is not None and self.grasp_slip_expert.mode=='center',
                complete_grasp_friction=self.complete_grasp_friction,
                allow_surface_slip_correction=getattr(self,'surface_learned_slip_correction',False) and self.learned_slip_correction,
                allow_surface_normal_correction=getattr(self,'surface_normal_correction',False) and self.learned_slip_correction)
            if grasp_audit is not None and self.last_contact_trust is not None:
                self.last_contact_trust['grasp_mode_projection']=grasp_audit
            if expert_audit is not None and self.last_contact_trust is not None:
                self.last_contact_trust['grasp_slip_expert']=expert_audit
            delta=fields[...,0,:];self.last_velocity=fields[...,1,:]/dt
        if getattr(scene,'inertial_coupled_readout',False):
            from .inertial_motion_readout import couple
            for pinned_response in (getattr(self, 'pinned_surface_transport', None),
                                    getattr(self, 'pinned_surface_twist', None)):
                if pinned_response is not None:
                    fields = pinned_response(scene, start, state, latent, dt)
                    if fields is not None:
                        delta = delta + fields[0]
                        self.last_velocity = self.last_velocity + fields[1]
            span = getattr(self, 'pinned_surface_span', None)
            if span is not None:
                fields = span(scene, start, latent, dt)
                if fields is not None:
                    delta = delta + fields[0]
                    self.last_velocity = self.last_velocity + fields[1]
            strain = getattr(self, 'surface_strain', getattr(self, 'pinned_surface_strain', None))
            for material in (strain, getattr(self, 'unloaded_pinned_surface_strain', None)):
                if material is not None:
                    fields = material(scene, start, latent, dt, contact=contact)
                    if fields is not None:
                        delta = delta + fields[0]
                        self.last_velocity = self.last_velocity + fields[1]
            curvature = getattr(self, 'surface_curvature', None)
            if curvature is not None:
                fields = curvature(scene, start, latent, dt, contact=contact)
                if fields is not None:
                    delta = delta + fields[0]
                    self.last_velocity = self.last_velocity + fields[1]
            grasp_curvature = getattr(self, 'grasp_surface_curvature', None)
            if grasp_curvature is not None:
                fields = grasp_curvature(scene, start, latent, dt, contact=contact)
                if fields is not None:
                    delta = delta + fields[0]
                    self.last_velocity = self.last_velocity + fields[1]
            rigid_head=getattr(self,'rigid_contact_readout',None)
            if rigid_head is not None and scene.metadata.get('contract') in (
                    'rigid_contact_primal_dual_v21', 'elastic_surface_joint_contact_v38'):
                rigid_delta,rigid_rate=rigid_head(scene,latent,features,dt,start=start)
                delta=delta+rigid_delta
                self.last_velocity=self.last_velocity+rigid_rate
            delta,self.last_velocity=couple(scene,delta,self.last_velocity,dt,
                                            additional_linear_budget=volumetric_budget)
        return delta * scene.dof[None]

    def record_proposal(self, scene, current, update, move):
        if self.training and torch.is_grad_enabled():
            if self.last_unfiltered_update is not None:update=self.last_unfiltered_update
            self.last_proposal=move(scene,current,update,torch.ones_like(current.x[...,0]))

    @staticmethod
    def _readout(coefficients, features, length):
        translation = (coefficients[..., :6, None] * features.polar).sum(-2) * length
        rotation = (coefficients[..., 6:, None] * features.axial).sum(-2)
        return torch.cat((translation, rotation), -1)

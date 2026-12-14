"""Independent expanded collision query and bounded pose-motion envelope."""
import copy
import math
import torch
from newton.solvers import SolverBase
from . import math3d as so3
from .data import State
from .rigid_collision import RigidContacts, replay_collision, supports_collision_replay


def read_step_checks(diagnostic):
    """Read the commit predicate and requested scalar diagnostics together."""
    if not diagnostic.pop('_rigid_step_checks_on_device',False):
        return bool(diagnostic['accepted'].all())
    values={
        'finite': diagnostic['finite'],
        'min_alpha_host': diagnostic['min_alpha'].reshape(()),
    }
    for key in ('minimum_contact_normal_physical_separation','rigid_plane_readout_bodies','rigid_plane_impact_bodies'):
        if diagnostic.get(key) is not None:
            values[key]=diagnostic[key]
    # The stateless rigid step owns exactly one physical batch.
    accepted,*scalars=torch.stack([diagnostic['accepted'].reshape(()),*values.values()]).tolist()
    diagnostic.update(zip(values,scalars))
    diagnostic['finite']=bool(diagnostic['finite'])
    for key in ('rigid_plane_readout_bodies','rigid_plane_impact_bodies'):
        if key in values:
            diagnostic[key]=int(diagnostic[key])
    return bool(accepted)


class CollisionOracle:
    def __init__(self,model,scene,wp,newton,*,motion_budget=None):
        self.wp=wp;self.scene=scene;self.source_model=model
        self.motion_budget=.05*scene.length if motion_budget is None else float(motion_budget)
        if not math.isfinite(self.motion_budget) or self.motion_budget<=0:raise ValueError('Finite positive detection motion budget required')
        # Only detection gap changes; mass, geometry, material margin and
        # force coefficients remain the original asset. Pair gap padding is
        # larger than the sum of both endpoints' allowed surface travel.
        self.query_model=copy.copy(model)
        self.query_model.shape_gap=wp.array(model.shape_gap.numpy()+self.motion_budget/.85,dtype=wp.float32,device=model.device)
        from .rigid_contact_capacity import capacity as complete_capacity
        capacity,self.capacity_policy=complete_capacity(model,scene,newton)
        self.declared_contact_capacity=capacity
        self.bounded_analytic_buffers=scene.metadata.get('bounded_analytic_contact_buffers')=='current_expanded_aabb_v146'
        matching={}
        if scene.metadata.get('cross_step_contact_history'):
            from .rigid_contact_memory import validate_policy
            policy=validate_policy(scene.metadata['contact_matching_policy'])
            if scene.metadata['contact_history_capacity']!=capacity:raise ValueError('Contact history/query capacity differs')
            matching={'contact_matching':policy['mode'],'contact_matching_pos_threshold':policy['position_threshold'],
                      'contact_matching_normal_dot_threshold':policy['normal_dot_threshold']}
        self._matching_options=matching;self._newton=newton
        self.capacity_reallocations=[];self.maximum_aabb_pair_bound=0
        if self.bounded_analytic_buffers:
            from .analytic_contact_capacity import AnalyticAabbCapacity
            self.aabb_counter=AnalyticAabbCapacity(self.query_model,wp,newton)
            capacity=min(1024,capacity)
            self.capacity_policy='complete_current_expanded_aabb_two_witness_bound_with_accepted_cache'
        self.pipeline=newton.CollisionPipeline(self.query_model,deterministic=True,rigid_contact_max=capacity,**matching)
        self.contacts=self.pipeline.contacts();self.query_state=self.query_model.state();self.queries=0
        self.maximum_candidate_count=0;self.maximum_allocated_contact_capacity=capacity
        self.capture_collision = False
        self.collision_graph = None

    def enable_collision_graph(self):
        self.capture_collision = (not self.bounded_analytic_buffers and
                                  not self.scene.metadata.get('cross_step_contact_history') and
                                  supports_collision_replay(self.pipeline, self.query_model))

    def query(self,state):
        if len(state.x)!=1:raise ValueError('First contact runtime explicitly requires batch_size=1')
        if self.scene.metadata.get('cross_step_contact_history') and not self.bounded_analytic_buffers:
            from .rigid_contact_memory import restore_query
            restore_query(self,state)
        n=self.scene.world
        pose=self.wp.to_torch(self.query_state.body_q)
        pose[:,:3].copy_((state.x[0,:n]-so3.rotate(state.q[0,:n],self.scene.body_com[:n])).detach())
        pose[:,3:].copy_(state.q[0,:n].detach())
        if self.bounded_analytic_buffers:
            from .rigid_contact_memory import validate,restore_query
            validate(self.scene,state)
            plan=self.aabb_counter.measure(self.query_state)
            self.maximum_aabb_pair_bound=max(self.maximum_aabb_pair_bound,plan['overlapping_aabb_pairs_before_filters'])
            previous_count=int(state.history['contact_match_count'][0,0])
            required=max(1024,min(self.declared_contact_capacity,plan['primitive_witness_bound']),previous_count)
            if required>len(self.contacts.rigid_contact_shape0):
                capacity=min(self.declared_contact_capacity,1<<(required-1).bit_length())
                if capacity<required:raise ValueError('Accepted contact cache exceeds declared complete witness capacity')
                # Both geometry and all accepted history are owned snapshots.
                # Drop old internal buffers before allocating their replacement.
                del self.contacts,self.pipeline
                import gc
                gc.collect()
                self.pipeline=self._newton.CollisionPipeline(self.query_model,deterministic=True,
                    rigid_contact_max=capacity,**self._matching_options)
                self.contacts=self.pipeline.contacts()
                self.capacity_reallocations.append({'before_query':self.queries,'required':required,
                    'allocated':capacity,'accepted_cached_rows':previous_count,
                    'complete_geometry_witness_bound':plan['primitive_witness_bound']})
                self.maximum_allocated_contact_capacity=max(self.maximum_allocated_contact_capacity,capacity)
            restore_query(self,state)
        replay_collision(self)
        self.queries+=1
        result=RigidContacts.snapshot(self.query_model,self.contacts,self.wp)
        if self.scene.metadata.get('cross_step_contact_history'):
            from .rigid_contact_memory import capture_query
            if len(result.owners)!=result.source_count:raise ValueError('Matched history requires a complete valid sorted contact stream')
            self.contact_history_proposal=capture_query(self)
        self.maximum_candidate_count=max(self.maximum_candidate_count,result.source_count)
        return result

    def motion(self,start,trial):
        angle=so3.log(so3.multiply(trial.q,so3.conjugate(start.q))).norm(dim=-1)
        travel=(trial.x-start.x).norm(dim=-1)+self.scene.body_radius*angle
        finite=torch.isfinite(travel).all(-1)
        valid=finite&(travel.masked_fill(~self.scene.movable,0.0).amax(-1)<=self.motion_budget)
        return valid,travel


class ContactExampleSolver(SolverBase):
    """Native State I/O with geometry queries, never a VBD constructor/step."""
    def __init__(self,model,scene,initial,dt,wp,newton,source_model,*,learned=True,analytic_fallback=None,
                 plane_readout=None,causal_history=False,support_readout=None):
        super().__init__(source_model)
        self.network=model;self.source_model=source_model;self.scene=scene;self.dt=dt;self.wp=wp;self.learned=learned
        if analytic_fallback is not None and (not learned or not model.config.get('direct_inertial_prediction')
                or analytic_fallback.config.get('direct_inertial_prediction') or scene.metadata.get('cross_step_contact_history')):
            raise ValueError('Rigid fallback requires learned inertial prediction and an analytic model without retained contacts')
        self.analytic_fallback=analytic_fallback
        self.analytic_fallback_attempts=0
        self.analytic_tangent_fallback_attempts=0
        self.support_readout=support_readout
        if (support_readout is not None or scene.metadata.get('packed_rigid_static_support',False)):
            if not learned or not model.config.get('direct_inertial_prediction'):
                raise ValueError('Packed support requires learned inertial rigid dynamics')
            scene.metadata['rigid_static_support_velocity']=True
        if causal_history and (not learned or getattr(getattr(model,'direct_response',None),'temporal',None) is None
                or scene.metadata.get('cross_step_contact_history')):
            raise ValueError('Causal history requires a temporal readout and fresh rigid geometry')
        self.causal_history=causal_history
        self._accepted_history=None
        self._history_model=None
        self.causal_history_commits=0
        if plane_readout is not None:
            if not learned or not model.config.get('inertial_coupled_readout') or scene.metadata.get('cross_step_contact_history'):
                raise ValueError('Plane readout requires coupled inertial inference without retained rigid contacts')
            from .rigid_plane_readout import RigidPlaneGeometry
            if RigidPlaneGeometry.static_plane(source_model,newton) is not None:
                scene.rigid_plane_geometry=RigidPlaneGeometry(source_model,scene,newton)
                scene.rigid_plane_readout=plane_readout
        budget=model.config.get('native_contact_motion_budget') if scene.metadata.get('contract') in ('rod_shape_contact_com_v40','rod_finite_joint_contact_com_v143') else None
        self.oracle=CollisionOracle(source_model,scene,wp,newton,motion_budget=budget)
        self.steps=0;self.on_substep=None;self.last_diagnostic=None;self.contact_exports=0

    def set_rigid_history_update(self,update):
        """Accept a fresh-snapshot request; retained contact caches are separate.

        This backend performs its own fresh collision query on every step.
        It cannot silently honor a request to reuse source solver history.
        """
        if not bool(update):raise ValueError('Retained rigid contact cache requires a separate history contract')

    @property
    def supported_observables(self):
        from .contact_observables import enabled
        return frozenset({self.ObservableKind.CONTACT_F}) if enabled(self.scene) else frozenset()

    def read(self,state):
        pose=self.wp.to_torch(state.body_q).double();q=so3.normalize(pose[:,3:]);n=len(pose)
        x=pose[:,:3]+so3.rotate(q,self.scene.body_com[:n]);velocity=self.wp.to_torch(state.body_qd).double()
        return State(torch.cat((x,x.new_zeros(1,3)))[None],torch.cat((q,q.new_tensor([[0.,0.,0.,1.]])))[None],torch.cat((velocity[:,:3],x.new_zeros(1,3)))[None],torch.cat((velocity[:,3:],x.new_zeros(1,3)))[None])

    @torch.no_grad()
    def step(self,state_in,state_out,control,contacts,dt,*,observables=None):
        from . import contact_observables as readout
        readout.validate(self,observables,contacts)
        if dt!=self.dt:raise ValueError('Authored contact timestep changed')
        start=self.read(state_in);candidates=self.oracle.query(start)
        self.scene.candidates=candidates;self.scene.geometry_oracle=self.oracle
        wrench=self.wp.to_torch(state_in.body_f).double();zero=start.x.new_zeros(1,1,3)
        force=torch.cat((wrench[:,:3][None],zero),1);torque=torch.cat((wrench[:,3:][None],zero),1)
        active_model=self.network
        if self.causal_history and self._history_model is active_model:
            start.history=self._accepted_history
        sg_runner=getattr(self,'_super_graph',None)
        if sg_runner is None:
            from .rigid_super_graph import RigidSuperGraphRunner
            sg_runner=RigidSuperGraphRunner();self._super_graph=sg_runner
        if sg_runner.can_run(self,start,candidates):
            sg_out=sg_runner.run(self,start,candidates,force,torque,dt)
            if sg_out is not None:
                result,diagnostic,sup_cnt=sg_out
                self.last_diagnostic=diagnostic
                if sup_cnt is not None:diagnostic['rigid_static_support_bodies']=sup_cnt
                prepared=readout.prepare(self,diagnostic,contacts,observables)
                n=self.scene.world;pose=self.wp.to_torch(state_out.body_q);velocity=self.wp.to_torch(state_out.body_qd)
                pose[:,:3].copy_(result.x[0,:n]-so3.rotate(result.q[0,:n],self.scene.body_com[:n]));pose[:,3:].copy_(result.q[0,:n])
                velocity[:,:3].copy_(result.v[0,:n]);velocity[:,3:].copy_(result.omega[0,:n])
                readout.commit(self,prepared,contacts,observables);self.steps+=1
                if self.causal_history:
                    self._accepted_history=result.history;self._history_model=active_model
                    self.causal_history_commits+=int(result.history is not None)
                if self.on_substep is not None:self.on_substep(state_out)
                return
            self.scene.candidates=candidates;self.scene._graph_signature=None
        if self.causal_history and self._history_model is active_model:
            start.history=self._accepted_history
        result,diagnostic=active_model(self.scene,start,dt,learned=self.learned,force=force,torque=torque)
        accepted=read_step_checks(diagnostic)
        if not accepted and (tangent:=getattr(self.scene,'rigid_tangent_readout',None)) is not None:
            # Retry the same witnesses and accepted input history before any
            # native state, contact export or history commit.
            self.analytic_tangent_fallback_attempts+=1
            self.scene.rigid_tangent_readout=None
            try:
                result,diagnostic=active_model(self.scene,start,dt,learned=self.learned,force=force,torque=torque)
            finally:
                self.scene.rigid_tangent_readout=tangent
            accepted=read_step_checks(diagnostic)
        if not accepted and self.analytic_fallback is not None:
            self.analytic_fallback_attempts+=1
            active_model=self.analytic_fallback
            start.history=self._accepted_history if self.causal_history and self._history_model is active_model else None
            result,diagnostic=active_model(self.scene,start,dt,learned=True,force=force,torque=torque)
            accepted=read_step_checks(diagnostic)
        self.last_diagnostic=diagnostic
        if not accepted:raise RuntimeError(f'Contact proposal rejected at substep {self.steps}: {diagnostic["iterations"]}; finite={diagnostic["finite"]}')
        if (support:=diagnostic.pop('rigid_support_contact',None)) is not None:
            if self.support_readout is not None or self.scene.metadata.get('packed_rigid_static_support',False):
                from .rigid_support_readout import apply
                result,count=apply(self.scene,start,result,candidates,support,dt,self.support_readout)
            else:
                from .rigid_static_support import stabilize
                result,count=stabilize(self.scene,result,candidates,support,dt)
            diagnostic['rigid_static_support_bodies']=count
        prepared=readout.prepare(self,diagnostic,contacts,observables)
        n=self.scene.world;pose=self.wp.to_torch(state_out.body_q);velocity=self.wp.to_torch(state_out.body_qd)
        pose[:,:3].copy_(result.x[0,:n]-so3.rotate(result.q[0,:n],self.scene.body_com[:n]));pose[:,3:].copy_(result.q[0,:n])
        velocity[:,:3].copy_(result.v[0,:n]);velocity[:,3:].copy_(result.omega[0,:n])
        readout.commit(self,prepared,contacts,observables);self.steps+=1
        if self.causal_history:
            self._accepted_history=result.history
            self._history_model=active_model
            self.causal_history_commits+=int(result.history is not None)
        if self.on_substep is not None:self.on_substep(state_out)

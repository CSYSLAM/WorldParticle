"""Independent expanded collision query and bounded pose-motion envelope."""
import copy
import torch
from newton.solvers import SolverBase
from . import math3d as so3
from .data import State
from .rigid_collision import RigidContacts


class CollisionOracle:
    def __init__(self,model,scene,wp,newton,*,motion_budget=None):
        self.wp=wp;self.scene=scene;self.source_model=model
        self.motion_budget=.05*scene.length if motion_budget is None else float(motion_budget)
        if self.motion_budget<=0:raise ValueError('Positive detection motion budget required')
        # Only detection gap changes; mass, geometry, material margin and
        # force coefficients remain the original asset. Pair gap padding is
        # larger than the sum of both endpoints' allowed surface travel.
        self.query_model=copy.copy(model)
        self.query_model.shape_gap=wp.array(model.shape_gap.numpy()+self.motion_budget/.85,dtype=wp.float32,device=model.device)
        self.pipeline=newton.CollisionPipeline(self.query_model,deterministic=True,rigid_contact_max=max(1024,model.rigid_contact_max or 0))
        self.contacts=self.pipeline.contacts();self.query_state=self.query_model.state();self.queries=0

    def query(self,state):
        if len(state.x)!=1:raise ValueError('First contact runtime explicitly requires batch_size=1')
        n=self.scene.world
        pose=self.wp.to_torch(self.query_state.body_q)
        pose[:,:3].copy_((state.x[0,:n]-so3.rotate(state.q[0,:n],self.scene.body_com[:n])).detach())
        pose[:,3:].copy_(state.q[0,:n].detach())
        self.pipeline.collide(self.query_state,self.contacts)
        self.queries+=1
        return RigidContacts.snapshot(self.query_model,self.contacts,self.wp)

    def motion(self,start,trial):
        angle=so3.log(so3.multiply(trial.q,so3.conjugate(start.q))).norm(dim=-1)
        travel=(trial.x-start.x).norm(dim=-1)+self.scene.body_radius*angle
        finite=torch.isfinite(travel).all(-1)
        valid=finite&(travel[:,self.scene.movable].amax(-1)<=self.motion_budget)
        return valid,travel


class ContactExampleSolver(SolverBase):
    """Native State I/O with geometry queries, never a VBD constructor/step."""
    def __init__(self,model,scene,initial,dt,wp,newton,source_model,*,learned=True):
        super().__init__(source_model)
        self.network=model;self.source_model=source_model;self.scene=scene;self.dt=dt;self.wp=wp;self.learned=learned
        self.oracle=CollisionOracle(source_model,scene,wp,newton)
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
        result,diagnostic=self.network(self.scene,start,dt,learned=self.learned,force=force,torque=torque)
        self.last_diagnostic=diagnostic
        if not bool(diagnostic['accepted'].all()):raise RuntimeError(f'Contact proposal rejected at substep {self.steps}: {diagnostic["iterations"]}; finite={diagnostic["finite"]}')
        prepared=readout.prepare(self,diagnostic,contacts,observables)
        n=self.scene.world;pose=self.wp.to_torch(state_out.body_q);velocity=self.wp.to_torch(state_out.body_qd)
        pose[:,:3].copy_(result.x[0,:n]-so3.rotate(result.q[0,:n],self.scene.body_com[:n]));pose[:,3:].copy_(result.q[0,:n])
        velocity[:,:3].copy_(result.v[0,:n]);velocity[:,3:].copy_(result.omega[0,:n])
        readout.commit(self,prepared,contacts,observables);self.steps+=1
        if self.on_substep is not None:self.on_substep(state_out)

"""Short student-state rollouts with fresh contacts and native-compatible I/O.

Native VBD trajectories provide initial states, commands and loss targets.
They never replace an intermediate student state. Collision active sets,
metric factors and stored history follow the existing frozen VJP policies.
FP32 boundary quantization uses a straight-through derivative explicitly.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import State
from . import math3d as so3


def boundary_state(scene,value,*,straight_through=True):
    """Match native write/read, including COM conversion and mimic repair."""
    from .gpu_state_runtime import GPUState
    with torch.no_grad():
        cache=GPUState(scene,precision='native_compatible_quantization')
        cache.publish(None,value)
        rounded=cache.state
        if scene.metadata.get('repair_native_mimic_roundoff',False):
            from .native_mimic_roundoff import project
            rounded,_=project(scene,rounded)
    values=[]
    for name in ('x','q','v','omega'):
        original=getattr(value,name);quantized=getattr(rounded,name)
        values.append(original+(quantized-original).detach() if straight_through else quantized)
    history={k:v.detach().clone() for k,v in (value.history or {}).items()}
    return State(*values,history)


class ClothReferenceWindow:
    """One immutable material asset; resets choose a reference start only."""
    def __init__(self,reference,network,wp,newton,device='cuda:0',*,motion_target_radius=0,persistent_self_sides=False,
                 deployment_training_stepper=False, local_self_contact_guard=False, scene_options=None,
                 observation_hz=180, student_hz=None):
        from .franka_cloth_corner_scene import build,recorded_build_options
        self.reference=Path(reference);self.run=json.loads((self.reference/'run.json').read_text())
        if self.run['mode'] not in ('continuous_pure_vbd_teacher','continuous_pure_vbd_continuation') or self.run['status']!='COMPLETE':
            raise ValueError('Complete independent native trajectory required')
        if self.run['reference_pose_contract']!='immutable_fk_matching_model_joint_q':raise ValueError('Immutable original model reference required')
        with np.load(self.reference/'trajectory.npz') as z:self.arrays={k:z[k].copy() for k in z.files}
        rate = self.run.get('observation_hz', 180)
        if rate != observation_hz or rate not in (120, 180):
            raise ValueError(f'Expected {observation_hz} Hz native observations')
        if not np.allclose(np.diff(self.arrays['physical_time']), 1. / rate, atol=1e-10):
            raise ValueError('Native observations have a different clock than declared')
        student_hz = rate if student_hz is None else student_hz
        if student_hz not in (60, 120, 180) or rate % student_hz:
            raise ValueError('Student intervals must align with the immutable native observations')
        self.dt = 1. / student_hz
        stride = rate // student_hz
        if stride > 1:
            for name in ('physical_time', 'particle_position', 'particle_velocity',
                         'body_pose', 'body_velocity', 'motor_target', 'joint_position'):
                if name in self.arrays:
                    self.arrays[name] = self.arrays[name][::stride].copy()
        if self.run.get('authored_motor_schedule'):
            if self.run['mode']!='continuous_pure_vbd_teacher' or self.run['source_start_frame']:
                raise ValueError('Standalone reference must start at the original authored frame zero')
            q=np.asarray(self.run.get('reference_joint_coordinates',self.arrays['motor_target'][0]),dtype=np.float32)
            original_body=self.arrays['body_pose'][0].copy()
            authored_initial_particles=self.arrays['particle_position'][0].copy()
        else:
            source=Path(self.run['source_motor_schedule'])
            with np.load(source/'trajectory.npz') as z:
                q=z['joint_position'][0] if 'joint_position' in z else z['motor_target'][0]
                original_body=z['body_pose'][0].copy()
                authored_initial_particles=z['particle_position'][0].copy()
        # A continuation may already start above the table. Training shape
        # masks and lift phase must retain the authored original reference,
        # just like the independent task audit, rather than rebase there.
        self.authored_initial_particles=authored_initial_particles
        self.wp,self.newton,self.device,self.network=wp,newton,device,network
        self.deployment_training_stepper=bool(deployment_training_stepper)
        self.scene_options = dict(scene_options or {})
        self.initial_history=None
        self.initial_history_metadata=None
        self.persistent_self_sides=bool(persistent_self_sides)
        if local_self_contact_guard and not self.persistent_self_sides:
            raise ValueError('The local self-contact guard requires persistent sides')
        self.local_self_contact_guard = local_self_contact_guard
        if self.persistent_self_sides and (not network.config.get('learned_contact_repair',False)
                or network.config.get('self_contact_refresh_geometry',False)):
            raise ValueError('Persistent sides require the existing finite-overlap contact policy')
        self.e=build(wp,newton,device=device,initialize_controls=False,substeps=student_hz//60,**recorded_build_options(self.run))
        self.motion_targets=None
        if motion_target_radius:
            from .native_motion_targets import motion_targets
            self.motion_targets=motion_targets(self.arrays,self.e.model.body_com.numpy(),motion_target_radius)
        self.e.model.joint_q.assign(q)
        fixed=self.e.model.state();newton.eval_fk(self.e.model,self.e.model.joint_q,self.e.model.joint_qd,fixed)
        if not np.allclose(fixed.body_q.numpy()[:,:3],original_body[:,:3],atol=2e-5):raise ValueError('Source frame-zero FK mismatch')
        # Validate the original FK, then preserve its recorded FP32 bits.
        # Re-evaluating FK is numerically close but can seed a different
        # contact branch after several tightly coupled steps.
        self.e.model.body_q.assign(original_body)
        self.fixed_body=wp.to_torch(self.e.model.body_q).clone()
        self.fixed_joint=wp.to_torch(self.e.model.joint_q).clone()
        self.e.control=self.e.model.control()
        self.index=None;self.student_steps=0

    def reset(self,index):
        from .self_contact_scene import export_model
        from .self_contact_runtime import SelfContactExampleSolver
        if not 0<=index<len(self.arrays['physical_time'])-1:raise ValueError('Start outside reference')
        e,wp=self.e,self.wp
        for state in (e.state_0,e.state_1):
            for attr,key in [('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')]:
                getattr(state,attr).assign(self.arrays[key][index])
            state.clear_forces()
        self.scene=export_model(e.model,self.run['solver_configuration'],'research.franka_cloth_corner',self.newton,self.dt,self.device,
            motion_budget=.012,full_surface=True,allow_mimic=True,broad_phase='kdtree',max_rows=200000)
        self.scene.metadata.update(detection_motion_budget=.012,bounded_motion_forecast_target_only=True,
            joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',articulation_material_motion_modes=True,
            independent_object_motion_modes=True,soft_tangent_support_scale=self.run['physical_parameters'].get('soft_tangent_support_scale',64.),
            force_aware_material_anticipation=True,compact_numerical_diagnostics=True,repair_native_mimic_roundoff=True,
            surface_tangent_memory=True,surface_tangent_history_capacity=8192)
        if self.persistent_self_sides:
            self.scene.metadata.update(persistent_self_contact_sides=True,self_side_history_capacity=200000)
        if self.local_self_contact_guard:
            self.scene.metadata['local_self_contact_guard'] = True
        self.scene.metadata.update(self.scene_options)
        if self.scene_options.get('swept_table_contact', False):
            table = e.model.shape_label.index('table')
            pose = wp.to_torch(e.model.shape_transform)[table].to(self.scene.rest_x)
            extent = wp.to_torch(e.model.shape_scale)[table].to(self.scene.rest_x)
            radius = wp.to_torch(e.model.particle_radius).to(self.scene.rest_x)
            self.scene.shell_static_box = (pose[:3], pose[3:], extent, radius)
        self.runtime=SelfContactExampleSolver(self.network,self.scene,self.dt,wp,self.newton,e.model,e.state_0)
        if index==0 and self.initial_history is not None:
            # Clone on every reset, including CPU, so a rollout cannot
            # mutate the immutable causal checkpoint used by later paths.
            self.runtime.history={k:v.to(self.device).clone() for k,v in self.initial_history.items()}
        self.index=index;self.student_steps=0;self.requested_time=0.
        self.state=self.runtime.read(e.state_0)
        return self.state

    def command(self,index):
        self.e.control.joint_target_q.assign(self.arrays['motor_target'][index])
        self.runtime.refresh_control(self.e.control)

    def step(self):
        if self.deployment_training_stepper:
            return self.deployment_training_step()
        from .temporal_dynamics import physical_view
        if self.index+1>=len(self.arrays['physical_time']):raise ValueError('Rollout exceeds reference command schedule')
        self.command(self.index+1)
        start=self.state;self.runtime.validate_start(physical_view(start))
        candidates=self.runtime.oracle.query(start)
        self.scene.candidates=candidates;self.scene.candidate_kind=candidates.relation_kind;self.scene.geometry_oracle=self.runtime.oracle
        # No native state write or detached-history runtime.step wrapper.
        # Deployment's single accepted adaptive interval uses end-start,
        # where end is accumulated from the requested frame/substep clock.
        # Preserve those exact floating-point h bits in training as well:
        # an apparently equivalent constant can select another contact branch.
        end=self.requested_time+self.dt
        actual_dt=end-self.requested_time
        result,info=self.network(self.scene,start,actual_dt,learned=True)
        if not bool(info['accepted'].all()):raise RuntimeError('Rejected student step; do not substitute a teacher state')
        self.state=boundary_state(self.scene,result,straight_through=torch.is_grad_enabled())
        self.index+=1;self.student_steps+=1
        self.requested_time=end
        return self.state,info

    def _enable_deployment_steps(self):
        from .adaptive_step import AdaptiveStepConfig
        if self.student_steps and self.runtime.adaptive_stepper is None:
            raise ValueError('Reset before switching to deployment integration')
        if self.runtime.adaptive_stepper is None:
            self.runtime.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=self.dt,
                minimum_dt=1/600,maximum_attempts=256,maximum_substeps=128,
                motion_safety=.8,relative_update_limit=.15))

    def deployment_training_step(self):
        """Differentiate the actual adaptive forward with Native boundary STE.

        Native buffers/history are committed by the deployment integrator.
        Native values are authoritative. Live state derivatives can cross
        requested intervals until the trainer's declared horizon detaches
        them; physical history/active sets still follow the frozen policy.
        """
        from .inference_policy import inference_settings,apply_scene
        self._enable_deployment_steps()
        if self.index+1>=len(self.arrays['physical_time']):
            raise ValueError('Training exceeds authored control schedule')
        self.command(self.index+1)
        self.e.state_0.clear_forces();self.e.state_1.clear_forces()
        with inference_settings(self.network.config):
            apply_scene(self.scene,self.network.config)
            result=self.runtime._adaptive_step(self.e.state_0,self.e.state_1,self.e.control,self.dt,
                                               return_state=True,input_state=self.state)
        self.e.state_0,self.e.state_1=self.e.state_1,self.e.state_0
        self.state=boundary_state(self.scene,result,straight_through=torch.is_grad_enabled())
        self.index+=1;self.student_steps+=1
        self.requested_time=self.runtime.physical_time
        return self.state,self.runtime.last_diagnostic

    @torch.no_grad()
    def inference_step(self):
        """Use deployment's adaptive native I/O, for validation only.

        Reset before entering this path; do not switch from a differentiable
        window whose native buffers have deliberately not been written.
        """
        self._enable_deployment_steps()
        if self.index+1>=len(self.arrays['physical_time']):
            raise ValueError('Validation exceeds authored control schedule')
        self.command(self.index+1)
        self.e.state_0.clear_forces()
        self.e.state_1.clear_forces()
        self.runtime.step(self.e.state_0,self.e.state_1,self.e.control,None,self.dt)
        self.e.state_0,self.e.state_1=self.e.state_1,self.e.state_0
        self.state=self.runtime.read(self.e.state_0)
        self.index+=1
        self.student_steps+=1
        return self.state,self.runtime.last_diagnostic

    def target(self,index):
        scene=self.scene;n=self.e.model.particle_count;b=self.e.model.body_count
        motion=self.arrays if self.motion_targets is None else self.motion_targets
        x=scene.rest_x[None].clone();q=scene.rest_q[None].clone();v=torch.zeros_like(x);omega=torch.zeros_like(x)
        x[:,:n]=torch.as_tensor(self.arrays['particle_position'][index],device=x.device,dtype=x.dtype)
        v[:,:n]=torch.as_tensor(motion['particle_velocity'][index],device=x.device,dtype=x.dtype)
        pose=torch.as_tensor(self.arrays['body_pose'][index],device=x.device,dtype=x.dtype)
        q[:,n:n+b]=so3.normalize(pose[None,:,3:]);x[:,n:n+b]=pose[None,:,:3]+so3.rotate(q[:,n:n+b],scene.body_com[n:n+b])
        speed=torch.as_tensor(motion['body_velocity'][index],device=x.device,dtype=x.dtype)
        v[:,n:n+b]=speed[None,:,:3];omega[:,n:n+b]=speed[None,:,3:]
        return State(x,q,v,omega)

    def corner_tool_distance(self,state):
        """Same geometric distance as the independent saved-state audit."""
        from .franka_cloth_corner_scene import TOOL_OFFSET
        if not hasattr(self,'_wrist_id'):
            self._wrist_id=next(i for i,label in enumerate(self.e.model.body_label)
                if label.rsplit('/',1)[-1]=='fr3_link7')+self.e.model.particle_count
        wrist=self._wrist_id
        offset=state.x.new_tensor(TOOL_OFFSET)-self.scene.body_com[wrist]
        tool=state.x[:,wrist]+so3.rotate(state.q[:,wrist],offset)
        return (state.x[:,self.e.corner_id]-tool).norm(dim=-1)

    def assert_reference_unchanged(self):
        assert torch.equal(self.wp.to_torch(self.e.model.body_q),self.fixed_body)
        assert torch.equal(self.wp.to_torch(self.e.model.joint_q),self.fixed_joint)


class RawClothProposal:
    """Observe the learned proposal before acceptance, without changing it.

    Installed explicitly by offline training/diagnostics only. The response
    has already applied its contact map; step limiting and final geometric
    retraction have not run. Keeping the live tensor preserves its VJP.
    """
    def __init__(self, response):
        self.raw = self.seed = None
        self.calls = 0
        self.hook = response.register_forward_hook(self.capture)

    def capture(self, response, inputs, update):
        self.seed = inputs[2]
        self.raw = SimpleNamespace(x=self.seed.x+update[..., :3])
        self.calls += 1

    def clear(self):
        self.raw = self.seed = None

    def remove(self):
        self.hook.remove()
        self.clear()


class IntrinsicClothShape:
    """Training/validation measurements only; never repairs a student state."""
    def __init__(self, environment):
        e = environment.e
        device = environment.device
        self.faces = torch.as_tensor(e.model.tri_indices.numpy(), device=device, dtype=torch.long)
        rest = torch.as_tensor(e.material_rest, device=device, dtype=torch.float64)[self.faces]
        edges = rest[:, 1:]-rest[:, :1]
        self.cholesky = torch.linalg.cholesky(edges@edges.transpose(-1, -2))
        self.area = torch.linalg.cross(edges[:, 0], edges[:, 1]).norm(dim=-1)
        self.dm = None

    @classmethod
    def from_scene(cls, scene):
        """Use the cached immutable constitutive rest map, not deformed rest_x."""
        value = cls.__new__(cls)
        value.faces = scene.triangles
        value.dm = scene.tri_Dm
        return value

    def values(self, state, *, differentiable=False):
        triangles = state.x[:, self.faces]
        edges = triangles[:, :, 1:]-triangles[:, :, :1]
        if self.dm is None:
            whitened = torch.linalg.solve_triangular(self.cholesky, edges, upper=False)
            gram = whitened@whitened.transpose(-1, -2)
            cross = torch.linalg.cross(edges[..., 0, :], edges[..., 1, :])
            area_scale = self.area
        else:
            gradient = edges.transpose(-1, -2)@self.dm
            gram = gradient.transpose(-1, -2)@gradient
            cross = torch.linalg.cross(gradient[..., 0], gradient[..., 1])
            area_scale = 1.
        if differentiable:
            # eigvalsh's eigenvector gradient is undefined at the initially
            # repeated eigenvalues. This smooth maximum has finite gradients.
            a, b, c = gram[..., 0, 0], gram[..., 1, 1], gram[..., 0, 1]
            largest = .5*(a+b+((a-b).square()+4*c.square()+1e-16).sqrt())
        else:
            largest = torch.linalg.eigvalsh(gram)[..., -1]
        stretch = largest.clamp_min(1e-20).sqrt()
        # Smooth norm at collapse for the training derivative only.
        area = (cross.square().sum(-1)+(1e-30 if differentiable else 0.)).sqrt()/area_scale
        return stretch, area

    def penalty(self, predicted, target, *, worst_weight=0.):
        from .multirate_objective import robust
        stretch, area = self.values(predicted, differentiable=True)
        with torch.no_grad():
            reference, reference_area = self.values(target)
            limit = (reference+.05).clamp_min(1.15)
            area_floor = (.5*reference_area).clamp(max=.5)
        errors = robust((stretch-limit).clamp_min(0), .05)
        errors = errors+robust((area_floor-area).clamp_min(0), .1)
        count = max(1, (errors.shape[-1]+19)//20)
        value = .5*(errors.mean()+errors.topk(count, dim=-1).values.mean())
        if worst_weight:
            value = value+worst_weight*errors.amax(dim=-1).mean()
        return value


class NativePanelMoments:
    """Differentiable Native-relative panel shape, used only by training.

    Match the audit's broad panel and rotation-invariant shape statistics.
    This complements pointwise tracking without prescribing a fold sign.
    It never edits a state or enters the deployed model.
    """
    def __init__(self,initial,faces,corner_id,device='cpu'):
        initial=np.asarray(initial,dtype=np.float64)
        self.corner_id=int(corner_id)
        self.authored_corner_height=float(initial[corner_id,2])
        faces=np.asarray(faces,dtype=np.int64)
        triangles=initial[faces]
        normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        area=np.linalg.norm(normal,axis=-1)
        if np.any(area<=1e-15):raise ValueError('Nondegenerate initial panel required')
        normal/=area[:,None]
        _,axes=np.linalg.eigh((normal.T*area)@normal)
        panel=(abs(normal@axes[:,-1])>np.cos(np.deg2rad(20.)))
        panel&=np.linalg.norm(triangles.mean(1)-initial[corner_id],axis=-1)>.035
        if panel.sum()<4:raise ValueError('A broad free panel is required')
        selected=faces[panel];ids=np.unique(selected)
        self.ids=torch.as_tensor(ids,device=device)
        self.faces=torch.as_tensor(selected,device=device)
        incident = {}
        for index, vertices in enumerate(selected):
            for first, second in zip(vertices, np.roll(vertices, -1)):
                incident.setdefault(tuple(sorted((first, second))), []).append(index)
        self.hinges = torch.as_tensor(
            [pair for pair in incident.values() if len(pair) == 2], device=device, dtype=torch.long
        ).reshape(-1, 2)
        reference=np.linalg.svd(initial[ids]-initial[ids].mean(0),compute_uv=False)
        self.scale=float(reference[1])
        if self.scale<=1e-15:raise ValueError('A two-dimensional rest panel is required')

    def lifted_weight(self,position):
        """Training phase from authored height, including lifted continuations."""
        lift=position[:,self.corner_id,2]-self.authored_corner_height
        return ((lift-.05)/.05).clamp(0,1).detach().mean()

    def values(self,position):
        cloud=position[:,self.ids]
        centered=cloud-cloud.mean(1,keepdim=True)
        spectrum=torch.linalg.eigvalsh(centered.transpose(-1,-2)@centered).clamp_min(1e-24).sqrt().flip(-1)/self.scale
        triangles=position[:,self.faces]
        normal=torch.linalg.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
        area=normal.norm(dim=-1).clamp_min(1e-15)
        unit=normal/area[...,None]
        covariance=unit.transpose(-1,-2)@(unit*area[...,None])/area.sum(-1)[:,None,None]
        coherence=torch.linalg.eigvalsh(covariance)[...,-1:]
        return torch.cat((spectrum,coherence),-1)

    def penalty(self,position,target):
        from .multirate_objective import robust
        own=self.values(position)
        with torch.no_grad():reference=self.values(target)
        return robust(own-reference,.1).mean()

    def suspension_depth_penalty(self, position, target):
        """Compare the panel's mean depth below its grasped corner."""
        from .multirate_objective import robust

        def depth(value):
            return value[:, self.corner_id, 2] - value[:, self.ids, 2].mean(-1)

        return robust(depth(position) - depth(target).detach(), .02).mean()

    def fold_penalty(self, position, target):
        """Discourage extreme local folds beyond the teacher's own curvature."""
        from .multirate_objective import robust
        if not self.hinges.numel():
            return position.sum() * 0

        def hinge_cosine(value):
            points = value[:, self.faces]
            normal = torch.linalg.cross(points[:, :, 1] - points[:, :, 0],
                                        points[:, :, 2] - points[:, :, 0])
            normal = torch.nn.functional.normalize(normal, dim=-1, eps=1e-15)
            return (normal[:, self.hinges[:, 0]] * normal[:, self.hinges[:, 1]]).sum(-1)

        with torch.no_grad():
            floor = (hinge_cosine(target) - .1).clamp_max(0.)
        excess = (floor - hinge_cosine(position)).clamp_min(0.)
        count = max(1, (self.hinges.shape[0] + 19) // 20)
        return robust(excess, .1).topk(count, dim=-1).values.mean()


def window_objective(environment,predicted,target,previous,*,elapsed=None,material_only=False,material_position_tolerance=None):
    """Native-relative deformation AND tool-relative grasp, no runtime anchor."""
    from .direct_objective import DirectObjective
    from .multirate_objective import robust
    from .franka_cloth_corner_scene import TOOL_OFFSET
    scene=environment.scene
    wrist=next(i for i,label in enumerate(environment.e.model.body_label) if label.rsplit('/',1)[-1]=='fr3_link7')+environment.e.model.particle_count
    objective=DirectObjective(scene,contact_retention_weight=1.,contact_slip_weight=1.)
    value,terms,_=objective(predicted,target,{})
    if material_only:
        # The original rigid/joint network is frozen. Do not ask a cloth
        # residual to compensate the native robot's absolute trajectory.
        # Keep those metrics for diagnosis, but optimize intrinsic material
        # shape/motion and real relative contacts/tool tracking instead.
        weights=dict(cloth_strain=.25,cloth_bend=.25,triangles_local_tail=.5,
            contact_retention=1.,contact_slip=1.)
        value=sum((weight*terms[name] for name,weight in weights.items() if name in terms),predicted.x.sum()*0)
    shape_predicted,shape_target=predicted,target
    if material_only:
        from .material_frame import in_tool_frame
        shape_predicted=in_tool_frame(scene,predicted,wrist,TOOL_OFFSET)
        with torch.no_grad():shape_target=in_tool_frame(scene,target,wrist,TOOL_OFFSET)
    increment,part=objective.surface_increment(shape_predicted,shape_target,previous,environment.dt,
        position_interval=elapsed,position_floor=.0005 if elapsed is not None else 0.,
        position_tolerance=material_position_tolerance)
    value=value+.5*increment;terms.update(part)
    dynamics,part=objective.surface_dynamics(predicted,target,previous,environment.dt,relative_membrane_rate=True,
        previous_target=environment.target(environment.index-1))
    value=value+.25*dynamics;terms.update(part)
    corner=environment.e.corner_id
    def relative(state,position=None,velocity=None):
        arm=so3.rotate(state.q[:,wrist],state.x.new_tensor(TOOL_OFFSET))
        tool=state.x[:,wrist]-so3.rotate(state.q[:,wrist],scene.body_com[wrist])+arm
        offset=(state.x[:,corner] if position is None else position)-tool
        tool_v=state.v[:,wrist]+torch.linalg.cross(state.omega[:,wrist],tool-state.x[:,wrist])
        speed=(state.v[:,corner] if velocity is None else velocity)-tool_v-torch.linalg.cross(state.omega[:,wrist],offset)
        inv=so3.conjugate(state.q[:,wrist])
        return so3.rotate(inv,offset),so3.rotate(inv,speed)
    own_x,own_v=relative(predicted)
    with torch.no_grad():ref_x,ref_v=relative(target)
    grasp_x=robust(own_x-ref_x,.002).mean();grasp_v=robust(own_v-ref_v,.03).mean()
    value=value+4*grasp_x+grasp_v
    terms.update(tool_relative_corner_position=grasp_x,tool_relative_corner_velocity=grasp_v)
    if material_only:
        # Removing absolute-world transport must not leave the sheet's COM
        # unconstrained. Match its location/velocity RELATIVE to the actual
        # tool instead of compensating a frozen robot's world-space error.
        ids=torch.where((scene.kind==1)&scene.movable)[0]
        mass=scene.mass[ids];mass=mass/mass.sum().clamp_min(1e-30)
        def center(state):
            return relative(state,(state.x[:,ids]*mass[None,:,None]).sum(1),
                (state.v[:,ids]*mass[None,:,None]).sum(1))
        own_x,own_v=center(predicted)
        with torch.no_grad():ref_x,ref_v=center(target)
        position=robust(own_x-ref_x,.005).mean();velocity=robust(own_v-ref_v,.05).mean()
        terms.update(tool_relative_cloth_com_position=position,tool_relative_cloth_com_velocity=velocity)
        value=value+2*position+velocity
    return value,terms

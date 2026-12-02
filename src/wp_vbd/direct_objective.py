"""Object-balanced direct-response supervision, including local shape tails."""
import torch

from . import math3d as so3
from .multirate_objective import RolloutObjective, WEIGHTS, robust


class DirectObjective(RolloutObjective):
    def __init__(self,scene,*,anti_degradation_weight=0.,contact_retention_weight=0.,state_regret_weight=0.,contact_slip_weight=0.,volume_worst_weight=0.):
        super().__init__(scene)
        self.anti_degradation_weight=float(anti_degradation_weight)
        self.contact_retention_weight=float(contact_retention_weight)
        self.state_regret_weight=float(state_regret_weight)
        self.contact_slip_weight=float(contact_slip_weight)
        self.volume_worst_weight=float(volume_worst_weight)
        if min(self.anti_degradation_weight,self.contact_retention_weight,self.state_regret_weight,self.contact_slip_weight,self.volume_worst_weight)<0:
            raise ValueError('Nonnegative direct supervision weights required')

    def surface_joint_motion(self,predicted,target,seed,seed_velocity,dt):
        """Joint native endpoint impulse and genuine position quadrature.

        A1's seed velocity is its displacement/dt. Accordingly the two
        learned targets are dv=v_native-v_A1 and q=(x_native-x_A1)/dt-dv.
        Nonzero native q is supervised, never damped towards zero. Remove
        each object's transport for deformation, but retain a separate COM
        term so learning cannot hide a rigid drift. Training/diagnostics only.
        """
        impulses=[];quadratures=[]
        for ids,_ in self.groups:
            ids=ids[(self.scene.kind[ids]==1)&self.scene.movable[ids]]
            if not len(ids):continue
            mass=self.scene.mass[ids];mass=mass/mass.sum().clamp_min(1e-30)
            def split(value):
                com=(value*mass[None,:,None]).sum(1,keepdim=True)
                return value-com,com
            own_i=predicted.v[:,ids]-seed_velocity[:,ids,:3]
            own_q=(predicted.x[:,ids]-seed.x[:,ids])/dt-own_i
            with torch.no_grad():
                ref_i=target.v[:,ids]-seed_velocity[:,ids,:3]
                ref_q=(target.x[:,ids]-seed.x[:,ids])/dt-ref_i
            for own,ref,values,floor in ((own_i,ref_i,impulses,.02),(own_q,ref_q,quadratures,.01)):
                local,com=split(own);reference,ref_com=split(ref)
                tolerance=floor+.25*reference.detach().norm(dim=-1,keepdim=True)
                values.append(robust(local-reference,tolerance).mean()+.25*robust(com-ref_com,floor).mean())
        zero=predicted.x.sum()*0
        terms=dict(surface_endpoint_impulse=torch.stack(impulses).mean() if impulses else zero,
                   surface_endpoint_quadrature=torch.stack(quadratures).mean() if quadratures else zero)
        return .5*sum(terms.values()),terms

    def temporal_consistency(self,predicted,target,previous,previous_target,dt):
        """Match teacher quadrature defect, preserving genuine acceleration.

        Independent position and endpoint velocity need not obey a zero
        trapezoidal defect. The reference's nonzero fine-step defect is the
        target. No inference smoothing, state memory or extra solve is added.
        """
        values=[]
        for ids,length in self.groups:
            ids=ids[self.scene.kind[ids]<2]
            if not len(ids):continue
            own=(predicted.x[:,ids]-previous.x[:,ids])/dt-.5*(predicted.v[:,ids]+previous.v[:,ids])
            reference=(target.x[:,ids]-previous_target.x[:,ids])/dt-.5*(target.v[:,ids]+previous_target.v[:,ids])
            values.append(robust(own-reference,.1*length).mean())
        return torch.stack(values).mean() if values else predicted.x.sum()*0

    def material_angular_motion(self,predicted,target,start,dt):
        """Match VBD angular transport and endpoint momentum for soft volumes."""
        values=[]
        for ids,_ in self.groups:
            ids=ids[self.scene.kind[ids]==0]
            if not len(ids):continue
            mass=self.scene.mass[ids]
            weights=(mass/mass.sum().clamp_min(1e-30))[None,:,None]
            x=start.x[:,ids]
            radius=x-(x*weights).sum(1,keepdim=True)
            scale=(radius.square()*weights).sum((1,2)).clamp_min(1e-12)[:,None]

            def angular_error(error):
                return (torch.linalg.cross(radius,error)*weights).sum(1)/scale

            transport=angular_error((predicted.x[:,ids]-target.x[:,ids])/dt)
            momentum=angular_error(predicted.v[:,ids]-target.v[:,ids])
            values.append(torch.stack((robust(transport,.1).mean(),robust(momentum,.2).mean())))
        zero=predicted.x.sum()*0
        return torch.stack(values).mean(0) if values else torch.stack((zero,zero))

    def moving_contact_motion(self,predicted,target,active):
        """Measure VBD material motion in the frame of the contacting body."""
        scene=self.scene
        surface=scene.layout.relation_kind==8
        contacts=scene.layout.incidence[surface]
        body=contacts[:,:1].expand_as(contacts[:,1:])
        particle=contacts[:,1:]
        valid=(body>=0)&(particle>=0)&scene.body[body.clamp_min(0)]
        valid=valid&scene.movable[body.clamp_min(0)]&scene.movable[particle.clamp_min(0)]
        valid=valid&(scene.kind[particle.clamp_min(0)]<2)
        pairs,by_pair=torch.unique(torch.stack((body[valid],particle[valid]),-1),dim=0,return_inverse=True)
        if not len(pairs):
            zero=predicted.x.sum()*0
            return zero,zero
        active=active[:,surface,None].expand(-1,*valid.shape)[:,valid].to(predicted.x)
        mask=active.new_zeros(len(active),len(pairs)).scatter_reduce(
            1,by_pair[None].expand_as(active),active,reduce='amax')
        body,particle=pairs.unbind(-1)

        def local(state):
            offset=state.x[:,particle]-state.x[:,body]
            velocity=state.v[:,particle]-state.v[:,body]-torch.linalg.cross(state.omega[:,body],offset)
            inverse=so3.conjugate(state.q[:,body])
            return so3.rotate(inverse,offset),so3.rotate(inverse,velocity)

        x,v=local(predicted)
        reference_x,reference_v=local(target)
        count=mask.sum().clamp_min(1.)
        position=(robust(x-reference_x,.001).mean(-1)*mask).sum()/count
        velocity=(robust(v-reference_v,.035).mean(-1)*mask).sum()/count
        return position,velocity

    def surface_curvature(self,states,targets,intervals,*,include_volume=False):
        """Teacher-relative deformation acceleration on three causal states.

        Supports unequal intervals and removes only each object's COM
        translation. Genuine reference acceleration is matched, not damped
        to zero. Used only in training/window evaluation.
        """
        h0,h1=intervals;values=[]
        for ids,length in self.groups:
            ids=ids[self.scene.kind[ids]<2] if include_volume else ids[self.scene.kind[ids]==1]
            if not len(ids):continue
            mass=self.scene.mass[ids];mass=mass/mass.sum().clamp_min(1e-30)
            def acceleration(sequence):
                positions=[s.x[:,ids] for s in sequence]
                positions=[x-(x*mass[None,:,None]).sum(1,keepdim=True) for x in positions]
                return 2/(h0+h1)*((positions[2]-positions[1])/h1-(positions[1]-positions[0])/h0)
            own=acceleration(states);reference=acceleration(targets)
            tolerance=(2*length+.25*reference.detach().norm(dim=-1,keepdim=True)).clamp_min(.1)
            values.append(robust(own-reference,tolerance).mean())
        return torch.stack(values).mean() if values else states[-1].x.sum()*0

    def surface_dynamics(self,predicted,target,previous,dt,*,relative_membrane_rate=False,previous_target=None,excluded_nodes=None):
        """Teacher-relative cloth strain/hinge rates and integration defect.

        A sheet can fold abruptly while preserving triangle areas. Match
        signed hinge motion AND endpoint velocities, rather than smoothing
        away the reference's real acceleration. Training only; no online
        projection, extra physical iteration or stored-pose attachment.
        """
        from .material_strain_features import hinge_coordinates
        def reduce(error,tolerance,groups):
            values=[]
            for ids in groups:
                scale=tolerance[:,ids] if isinstance(tolerance,torch.Tensor) and tolerance.ndim>1 else tolerance
                value=robust(error[:,ids],scale)
                if value.ndim>2:value=value.flatten(2).mean(-1)
                values.append(value.mean()+value.topk(max(1,(len(ids)+99)//100),dim=-1).values.mean())
            return torch.stack(values).mean()
        terms={};scene=self.scene
        groups=self.element_groups.get('triangles')
        if groups and excluded_nodes is not None:
            keep=~excluded_nodes[scene.triangles].any(-1)
            groups=[chosen for ids in groups if len(chosen:=ids[keep[ids]])]
        if groups:
            def metric_rate(state):
                f=self.deformation_gradient(state.x,scene.triangles,scene.tri_Dm)
                rate=self.deformation_gradient(state.v,scene.triangles,scene.tri_Dm)
                return f.transpose(-1,-2)@f,.5*(f.transpose(-1,-2)@rate+rate.transpose(-1,-2)@f)
            own,own_rate=metric_rate(predicted)
            with torch.no_grad():reference,reference_rate=metric_rate(target)
            rate_tolerance=(.25+.25*reference_rate.square().sum((-1,-2)).sqrt())[...,None,None] if relative_membrane_rate else 5.
            terms['surface_metric_rate']=reduce(own_rate-reference_rate,rate_tolerance,groups)
            # A single bad triangle must not disappear into a 5% tail.
            error=(own-reference).square().sum((-1,-2)).clamp_min(1e-24).sqrt()
            terms['surface_worst_metric']=torch.stack([robust(error[:,ids],.05).amax(-1).mean() for ids in groups]).mean()
        groups=self.element_groups.get('bend_edges')
        if groups and excluded_nodes is not None:
            keep=~excluded_nodes[scene.bend_edges[scene.bending_indices]].any(-1)
            groups=[chosen for ids in groups if len(chosen:=ids[keep[ids]])]
        if groups:
            ids=scene.bend_edges[scene.bending_indices]
            def hinge(state):
                angle,jac=hinge_coordinates(state.x[:,ids])
                rate=(jac*state.v[:,ids]).sum((-1,-2))
                return angle,rate
            angle,rate=hinge(predicted)
            # Recorded own-state one-step labels share the same previous
            # state. Autonomous trajectories have TWO distinct previous
            # states: never use the student's pose as the reference's past.
            before,before_rate=hinge(previous)
            with torch.no_grad():
                ref_angle,ref_rate=hinge(target)
                ref_before,ref_before_rate=hinge(previous if previous_target is None else previous_target)
                delta=ref_angle-ref_before
                reference_defect=torch.atan2(delta.sin(),delta.cos())/dt-.5*(ref_rate+ref_before_rate)
            delta=angle-before
            defect=torch.atan2(delta.sin(),delta.cos())/dt-.5*(rate+before_rate)
            terms['surface_hinge_rate']=reduce(rate-ref_rate,10.,groups)
            terms['surface_hinge_quadrature']=reduce(defect-reference_defect,10.,groups)
        value=torch.stack(list(terms.values())).mean() if terms else predicted.x.sum()*0
        return value,terms

    def surface_increment(self,predicted,target,previous,dt,*,position_interval=None,position_floor=0.,position_tolerance=None):
        """Match actual material motion scales, not millimetre pose tolerances.

        Remove each sheet's COM transport. The teacher's deformation speed
        sets a bounded tolerance; both true damping and excitation remain
        targets. This is training-only, with no trajectory filtering.
        """
        position=[];velocity=[]
        for ids,_ in self.groups:
            ids=ids[self.scene.kind[ids]==1]
            if not len(ids):continue
            mass=self.scene.mass[ids];mass=mass/mass.sum().clamp_min(1e-30)
            def local(value):
                value=value[:,ids]
                return value-(value*mass[None,:,None]).sum(1,keepdim=True)
            with torch.no_grad():
                reference_v=local(target.v)
                speed=(reference_v.square().sum(-1)*mass[None]).sum(-1).sqrt()
                # 2 mm/s floor and a fraction of gravity's interval impulse
                # prevent over-weighting a stationary/noisy reference.
                gravity=self.scene.gravity.norm(dim=-1).amax()
                tolerance=(.25*speed+.1*gravity*dt+.002).detach()[:,None,None]
            velocity.append(robust(local(predicted.v)-reference_v,tolerance).mean())
            interval=dt if position_interval is None else position_interval
            position_scale=(interval*tolerance).clamp_min(position_floor)
            if position_tolerance is not None:
                if not 0<position_tolerance<=.05:
                    raise ValueError('A fixed material-relative pose tolerance must lie in (0, 5 cm]')
                position_scale=position_tolerance
            position.append(robust(local(predicted.x)-local(target.x),position_scale).mean())
        zero=predicted.x.sum()*0
        terms=dict(surface_deformation_increment=torch.stack(position).mean() if position else zero,
            surface_deformation_velocity=torch.stack(velocity).mean() if velocity else zero)
        return .5*(terms['surface_deformation_increment']+terms['surface_deformation_velocity']),terms

    def contact_retention(self,predicted,target):
        """Teacher-active weighted contacts, balanced by physical body owner.

        Reuses existing candidate geometry; creates no H or contact query.
        Separation is penalized as well as excess compression. Eligibility
        is evaluated at the teacher pose, never from future rollout history.
        """
        c=getattr(self.scene,'candidates',None)
        if c is None or not hasattr(c,'soft'):
            return predicted.x.sum()*0
        soft=c.soft
        if not len(soft.shape):return predicted.x.sum()*0
        with torch.no_grad():
            teacher=soft.geometry(target,self.scene.body_com,jacobian=False)[-1]
            active=(teacher>1e-7)&(teacher<.005)
            if soft.mesh_force_filter is not None:
                active=active&soft.mesh_force_filter(target,self.scene.body_com)
            owners=soft.ports.owners[:,0]
            active=active&(owners[None]>=0)&(owners[None]<self.scene.n)
        depth=soft.geometry(predicted,self.scene.body_com,jacobian=False)[-1]
        error=robust(depth-teacher,.0002)*active
        owner=owners.clamp(0,self.scene.n-1)
        total=error.new_zeros(len(error),self.scene.n).index_add(1,owner,error)
        counts=error.new_zeros(len(error),self.scene.n).index_add(1,owner,active.to(error.dtype))
        present=counts>0
        return ((total/counts.clamp_min(1))*present).sum()/present.sum().clamp_min(1)

    def contact_slip(self,predicted,target):
        """Match teacher tangential relative motion, including intentional slip.

        Both poses use the same owned material points and frozen candidate
        normal. This is supervision, not a contact force or a zero-slip rule.
        """
        c=getattr(self.scene,'candidates',None)
        if c is None or not hasattr(c,'soft') or not len(c.soft.shape):return predicted.x.sum()*0
        soft=c.soft
        with torch.no_grad():
            point,_,depth=soft.geometry(target,self.scene.body_com,jacobian=False)
            reference=point[:,:,1]-point[:,:,0]
            active=(depth>1e-7)&(depth<.005)
            if soft.mesh_force_filter is not None:active=active&soft.mesh_force_filter(target,self.scene.body_com)
            owners=soft.ports.owners[:,0]
            active=active&(owners[None]>=0)&(owners[None]<self.scene.n)
        point=soft.geometry(predicted,self.scene.body_com,jacobian=False)[0]
        error=point[:,:,1]-point[:,:,0]-reference
        normal=soft.normal.to(error)
        tangent=error-(error*normal).sum(-1,keepdim=True)*normal
        loss=robust(tangent,.0002).mean(-1)*active
        owner=owners.clamp(0,self.scene.n-1)
        total=loss.new_zeros(len(loss),self.scene.n).index_add(1,owner,loss)
        counts=loss.new_zeros(len(loss),self.scene.n).index_add(1,owner,active.to(loss.dtype))
        present=counts>0
        return ((total/counts.clamp_min(1))*present).sum()/present.sum().clamp_min(1)

    def state_regret(self,predicted,target,seed):
        """Teacher-error increase against A1, for pose AND endpoint velocity."""
        from .multirate_objective import rotation_error
        values=[]
        def excess(a,b,t,tolerance):
            error=robust(a-t,tolerance).mean(-1)
            baseline=robust(b-t,tolerance).mean(-1)
            regret=(error-baseline).clamp_min(0)
            return regret.mean()+regret.topk(max(1,(regret.shape[-1]+19)//20),dim=-1).values.mean()
        for ids,length in self.groups:
            values.append(excess(predicted.x[:,ids],seed['x'][:,ids],target.x[:,ids],(.005*length).clamp_max(.001)))
            values.append(.5*excess(predicted.v[:,ids],seed['v'][:,ids],target.v[:,ids],.05))
        for ids,_ in self.rotating:
            a=rotation_error(predicted.q[:,ids],target.q[:,ids])
            b=rotation_error(seed['q'][:,ids],target.q[:,ids])
            values.append(.5*excess(a,b,torch.zeros_like(a),.01))
            values.append(.25*excess(predicted.omega[:,ids],seed['omega'][:,ids],target.omega[:,ids],.1))
        return torch.stack(values).mean()

    def proposal_supervision(self, proposal, target, seed_pose=None):
        # A rejected/scaled proposal still learns from the endpoint, while
        # accepted rollout states and history always follow real geometry.
        value=torch.stack([robust(proposal.x[:,ids]-target.x[:,ids],.01*length).mean()
                           for ids,length in self.groups]).mean()
        if self.rotating:
            from .multirate_objective import rotation_error
            error=rotation_error(proposal.q,target.q)
            value=value+.5*torch.stack([robust(error[:,ids],.03).mean() for ids,_ in self.rotating]).mean()
        if self.anti_degradation_weight:
            if seed_pose is None:raise ValueError('Anti-degradation supervision requires the actual analytic seed pose')
            penalties=[]
            for ids,length in self.groups:
                tolerance=(.005*length).clamp_max(.001)
                error=robust(proposal.x[:,ids]-target.x[:,ids],tolerance).mean(-1)
                baseline=robust(seed_pose['x'][:,ids]-target.x[:,ids],tolerance).mean(-1)
                excess=(error-baseline).clamp_min(0)
                # A fingertip cannot be hidden by averaging the entire robot.
                penalties.append(excess.mean()+excess.topk(max(1,(len(ids)+19)//20),dim=-1).values.mean())
            value=value+self.anti_degradation_weight*torch.stack(penalties).mean()
        if self.contact_retention_weight:
            value=value+self.contact_retention_weight*self.contact_retention(proposal,target)
        if self.contact_slip_weight:
            value=value+self.contact_slip_weight*self.contact_slip(proposal,target)
        return value

    def __call__(self, predicted, target, diagnostic):
        value, terms, metrics = super().__call__(predicted, target, diagnostic)
        if self.contact_retention_weight:
            terms['contact_retention']=self.contact_retention(predicted,target)
            value=value+self.contact_retention_weight*terms['contact_retention']
            metrics['contact_retention']=terms['contact_retention'].detach()
        if self.state_regret_weight and diagnostic.get('direct_seed_pose') is not None:
            terms['state_regret']=self.state_regret(predicted,target,diagnostic['direct_seed_pose'])
            value=value+self.state_regret_weight*terms['state_regret']
            metrics['state_regret']=terms['state_regret'].detach()
        if self.contact_slip_weight:
            terms['contact_slip']=self.contact_slip(predicted,target)
            value=value+self.contact_slip_weight*terms['contact_slip']
            metrics['contact_slip']=terms['contact_slip'].detach()
        # The legacy objective only reports angular speed in its Franka
        # grasp-relative branch. Every rotating family needs that target.
        if self.rotating and 'angular_velocity' not in terms:
            error = predicted.omega - target.omega
            terms['angular_velocity'] = torch.stack([robust(error[:, ids], .5).mean()
                                                     for ids, _ in self.rotating]).mean()
            value = value + WEIGHTS['angular_velocity'] * terms['angular_velocity']
        for name, mat in (('tets', 'tet_Dm'), ('triangles', 'tri_Dm')):
            groups = self.element_groups.get(name)
            if not groups:
                continue
            ids = getattr(self.scene, name)
            a = self.deformation_gradient(predicted.x, ids, getattr(self.scene, mat))
            b = self.deformation_gradient(target.x, ids, getattr(self.scene, mat))
            if name == 'tets':
                det_a, det_b = torch.linalg.det(a), torch.linalg.det(b)
                # A teacher/material-conditioned lower bound: large valid
                # compression is not confused with an inverted element.
                floor = torch.minimum(det_b.detach().clamp_min(0) * .5, det_b.new_full(det_b.shape, .15))
                deficit = (floor - det_a).clamp_min(0)
                error = torch.log(det_a.clamp_min(1e-6)) - torch.log(det_b.clamp_min(1e-6))
                replacement, _ = self.reduce_elements(error, groups, .1)
                replacement = replacement + torch.stack([robust(deficit[:, g], .05).mean() for g in groups]).mean()
                value = value + WEIGHTS['volume_barrier'] * (replacement - terms['volume_barrier'])
                terms['volume_barrier'] = replacement
                tail_error = robust(error, .1) + robust(deficit, .05)
                if self.volume_worst_weight:
                    # A few flattened tets must not disappear into a 5% tail
                    # mean. Teacher compression still sets the allowed floor.
                    debt=(floor.clamp_min(1e-6).log()-det_a.clamp_min(1e-6).log()).clamp_min(0)
                    terms['volume_worst_deficit']=torch.stack([robust(debt[:,g],.25).amax(-1).mean() for g in groups]).mean()
                    value=value+self.volume_worst_weight*terms['volume_worst_deficit']
                    metrics['volume_worst_deficit']=terms['volume_worst_deficit'].detach()
            else:
                error = (a.transpose(-1, -2) @ a - b.transpose(-1, -2) @ b).square().sum((-1, -2)).clamp_min(1e-24).sqrt()
                tail_error = robust(error, .1)
            tails = []
            for g in groups:
                errors = tail_error[:, g]
                tails.append(errors.topk(max(1, (len(g)+19)//20), dim=-1).values.mean())
            key = name + '_local_tail'
            terms[key] = torch.stack(tails).mean()
            value = value + .15 * terms[key]
            metrics[key] = terms[key].detach()
        return value, terms, metrics

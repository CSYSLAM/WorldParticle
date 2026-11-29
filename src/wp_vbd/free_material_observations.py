"""Supervise independently certified material observables, never a whole state."""
import torch


SCHEMA='native_free_material_observations_v1'
SCOPE='free_material_position_velocity_v1'


def convergence(left,right):
    """One fixed input-derived interior mask and unchanged absolute/RMS test."""
    from .cached_dynamics import pack_graphs
    from .contact_correction_cache import restore
    from .surface_dynamics_decoder import SurfaceDynamicsDecoder
    frame=right['frame'];batch=pack_graphs([frame],'cpu');scene=batch.scene
    contact,_,_=restore(scene,right['contact_packet'])
    ids=torch.where((scene.kind==1)&scene.movable)[0]
    ids=ids[~SurfaceDynamicsDecoder.contact_neighborhood(scene,batch.seed,contact,ids,3,minimum_depth=-.004)[0]]
    if len(ids)<16:raise ValueError('A nonempty material interior is required')
    lo=left['frame']['target'];hi=right['frame']['target'];h=frame['dt'];start=frame['start']['x'][:,ids]
    rms=lambda value:float(value.square().mean().sqrt())
    ve=rms(lo['v'][:,ids]-hi['v'][:,ids]);vt=.001+.05*rms(hi['v'][:,ids])
    me=rms((lo['x'][:,ids]-hi['x'][:,ids])/h);mt=.001+.05*rms((hi['x'][:,ids]-start)/h)
    row=dict(key=right['key'],observed_vertices=len(ids),velocity_ratio=ve/vt,motion_ratio=me/mt,
        velocity_rmse_m_s=ve,velocity_tolerance_m_s=vt,motion_rmse_m_s=me,motion_tolerance_m_s=mt)
    return batch,ids,row


def loss(model,sample,device,final_latent,*,position_tolerance=.00025,velocity_tolerance=.02):
    from .contact_correction_cache import supervised_loss
    from .multirate_objective import robust
    from .material_strain_features import hinge_coordinates
    if sample['frame']['provenance']['label_kind']!='CERTIFIED_NATIVE_INTERIOR_MATERIAL_OBSERVATIONS':
        raise ValueError('Explicit interior-observation provenance required')
    observed=sample['material_observations']
    if set(observed)!=set(('ids','position','velocity')):
        raise ValueError('Only certified material position and velocity may be supervised')
    packet=supervised_loss(model,sample,device,final_latent=final_latent,proposal_only=True)
    scene=packet['scene'];own=packet['proposal'];ids=observed['ids'].to(device)
    if not len(ids) or not bool(((scene.kind[ids]==1)&scene.movable[ids]).all()):
        raise ValueError('Observation mask must contain only movable material interior')
    target_x=observed['position'].to(own.x);target_v=observed['velocity'].to(own.v)
    dx=own.x[:,ids]-target_x;dv=own.v[:,ids]-target_v
    position=robust(dx,position_tolerance).mean();velocity=robust(dv,velocity_tolerance).mean()
    mapping=torch.full((scene.n,),-1,device=device,dtype=torch.long);mapping[ids]=torch.arange(len(ids),device=device)
    faces=scene.triangles;mask=(mapping[faces]>=0).all(-1);selected=mapping[faces[mask]]
    strain=position*0
    if len(selected):
        def metric(x):
            edge=x[:,selected[:,1:]]-x[:,selected[:,:1]]
            deformation=edge.transpose(-1,-2)@scene.tri_Dm[mask]
            return deformation.transpose(-1,-2)@deformation
        strain=robust(metric(own.x[:,ids])-metric(target_x),.02).mean()
    hinges=scene.bend_edges[scene.bending_indices];mask=(mapping[hinges]>=0).all(-1)
    selected=mapping[hinges[mask]];bending=position*0
    if len(selected):
        difference=hinge_coordinates(own.x[:,ids][:,selected])[0]-hinge_coordinates(target_x[:,selected])[0]
        bending=robust(torch.atan2(difference.sin(),difference.cos()),.1).mean()
    value=position+.5*velocity+.25*strain+.5*bending
    return value,dict(position_rms_m=float(dx.detach().square().sum(-1).mean().sqrt()),
        velocity_rms_m_s=float(dv.detach().square().sum(-1).mean().sqrt()),
        observed_vertices=len(ids),whole_state_supervision=False)

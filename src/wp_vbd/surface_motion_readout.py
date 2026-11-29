"""Time-scaled joint position/endpoint-velocity chart for neural cloth.

This parameterizes N's increment; it never changes an accepted history,
queries contacts, smooths a trajectory or solves another physical system.
"""
import torch


def material_endpoint_field(scene,state,features,dt,output_ids,field,contact=None):
    """Anisotropic NEW velocity residual, with no force/metric assembly.

    Dimensionless membrane/bending frequencies already available as model
    inputs scale tangential/normal authority separately. Actuated contacts
    retain full raw authority; their separate friction/normal map bounds it.
    This does not project the accepted cloth state or alter the parent field.
    """
    from .surface_material_features import normalized_material
    from .actuated_response import material_boundary_nodes
    faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
    points=state.x[:,faces]
    area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
    normals=torch.zeros_like(state.x).index_add(1,faces.flatten(),area[:,:,None,:].expand(-1,-1,3,-1).flatten(1,2))
    normals=torch.nn.functional.normalize(normals[:,output_ids],dim=-1,eps=1e-12)
    material=normalized_material(scene,features,dt)[:,output_ids].to(field)
    coefficient=torch.expm1(8*material).clamp_min(0)
    tangent_scale=torch.rsqrt(1+coefficient[...,:1])
    normal_scale=torch.rsqrt(1+coefficient[...,2:3])
    value=field[:,output_ids,:3]
    normal=(value*normals).sum(-1,keepdim=True)*normals
    filtered=(value-normal)*tangent_scale+normal*normal_scale
    boundary=material_boundary_nodes(scene,contact,state.x)[:,output_ids]
    filtered=torch.where(boundary[...,None],value,filtered)
    return field.index_copy(1,output_ids,torch.cat((filtered,field[:,output_ids,3:]),-1))


def bounded_endpoint_residual(base,raw,limit):
    """Add a separate learned endpoint increment with exact zero migration.

    The caller supplies an O(h) physical speed envelope. Unlike enlarging
    the old response's smooth bound, a zero extra field leaves base exact.
    The final radial cap prevents the two fields exceeding that envelope.
    """
    tiny=torch.finfo(base.dtype).tiny
    residual=raw*(limit/(raw.square().sum(-1,keepdim=True)+limit.square()+tiny).sqrt())
    proposed=base+residual
    return proposed*(limit/proposed.norm(dim=-1,keepdim=True).clamp_min(tiny)).clamp_max(1)


def coupled_increment(scene,start,delta,velocity,seed_velocity,dt,ids,*,factor=1.5,version=1,defect_budget_scale=None):
    if version not in (1,2,3) or factor<=0:
        raise ValueError('A supported surface chart and positive defect factor are required')
    if not len(ids):return delta
    seed=seed_velocity[:,ids,:3]
    gravity=scene.gravity.to(delta)
    if gravity.ndim==1:gravity=gravity[None,None]
    elif gravity.ndim==2:gravity=gravity[None] if len(gravity)==1 else gravity[None,ids]
    else:gravity=gravity[:,ids]
    gravity=gravity.norm(dim=-1,keepdim=True)
    dv=velocity[:,ids,:3]
    if version==1:
        change=(seed-start.v[:,ids]).norm(dim=-1,keepdim=True)
        integral=.5*dt*dv
    else:
        # A1 velocity is (x_A1-x_start)/h. Therefore x_new equals
        # x_start+h*v_endpoint+learned_defect, not a midpoint increment.
        change=(seed+dv.detach()-start.v[:,ids]).norm(dim=-1,keepdim=True)
        if version==3:
            # A coarse predictor's endpoint error also estimates unresolved
            # within-step motion. This retains genuine impact/oscillation
            # defects when the two physical endpoint velocities nearly agree.
            change=change+dv.detach().norm(dim=-1,keepdim=True)
        integral=dt*dv
    budget=factor*dt*(change+gravity*dt)
    if defect_budget_scale is not None:budget=budget*defect_budget_scale
    defect=delta[:,ids,:3]-integral
    # Smooth bounded learned quadrature defect, with finite gradients even
    # for an excessive raw proposal. For finite acceleration its scale is
    # O(h^2); a zero NN remains exactly zero, including in gravity.
    denominator=(defect.square().sum(-1,keepdim=True)+budget.square()+torch.finfo(delta.dtype).tiny).sqrt()
    translated=integral+defect*(budget/denominator)
    field=torch.cat((translated,delta[:,ids,3:]),-1)
    return delta.index_copy(1,ids,field)

"""Versioned cloth material inputs from existing raw fields.

Decode the existing log1p(k*h²) material channel. Version1 retains the
checkpoint-compatible descriptors, including its old squared-length bending
scale. Version2 uses the
Native energy k*rest_edge_length*angle^2/2, hence bending k*h^2/(m*length)
and c*h/(m*length). No energy, gradient, Hessian or inverse is assembled. Static material
preprocessing is cached per asset and step size, entirely on its device.
"""
import torch


def _rest_hinge_lengths(scene,edges):
    """Recover immutable rest lengths from the cached triangle material map.

    Static 2x2 adjugates and edge lookup only. This also works in old A1
    caches which retain tri_Dm but omit Native bend_length and slice maps.
    Folded scene.rest_x is not the constitutive rest metric.
    """
    tensors=(scene.triangles,scene.tri_Dm)
    key=tuple((id(t),t._version) for t in tensors)
    cached=getattr(scene,'_surface_rest_edge_table',None)
    if cached is None or cached[0]!=key:
        dm=scene.tri_Dm.double();a,b=dm[:,0,0],dm[:,0,1];c,d=dm[:,1,0],dm[:,1,1]
        determinant=(a*d-b*c).abs().clamp_min(1e-30)
        lengths=torch.stack(((d*d+c*c).sqrt(),(b*b+a*a).sqrt(),
                             ((d+b).square()+(c+a).square()).sqrt()),-1)/determinant[:,None]
        pairs=scene.triangles[:,[[0,1],[0,2],[1,2]]].flatten(0,1).sort(-1).values
        keys,order=(pairs[:,0]*scene.n+pairs[:,1]).sort()
        cached=(key,keys,lengths.flatten()[order]);scene._surface_rest_edge_table=cached
    desired=edges.sort(-1).values;desired=desired[:,0]*scene.n+desired[:,1]
    indices=torch.searchsorted(cached[1],desired).clamp_max(len(cached[1])-1)
    if not bool((cached[1][indices]==desired).all()):
        raise ValueError('Every material hinge must have an immutable incident triangle')
    return cached[2][indices]


def normalized_material(scene,features,dt,*,version=1):
    if version not in (1,2):raise ValueError('Unknown material conditioning version')
    tensors=[scene.mass,scene.rest_x]
    tensors += [getattr(scene,k) for k in ('tri_material','bend_material') if hasattr(scene,k)]
    if version==2:tensors.extend((scene.triangles,scene.tri_Dm))
    key=(float(dt),int(getattr(scene,'static_geometry_generation',0)),tuple((id(t),t._version) for t in tensors))
    cache_name='_surface_material_conditioning' if version==1 else '_surface_physical_material_conditioning'
    cached=getattr(scene,cache_name,None)
    if cached is not None and cached[0]==key:return cached[1]
    with torch.no_grad():
        material=features.material.double();value=material.new_zeros(len(material),scene.n,4)
        count=material.new_zeros(scene.n,4)
        kinds=scene.layout.relation_kind;incidence=scene.layout.incidence
        for kind,width,channels in ((1,3,(0,1)),(2,4,(2,3))):
            rows=torch.where((kinds==kind)&(incidence[:,:width]>=0).all(-1))[0]
            ids=incidence[rows,:width]
            if not len(rows):continue
            valid=(scene.kind[ids]==1).all(-1);rows=rows[valid];ids=ids[valid]
            if not len(rows):continue
            encoded=torch.expm1(10*material[:,rows])
            if kind==1:
                stiffness=.5*(encoded[...,0]+encoded[...,1]);damping=encoded[...,2]/dt
            else:
                if version==1:
                    denominator=(scene.rest_x[ids[:,-1]]-scene.rest_x[ids[:,-2]]).square().sum(-1).clamp_min(1e-12)
                else:
                    denominator=_rest_hinge_lengths(scene,ids[:,-2:]).to(material).clamp_min(1e-12)
                stiffness=encoded[...,0]/denominator;damping=encoded[...,1]/(dt*denominator)
            for channel,coefficient in zip(channels,(stiffness,damping)):
                for corner in range(width):
                    value[:,:,channel].index_add_(1,ids[:,corner],coefficient)
                    count[:,channel].index_add_(0,ids[:,corner],count.new_ones(len(ids)))
        value=value/count.clamp_min(1)[None]/scene.mass.clamp_min(1e-12)[None,:,None]
        value=torch.log1p(value.clamp_min(0)).clamp_max(16).float()/8
    setattr(scene,cache_name,(key,value))
    return value

"""Rest-relative geometric material coordinates, without H or a solve."""
import torch
from . import math3d as so3


def hinge_coordinates(points):
    """Signed angle and its exact point gradient (opposites, then edge).

    The closed form avoids an extra autograd pass for neural input geometry.
    Degenerate elements are handled by the existing physical domain checks.
    """
    a,b,c,d=points.unbind(-2)
    edge=d-c;square=edge.square().sum(-1).clamp_min(1e-24);length=square.sqrt()
    n0=torch.linalg.cross(c-a,d-a);n1=torch.linalg.cross(d-b,c-b)
    g0=-length[...,None]*n0/n0.square().sum(-1).clamp_min(1e-24)[...,None]
    g1=-length[...,None]*n1/n1.square().sum(-1).clamp_min(1e-24)[...,None]
    t0=((a-c)*edge).sum(-1)/square;t1=((b-c)*edge).sum(-1)/square
    g2=(t0-1)[...,None]*g0+(t1-1)[...,None]*g1
    g3=-t0[...,None]*g0-t1[...,None]*g1
    n0=so3.normalize(n0);n1=so3.normalize(n1)
    angle=torch.atan2((torch.linalg.cross(n0,n1)*edge/length[...,None]).sum(-1),(n0*n1).sum(-1))
    return angle,torch.stack((g0,g1,g2,g3),-2)


def coordinates(scene,x,relation_count):
    """Two scalar node/row channels and independent stretch/bend directions.

    The directions describe geometry and carry no constitutive amplitude.
    Material constants remain explicit backbone inputs. Neural coefficients
    choose the magnitude; no elastic equilibrium or amplitude is solved.
    """
    batch=len(x);nodes=x.new_zeros(batch,scene.n,2)
    relation=x.new_zeros(batch,relation_count,2)
    directions=x.new_zeros(batch,scene.n,2,3);degree=x.new_zeros(scene.n,2)
    slices=getattr(scene,'structural_slices',{})
    for key in ('tets','triangles'):
        spec=slices.get(key)
        if spec is None:continue
        sl,selected=spec
        if not len(selected):continue
        ids=getattr(scene,key)[selected]
        dm=(scene.tet_Dm if key=='tets' else scene.tri_Dm)[selected]
        points=x[:,ids];f=(points[:,:,1:]-points[:,:,:1]).transpose(-1,-2)@dm
        metric=f.transpose(-1,-2)@f-torch.eye(f.shape[-1],device=x.device,dtype=x.dtype)
        magnitude=metric.square().sum((-1,-2)).clamp_min(1e-30).sqrt()
        relation[:,sl,0]=metric.diagonal(dim1=-2,dim2=-1).mean(-1).clamp(-4,4)
        relation[:,sl,1]=magnitude.clamp_max(4)
        m=torch.cat((-dm.sum(-2,keepdim=True),dm),-2)
        gradient=(f@metric)[:,:,None]@m[None,...,None]
        gradient=-gradient[...,0]
        gradient=gradient/gradient.square().sum((-1,-2),keepdim=True).clamp_min(1e-30).sqrt()
        gradient=gradient*(magnitude/(1+magnitude))[...,None,None]
        directions[:,:,0].index_add_(1,ids.flatten(),gradient.flatten(1,2))
        scalar=magnitude.clamp_max(4)[...,None].expand(-1,-1,ids.shape[-1])
        nodes[:,:,0].index_add_(1,ids.flatten(),scalar.flatten(1,2))
        degree[:,0].index_add_(0,ids.flatten(),x.new_ones(ids.numel()))
    spec=slices.get('bend_edges')
    if spec is not None and len(spec[1]):
        sl,selected=spec;ids=scene.bend_edges[selected]
        angle,jacobian=hinge_coordinates(x[:,ids])
        from .bending_angle import difference
        delta=difference(scene,angle,scene.bend_angle[selected])
        # Hinge winding changes delta and its gradient together. Amplitude
        # features are invariant; the vector retains the relaxation sign.
        relation[:,sl]=torch.stack((1-delta.cos(),delta.square()/(1+delta.square())),-1)
        magnitude=delta.abs()
        gradient=-jacobian*delta[...,None,None]
        gradient=gradient/gradient.square().sum((-1,-2),keepdim=True).clamp_min(1e-30).sqrt()
        gradient=gradient*(magnitude/(.1+magnitude))[...,None,None]
        directions[:,:,1].index_add_(1,ids.flatten(),gradient.flatten(1,2))
        nodes[:,:,1].index_add_(1,ids.flatten(),magnitude.clamp_max(4)[...,None].expand(-1,-1,4).flatten(1,2))
        degree[:,1].index_add_(0,ids.flatten(),x.new_ones(ids.numel()))
    return nodes/degree.clamp_min(1)[None],relation,directions/degree.clamp_min(1)[None,:,:,None]


def volume_coordinates(scene,x,relation_count,*,deficit_floor=None):
    """Explicit volume invariants and a cofactor direction; no inverse/H.

    Cofactors remain defined at a flattened tetrahedron. Amplitudes and
    material-dependent compression are learned, not solved by this feature.
    Non-volume families return exact zeros, including the input adapters.
    """
    nodes=x.new_zeros(len(x),scene.n,2)
    relation=x.new_zeros(len(x),relation_count,2)
    direction=x.new_zeros(len(x),scene.n,3)
    spec=getattr(scene,'structural_slices',{}).get('tets')
    if spec is None or not len(spec[1]):return nodes,relation,direction
    sl,selected=spec;ids=scene.tets[selected];dm=scene.tet_Dm[selected]
    points=x[:,ids];f=(points[:,:,1:]-points[:,:,:1]).transpose(-1,-2)@dm
    a,b,c=f.unbind(-1)
    cof=torch.stack((torch.linalg.cross(b,c),torch.linalg.cross(c,a),torch.linalg.cross(a,b)),-1)
    determinant=(a*cof[...,0]).sum(-1)
    logj=determinant.clamp_min(1e-8).log().clamp(-8,4)
    relation[:,sl]=torch.stack((logj,(1-determinant).clamp(-4,1)),-1)
    index=ids.flatten();degree=x.new_zeros(scene.n).index_add(0,index,x.new_ones(len(index)))
    nodes[:,:,0].index_add_(1,index,logj[...,None].expand(-1,-1,4).flatten(1,2))
    nodes[:,:,0]/=degree.clamp_min(1)[None]
    compression=(-logj).clamp_min(0)[...,None].expand(-1,-1,4).flatten(1,2)
    nodes[:,:,1].scatter_reduce_(1,index[None].expand(len(x),-1),compression,reduce='amax',include_self=True)
    m=torch.cat((-dm.sum(-2,keepdim=True),dm),-2)
    gradient=((cof[:,:,None]@m[None,...,None])[...,0])
    gradient=gradient/gradient.square().sum((-1,-2),keepdim=True).clamp_min(1e-30).sqrt()
    if deficit_floor is None:
        error=1-determinant
        strength=error/(.1+error.abs())
    else:
        # Focus a learned anti-collapse readout on deficient elements.
        # Healthy compressed neighbours must not overwhelm a few flat tets.
        debt=(logj.new_tensor(deficit_floor).log()-logj).clamp_min(0)
        strength=debt/(1+debt)
    gradient=gradient*strength[...,None,None]
    direction.index_add_(1,index,gradient.flatten(1,2))
    return nodes,relation,direction/degree.clamp_min(1)[None,:,None]

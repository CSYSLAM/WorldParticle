"""A free elastic sheet with two prescribed end edges and smooth twisting.

Only the end-edge particles are commanded. All interior motion is solved.
Flat stress-free geometry is distinct from the initially hanging shape.
"""
from types import SimpleNamespace
import math
import numpy as np


def phase(time,*,angle=180.,turn_time=2.,hold_time=.6,settle_time=.6):
    def ramp(u):
        u=max(0.,min(1.,u));return u*u*(3-2*u)
    t=time-settle_time
    if t<0:return 0.,'settle'
    if t<turn_time:return math.radians(angle)*ramp(t/turn_time),'twist'
    t-=turn_time
    if t<hold_time:return math.radians(angle),'hold twist'
    t-=hold_time
    if t<turn_time:return math.radians(angle)*(1-ramp(t/turn_time)),'untwist'
    return 0.,'free relaxation'


def build(wp,newton,*,device='cuda:0',resolution=16,width=.20,length=.40,span=.35,
          membrane=600.,bending=.00008,membrane_damping=.008,bending_damping=.00002,
          density=.25,gravity=9.81,angle=180.,turn_time=2.,hold_time=.6,settle_time=.6):
    if not 0<span<length or min(width,membrane,density,turn_time)<=0:
        raise ValueError('Positive dimensions/materials and span shorter than length required')
    if resolution<4 or bending<0 or membrane_damping<0 or bending_damping<0:
        raise ValueError('Valid resolution and nonnegative bending/damping required')
    nx=resolution;ny=max(4,round(resolution*width/length));height=.55
    flat=np.array([[-length/2+i*length/nx,-width/2+j*width/ny,height]
        for i in range(nx+1) for j in range(ny+1)],dtype=np.float32)
    faces=[]
    for i in range(nx):
        for j in range(ny):
            a=i*(ny+1)+j;b=a+ny+1;faces.extend(((a,b,b+1),(a,b+1,a+1)))
    faces=np.asarray(faces,dtype=np.int32)
    # Catenary parameter from L=2*a*sinh(D/(2*a)). This is only a
    # reasonable shared initial shape; it does not drive later free nodes.
    lo=span/100;hi=100*length
    for _ in range(80):
        a=(lo+hi)/2
        if 2*a*math.sinh(span/(2*a))>length:lo=a
        else:hi=a
    a=(lo+hi)/2;s=flat[:,0].astype(float)
    points=flat.copy();points[:,0]=a*np.arcsinh(s/a)
    points[:,2]=height+np.sqrt(a*a+s*s)-math.sqrt(a*a+(length/2)**2)
    builder=newton.ModelBuilder(gravity=(0.,0.,-gravity))
    builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(0.),
        vertices=flat.tolist(),indices=faces.ravel().tolist(),density=density,
        tri_ke=membrane,tri_ka=membrane,tri_kd=membrane_damping,edge_ke=bending,edge_kd=bending_damping,
        particle_radius=.001,color=(.12,.55,.74))
    pins=np.r_[np.arange(ny+1),nx*(ny+1)+np.arange(ny+1)]
    for i in range(len(points)):builder.particle_q[i]=wp.vec3(*points[i])
    for i in pins:builder.particle_mass[i]=0.;builder.particle_flags[i]=0
    builder.add_ground_plane(height=0.)
    builder.color();model=builder.finalize(device=device)
    model.soft_contact_ke=1e4;model.soft_contact_kd=2.;model.soft_contact_mu=.5
    options=dict(angle=angle,turn_time=turn_time,hold_time=hold_time,settle_time=settle_time)
    params=dict(resolution=resolution,width=width,length=length,span=span,membrane=membrane,bending=bending,
        membrane_damping=membrane_damping,bending_damping=bending_damping,density=density,gravity=gravity,**options)
    return SimpleNamespace(model=model,state_0=model.state(),state_1=model.state(),control=model.control(),
        material_rest=flat,faces=faces,pins=pins,nx=nx,ny=ny,height=height,span=span,width=width,
        duration=settle_time+2*turn_time+hold_time+1.,options=options,parameters=params)


def command(example,time,wp):
    """Set only prescribed edge positions/velocities on the current device."""
    import torch
    angle,label=phase(time,**example.options)
    before,_=phase(max(0.,time-1e-5),**example.options)
    angular=(angle-before)/1e-5
    if not hasattr(example,'_pin_ids'):
        device=wp.to_torch(example.state_0.particle_q).device
        example._pin_ids=torch.as_tensor(example.pins,device=device,dtype=torch.long)
        example._pin_y=torch.linspace(-example.width/2,example.width/2,example.ny+1,device=device).repeat(2)
        example._pin_sign=torch.cat((-torch.ones(example.ny+1,device=device),torch.ones(example.ny+1,device=device)))
    y=example._pin_y;sign=example._pin_sign;theta=.5*angle*sign;rate=.5*angular*sign
    xyz=torch.stack((sign*example.span/2,y*theta.cos(),example.height+y*theta.sin()),-1)
    velocity=torch.stack((torch.zeros_like(y),-y*theta.sin()*rate,y*theta.cos()*rate),-1)
    for state in (example.state_0,example.state_1):
        wp.to_torch(state.particle_q).index_copy_(0,example._pin_ids,xyz)
        wp.to_torch(state.particle_qd).index_copy_(0,example._pin_ids,velocity)
    return label

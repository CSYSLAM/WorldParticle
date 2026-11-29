"""Fabric shading on the recorded surface, without changing its geometry."""
import numpy as np


def vertex_normals(points, faces):
    points=np.asarray(points,dtype=np.float32);faces=np.asarray(faces,dtype=np.int32)
    triangle=points[faces]
    area=np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
    normal=np.zeros_like(points)
    for corner in range(3):np.add.at(normal,faces[:,corner],area)
    length=np.linalg.norm(normal,axis=-1,keepdims=True)
    return normal/np.maximum(length,1e-20)


def fabric_texture(size=1024):
    """Deterministic fine weave and a narrow stitched hem in material UVs."""
    v,u=np.mgrid[:size,:size].astype(np.float32)/(size-1)
    warp=(.5+.5*np.cos(2*np.pi*256*u))**3
    weft=(.5+.5*np.cos(2*np.pi*256*v))**3
    crossing=((np.floor(u*256)+np.floor(v*256))%2)*2-1
    light=.90+.06*warp+.06*weft+.018*crossing*(warp-weft)
    border=np.minimum.reduce((u,v,1-u,1-v))
    light*=np.where(border<.014,.82,1.)
    seam=(abs(border-.008)<.0012)&((np.floor((u+v)*128)%2)==0)
    light=np.where(seam,1.08,light)
    return np.clip(light[...,None]*np.array([.24,.49,.57])*255,0,255).astype(np.uint8)

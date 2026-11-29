"""Compare saved cloth deformation rates at a common real sampling rate.

No dynamics, interpolation or smoothing. Native references are explicitly
identified; material COM transport is removed using lumped triangle mass.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path,hz):
    run=json.loads((path/'run.json').read_text())
    if run['status']!='COMPLETE':raise ValueError('Complete recording required')
    with np.load(path/'trajectory.npz') as z:
        sub='substep_physical_time' in z
        x=z['substep_particle_position' if sub else 'particle_position'].astype(float)
        t=z['substep_physical_time' if sub else 'physical_time'].astype(float)
        f=z['faces'].copy();rest=z['particle_material_rest'].astype(float) if 'particle_material_rest' in z else z['particle_rest'].astype(float)
        edges=rest[f[:,1:]]-rest[f[:,:1]]
        mass=np.zeros(len(rest));area=np.linalg.norm(np.cross(edges[:,0],edges[:,1]),axis=-1)
        for corner in range(3):np.add.at(mass,f[:,corner],area/6)
        if 'particle_mass' in z:mass=z['particle_mass'].astype(float)
    stride=round(1/(hz*np.median(np.diff(t))))
    if stride<1 or not np.isclose(np.median(np.diff(t))*stride,1/hz,rtol=1e-5,atol=1e-8):
        raise ValueError(f'{path}: cannot select {hz}Hz without interpolation')
    return dict(run=run,x=x[::stride],t=t[::stride],faces=f,rest=rest,mass=mass/mass.sum(),substep_source=sub)


def hinges(x,faces):
    adjacent={}
    for fi,face in enumerate(faces):
        for a,b in zip(face,np.roll(face,-1)):
            adjacent.setdefault(tuple(sorted((int(a),int(b)))),[]).append((fi,int(a),int(b)))
    pairs=[v for v in adjacent.values() if len(v)==2]
    first=np.array([p[0][0] for p in pairs]);second=np.array([p[1][0] for p in pairs])
    a=np.array([p[0][1] for p in pairs]);b=np.array([p[0][2] for p in pairs])
    tri=x[:,faces];normal=np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-20)
    axis=x[:,b]-x[:,a];axis/=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1e-20)
    return np.arctan2((np.cross(normal[:,first],normal[:,second])*axis).sum(-1),(normal[:,first]*normal[:,second]).sum(-1))


def measure(data):
    x,t,f,mass=data['x'],data['t'],data['faces'],data['mass']
    relative=x-(x*mass[None,:,None]).sum(1,keepdims=True)
    h=np.diff(t);velocity=np.diff(relative,axis=0)/h[:,None,None]
    acceleration=2*np.diff(velocity,axis=0)/(h[:-1]+h[1:])[:,None,None]
    norm=np.linalg.norm(acceleration,axis=-1)
    theta=hinges(x,f);delta=np.diff(theta,axis=0);delta=np.arctan2(np.sin(delta),np.cos(delta))
    rates=abs(delta)/h[:,None]
    ref=data['rest'][f];edge=ref[:,1:]-ref[:,:1]
    current=x[:,f];current=current[:,:,1:]-current[:,:,:1]
    normalized=np.linalg.solve(np.linalg.cholesky(edge@edge.swapaxes(-1,-2))[None],current)
    stretch=np.sqrt(np.linalg.eigvalsh(normalized@normalized.swapaxes(-1,-2)).clip(0))
    phases={}
    for name,lo,hi in [('pregrasp',0.,.3),('lift',.3,2.1),('hold',2.1,float(t[-1]))]:
        a=(t[1:-1]>=lo-1e-8)&(t[1:-1]<=hi+1e-8)
        b=(t[1:]>=lo-1e-8)&(t[1:]<=hi+1e-8)
        if not a.any() or not b.any():continue
        phases[name]=dict(deformation_acceleration_rms_m_s2=float(np.sqrt((norm[a]**2*mass[None]).sum(-1).mean())),
            acceleration_p99_m_s2=float(np.quantile(norm[a],.99)),hinge_rate_p99_rad_s=float(np.quantile(rates[b],.99)),
            maximum_hinge_change_deg=float(np.rad2deg(abs(delta[b])).max()))
    return dict(recording_mode=data['run']['mode'],physical_seconds=float(t[-1]),saved_samples=len(t),
        diagnostic_substeps_used=data['substep_source'],maximum_principal_stretch=float(stretch.max()),phases=phases)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recordings',type=Path,nargs='+',required=True)
    p.add_argument('--reference',type=Path);p.add_argument('--hz',type=int,choices=(60,180),default=60)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    reference=load(a.reference,a.hz) if a.reference else None
    rows=[]
    for path in a.recordings:
        data=load(path,a.hz);row=dict(recording=str(path.resolve()),**measure(data))
        if reference is not None:
            ref=reference
            if data['x'].shape!=ref['x'].shape or not np.array_equal(data['faces'],ref['faces']) or not np.allclose(data['t'],ref['t'],atol=1e-8):
                raise ValueError('Reference shape/time/topology mismatch')
            def local(d):return d['x']-(d['x']*d['mass'][None,:,None]).sum(1,keepdims=True)
            row['COM_removed_reference_shape_rms_mm']=float(np.sqrt(((local(data)-local(ref))**2).sum(-1).mean())*1000)
        rows.append(row)
    result=dict(sample_hz=a.hz,reference=str(a.reference.resolve()) if a.reference else None,cases=rows,
        scope='Saved-state temporal diagnostics, physical mass-weighted material transport removed. No state interpolation/filtering or dynamics; no universal physical-validity or zero-penetration certificate.')
    if reference is not None:result['reference_metrics']=measure(reference)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

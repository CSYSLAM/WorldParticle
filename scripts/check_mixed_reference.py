"""Independent geometric and iteration checks of the mixed reference fixture."""

import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def rotate(q,v):
    import numpy as np
    return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)


def main():
    import numpy as np
    config=json.loads((ROOT/'configs/live_v2.json').read_text())
    sys.path.insert(0,config['newton_root'])
    import warp as wp
    import newton
    from wp_vbd.mixed_demo import build_mixed
    directory=ROOT/'reports/mixed_v2'
    paths=[directory/'reference64.npz',directory/'reference128_final.npz']
    archives=[np.load(path,allow_pickle=False) for path in paths]
    metadata=[json.loads(str(archive['metadata'])) for archive in archives]
    if metadata[0]['spec'] != metadata[1]['spec']:
        raise ValueError('Reference fixtures differ')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    def forbidden(*args,**kwargs):raise RuntimeError('No teacher calls inside independent fixture verification')
    newton.solvers.SolverVBD.__init__=forbidden
    model,groups=build_mixed(metadata[0]['spec'],'cpu',newton,wp)
    a,b=archives
    particle_error=float(np.linalg.norm(a['particle_q']-b['particle_q'],axis=-1).max()/.4)
    body_error=float(np.linalg.norm(a['body_q'][...,:3]-b['body_q'][...,:3],axis=-1).max()/.4)
    qa=a['body_q'][...,3:].astype(np.float64);qb=b['body_q'][...,3:].astype(np.float64)
    qa/=np.linalg.norm(qa,axis=-1,keepdims=True);qb/=np.linalg.norm(qb,axis=-1,keepdims=True)
    difference=np.minimum(np.linalg.norm(qa-qb,axis=-1),np.linalg.norm(qa+qb,axis=-1))
    angular=float(np.degrees(4*np.arcsin(np.minimum(1,.5*difference))).max())
    per_body=np.full(model.body_count,np.inf)
    for i,body in enumerate(model.shape_body.numpy()):
        if body<0:continue
        scale=model.shape_scale.numpy()[i];xf=model.shape_transform.numpy()[i];kind=int(model.shape_type.numpy()[i])
        if kind==int(newton.GeoType.BOX):
            local=np.asarray([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*scale;radius=0
        elif kind==int(newton.GeoType.CAPSULE):
            local=np.asarray([[0,0,-scale[1]],[0,0,scale[1]]]);radius=scale[0]
        else:raise ValueError('Unsupported fixture shape')
        local=xf[:3]+rotate(xf[3:],local)
        world=a['body_q'][:,body,None,:3]+rotate(a['body_q'][:,body,None,3:],local)
        per_body[body]=min(per_body[body],float(world[...,2].min()-radius))
    for entry in groups:
        if entry['particle_end']>entry['particle_start']:
            height=float(a['particle_q'][:,entry['particle_start']:entry['particle_end'],2].min())
            activation=metadata[0]['spec']['plane']['activation_radius']+metadata[0]['spec']['plane']['rigid_margin']
        else:
            height=float(per_body[entry['body_start']:entry['body_end']].min())
            activation=metadata[0]['spec']['plane']['rigid_margin']
        entry.update(minimum_physical_surface_height=height,contact_activation_distance=activation,entered_ground_activation_band=height<=activation+1e-4)
    position_tolerance=config['convergence_max_position_error_over_L']
    passed=particle_error<=position_tolerance and body_error<=position_tolerance and angular<=.5
    passed=passed and all(entry['minimum_physical_surface_height']>=0 and entry['entered_ground_activation_band'] for entry in groups)
    for archive in archives:
        p=archive['particle_q'][:,model.tet_indices.numpy()]
        minimum=float(np.linalg.det((p[:,:,1:]-p[:,:,:1]).swapaxes(-1,-2)@model.tet_poses.numpy()).min())
        passed=passed and minimum>=.05 and len(archive['particle_q'])==241
    report={'status':'PASS' if passed else 'FAIL','scope':'One mixed reference fixture, not model inference or all-parameter teacher acceptance','source_sha':metadata[0]['source_sha'],'files':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},'steps':240,'seconds':2.,'iteration_counts':[64,128],'maximum_particle_position_difference_over_L':particle_error,'maximum_body_position_difference_over_L':body_error,'maximum_body_angular_difference_degrees':angular,'position_tolerance_over_L':position_tolerance,'angle_tolerance_degrees':.5,'minimum_detF':minimum,'object_ground_checks':groups,'teacher_in_verifier':'FORBIDDEN'}
    (directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()

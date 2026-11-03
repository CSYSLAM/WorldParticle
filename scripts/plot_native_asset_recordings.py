"""Scientific snapshots and volume curves from recorded states, not live FPS."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def primitive_mesh(shape,k):
    if shape['kind']==7:
        v=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*shape['scale']
        faces=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
    else:
        radius=shape['scale'][0];height=shape['scale'][1] if shape['kind']==4 else 0.
        angle=np.arange(16)*2*np.pi/16
        phi=np.concatenate((np.linspace(-np.pi/2,0,5),np.linspace(0,np.pi/2,5)))
        z=radius*np.sin(phi)+np.concatenate((np.full(5,-height),np.full(5,height)))
        v=np.stack((radius*np.cos(phi)[:,None]*np.cos(angle),radius*np.cos(phi)[:,None]*np.sin(angle),np.broadcast_to(z[:,None],(10,16))),axis=-1).reshape(-1,3)
        faces=np.array([[i*16+j,i*16+(j+1)%16,(i+1)*16+(j+1)%16,(i+1)*16+j] for i in range(9) for j in range(16)])
    return (v@shape['rotation'][k].T+shape['center'][k])[faces]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-report',action='append',type=Path,required=True)
    parser.add_argument('--label',action='append',default=[],help='Optional short explicit label for each run-report, in the same order')
    parser.add_argument('--times',default='0,0.32,0.94');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.label and len(args.label)!=len(args.run_report):parser.error('Exactly one label per run-report required')
    times=[float(x) for x in args.times.split(',')];records=[]
    from wp_vbd.native_pair_geometry import world_shapes
    for run_index,path in enumerate(args.run_report):
        run=json.loads(path.read_text());descriptor=Path(run['static_asset_descriptor'])
        if run['failure'] is not None or digest(descriptor)!=run['static_asset_descriptor_sha256']:raise ValueError('Unchanged complete native recording required')
        reference=run.get('reference_only') is True
        if run['status']!=('OFFLINE_NATIVE_ASSET_REFERENCE_GENERATED' if reference else 'NATIVE_ASSET_INFERENCE_EXECUTED'):raise ValueError('Unknown recording kind')
        with np.load(descriptor,allow_pickle=False) as a:source={k[8:]:a[k] for k in a.files if k.startswith('source__')}
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as a:points=a['particle_q'].astype(float);pose=a['body_q'].astype(float)
        if len(points)!=run['physical_substeps']+1 or any(t<0 or t>run['physical_seconds'] for t in times):raise ValueError('Requested time outside recording')
        label='Native VBD reference (offline)' if reference else ('Shared NN + physical operators' if run['learned_corrections_enabled'] else 'Physical operators only')
        soft_objects=[o for o in run.get('asset',{}).get('resolved_spec',{}).get('objects',[]) if o.get('family')=='softbody']
        if len(soft_objects)==1:
            material=soft_objects[0]['material'];label+=f' (mu={material["mu"]:g}, lambda={material["lambda"]:g} Pa)'
        if args.label:label=args.label[run_index]
        shapes=world_shapes(source,pose);tets=source.get('tet_indices',np.empty((0,4),int));profile=None
        if len(tets):
            rest=source['particle_q'].astype(float);dm=(rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(0,2,1)
            deformation=(points[:,tets[:,1:]]-points[:,tets[:,:1]]).transpose(0,1,3,2)@np.linalg.inv(dm)
            j=np.linalg.det(deformation);weight=np.abs(np.linalg.det(dm));profile=(j.min(-1),(j*weight).sum(-1)/weight.sum())
        records.append((run,source,points,shapes,label,profile))
    bounds=[]
    for run,source,points,shapes,label,profile in records:
        if points.shape[1]:bounds.append(points.reshape(-1,3))
        for shape in shapes:
            radius=np.linalg.norm(shape['scale']);bounds.extend([shape['center']-radius,shape['center']+radius])
    bound=np.concatenate(bounds);lower=bound.min(0);upper=bound.max(0);lower[2]=min(lower[2],0.)
    padding=.06*max((upper-lower).max(),1e-3);lower-=padding;upper+=padding
    fig=plt.figure(figsize=(5*len(times),3.8*len(records)))
    for row,(run,source,points,shapes,label,profile) in enumerate(records):
        faces=source.get('tri_indices',np.empty((0,3),int));soft=set(source.get('tet_indices',np.empty((0,4),int)).flatten())
        colors=['#e79a32' if any(int(v) in soft for v in f) else '#548fb8' for f in faces]
        for column,time in enumerate(times):
            k=round(time/run['physical_dt']);ax=fig.add_subplot(len(records),len(times),row*len(times)+column+1,projection='3d')
            if len(faces):ax.add_collection3d(Poly3DCollection(points[k,faces],facecolors=colors,edgecolors='#333333',linewidths=.55,alpha=.83))
            for shape in shapes:
                color=source.get('shape_color',np.full((len(source['shape_type']),3),.5))[shape['shape']]
                ax.add_collection3d(Poly3DCollection(primitive_mesh(shape,k),facecolors=color,edgecolors='none',alpha=.65))
            ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]),zlim=(lower[2],upper[2]),xlabel='x (m)',ylabel='y (m)',zlabel='z (m)')
            ax.set_box_aspect(upper-lower);ax.view_init(elev=23,azim=-62)
            ax.set_title(f'{label}\nRecorded physical time {k*run["physical_dt"]:.3f} s',fontsize=10)
    fig.suptitle('Offline snapshots of actual recorded states; no live inference or FPS measurement',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96));args.output.mkdir(parents=True);fig.savefig(args.output/'snapshots.png',dpi=155);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for run,source,points,shapes,label,profile in records:
        if profile is None:continue
        time=np.arange(len(points))*run['physical_dt']
        for axis,value in zip(axes,profile):axis.plot(time,value,label=label,linewidth=1.4)
    for axis,title in zip(axes,('Worst local tetrahedron volume ratio','Total signed soft volume / rest volume')):
        axis.set(xlabel='Recorded physical time (s)',ylabel='Volume ratio',title=title);axis.axhline(1,color='grey',linewidth=.6);axis.grid(alpha=.25);axis.legend(fontsize=8)
    fig.suptitle('Recorded geometry diagnostics; the local minimum is not total object volume');fig.tight_layout();fig.savefig(args.output/'volume_curves.png',dpi=160);plt.close(fig)
    result={'status':'RECORDED_NATIVE_ASSET_SCIENTIFIC_PLOTS_WRITTEN','recording_replay_only':True,
        'inputs':[{'run_report':str(p),'run_sha256':digest(p),'trajectory_sha256':digest(p.with_suffix('.npz'))} for p in args.run_report],
        'requested_physical_times_s':times,'live_inference_frames':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'explicit_labels':args.label,
        'script_sha256':digest(Path(__file__)),'scope':'Plots of existing native recordings only. Primitive tessellation is visualization, not the analytic intersection test; no visual quality or live performance acceptance.'}
    (args.output/'plots.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

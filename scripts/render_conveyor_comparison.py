"""Offline same-camera pose rendering, explicitly separate from inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import warp as wp
import newton
import newton.viewer
from wp_vbd.official import make_example


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prescribed',action='store_true');args=parser.parse_args()
    directory=ROOT/'reports'/('shared_prescribed_v30' if args.prescribed else 'shared_contact_observables_v29')
    identifier='basic.example_basic_conveyor' if args.prescribed else 'basic.example_basic_conveyor_forces'
    reference_path=ROOT/('.local/prescribed_motion_v30/conveyor_authored.npz' if args.prescribed else '.local/contact_observables_v29/conveyor_forces_authored.npz')
    native_path=directory/('conveyor_120.npz' if args.prescribed else 'conveyor_forces_180.npz')
    stem='conveyor_same_camera_1p2s' if args.prescribed else 'conveyor_same_camera_2s'
    if (directory/(stem+'.json')).exists():raise FileExistsError('Preserve rendered comparison evidence')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    viewer=newton.viewer.ViewerGL(width=1920,height=1080,vsync=False)
    example,_,_=make_example(identifier,reference=False,viewer=viewer,preserve_defaults=True,host_scalar_compat=args.prescribed)
    def forbidden(*unused,**kwargs):raise AssertionError('No dynamics solver in offline pose rendering')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    with np.load(reference_path,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata']));steps=len(archive['x'])-1;seconds=steps*metadata['dt']
        q=archive['q'][-1];com=archive['body_com'];position=archive['x'][-1]-com-2*np.cross(q[:,:3],np.cross(q[:,:3],com)+q[:,3:]*com)
        reference=np.concatenate((position,q),-1).astype(np.float32)
    with np.load(native_path,allow_pickle=False) as archive:
        selected=np.flatnonzero(archive['physical_substep']==steps);assert len(selected)==1
        model=archive['body_pose'][selected[0]]
    frames=[]
    try:
        for name,pose in [('VBD authored reference',reference),('Shared model native inference',model)]:
            example.state_0.body_q.assign(pose);example.sim_time=seconds
            example.render();example.render();frames.append(viewer.get_frame(render_ui=False).numpy().copy())
    finally:viewer.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(16,5),constrained_layout=True)
    for ax,name,frame in zip(axes,[f"VBD authored budget ({metadata['teacher_iterations']})",'Shared model, K=4'],frames):ax.imshow(frame);ax.set_title(name+f' | {seconds:g} physical seconds');ax.axis('off')
    fig.savefig(directory/(stem+'.png'),dpi=180);plt.close(fig)
    result={'status':'OFFLINE_SAME_CAMERA_RENDERED','demo':identifier,'role':'Offline pose visualization only, not a model execution or live inference claim','physical_seconds':seconds,'original_asset_and_camera':True,'reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),'model_trajectory_sha256':hashlib.sha256(native_path.read_bytes()).hexdigest(),'full_vbd_calls_during_render':0,'teacher_reads_during_offline_render':1,'scope':'Native execution is documented by the separate per-demo native and live reports, with zero teacher reads. This offline comparison displays only their already recorded poses.'}
    (directory/(stem+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

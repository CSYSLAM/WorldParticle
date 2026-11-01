"""Offline same-camera pose rendering, explicitly separate from inference."""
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
    directory=ROOT/'reports/shared_contact_observables_v29'
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    viewer=newton.viewer.ViewerGL(width=1920,height=1080,vsync=False)
    example,_,_=make_example('basic.example_basic_conveyor_forces',reference=False,viewer=viewer,preserve_defaults=True)
    def forbidden(*unused,**kwargs):raise AssertionError('No dynamics solver in offline pose rendering')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    reference_path=ROOT/'.local/contact_observables_v29/conveyor_forces_authored.npz'
    with np.load(reference_path,allow_pickle=False) as archive:
        q=archive['q'][-1];com=archive['body_com'];position=archive['x'][-1]-com-2*np.cross(q[:,:3],np.cross(q[:,:3],com)+q[:,3:]*com)
        reference=np.concatenate((position,q),-1).astype(np.float32)
    with np.load(directory/'conveyor_forces_180.npz',allow_pickle=False) as archive:model=archive['body_pose'][240]
    frames=[]
    try:
        for name,pose in [('VBD authored reference',reference),('Shared model native inference',model)]:
            example.state_0.body_q.assign(pose);example.sim_time=2.
            example.render();example.render();frames.append(viewer.get_frame(render_ui=False).numpy().copy())
    finally:viewer.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(16,5),constrained_layout=True)
    for ax,name,frame in zip(axes,['VBD authored budget (10)','Shared model, K=4'],frames):ax.imshow(frame);ax.set_title(name+' | 2 physical seconds');ax.axis('off')
    fig.savefig(directory/'conveyor_same_camera_2s.png',dpi=180);plt.close(fig)
    result={'status':'OFFLINE_SAME_CAMERA_RENDERED','role':'Offline pose visualization only, not a model execution or live inference claim','physical_seconds':2.,'original_asset_and_camera':True,'reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),'model_trajectory_sha256':hashlib.sha256((directory/'conveyor_forces_180.npz').read_bytes()).hexdigest(),'full_vbd_calls_during_render':0,'teacher_reads_during_offline_render':1,'scope':'Actual live inference evidence remains in conveyor_forces_180.json and live_conveyor_120.json, both with zero teacher reads. This offline comparison displays the already recorded model/reference poses.'}
    (directory/'conveyor_same_camera_2s.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

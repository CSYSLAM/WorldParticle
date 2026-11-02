"""Offline original VBD control for a learned torque-free motion measurement."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=360)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    output=args.report.with_suffix('.npz')
    if args.report.exists() or output.exists():raise FileExistsError('Keep original reference measurements immutable')
    if args.frames<1:parser.error('Positive reference duration required')
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    viewer=newton.viewer.ViewerNull(num_frames=args.frames)
    demo='basic.example_basic_dzhanibekov'
    example,configurations,_=make_example(demo,reference=True,preserve_defaults=True,viewer=viewer)
    assert len(configurations)==1 and configurations[0][1]['iterations']==4
    original_step=example.solver.step;calls=[0]
    def counted(*values,**options):calls[0]+=1;return original_step(*values,**options)
    example.solver.step=counted
    poses=[];velocities=[]
    def record():poses.append(example.state_0.body_q.numpy().copy());velocities.append(example.state_0.body_qd.numpy().copy())
    record();begin=time.perf_counter();failure=None;frames=0;terminal='NOT_RUN'
    try:
        for frame in range(args.frames):example.step();frames+=1;record()
        example.test_final();terminal='PASS'
    except Exception as error:failure=repr(error);terminal='FAIL'
    finally:viewer.close()
    duration=time.perf_counter()-begin
    static={name:getattr(example.model,name).numpy() for name in ('body_mass','body_inertia','body_com','gravity')}
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,body_pose=np.stack(poses),body_velocity=np.stack(velocities),
                        physical_substep=np.arange(len(poses))*example.sim_substeps,**static,
                        metadata=np.asarray(json.dumps({'demo':demo,'dt':example.sim_dt,'purpose':'Offline full original VBD control only; never prediction correction'})))
    report={'status':'OFFLINE_VBD_REFERENCE_COMPLETE' if failure is None else 'OFFLINE_VBD_REFERENCE_FAILED',
            'demo':demo,'device':'cpu','frames':frames,'physical_seconds':frames*example.frame_dt,
            'dt':example.sim_dt,'seconds':duration,'test_final':terminal,'failure':failure,
            'full_vbd_reference_calls':calls[0],'solver_configuration':configurations[0][1],
            'newton_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip(),
            'trajectory_output':{'path':str(output.resolve()),'sha256':hashlib.sha256(output.read_bytes()).hexdigest()},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Standalone offline original VBD run at the same authored h,4 iterations and asset. No learned solver loaded or corrected. Used only to distinguish source numerical dissipation from learned runtime errors, not a converged/small-h teacher or speedup benchmark.'}
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    if failure:raise RuntimeError(failure)


if __name__=='__main__':main()

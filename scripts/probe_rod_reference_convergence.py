"""Offline fixed-asset convergence check; never a learned prediction fallback."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo',default='cable.example_cable_y_junction')
    p.add_argument('--iterations',type=int,nargs='+',default=[5,25,100]);p.add_argument('--frames',type=int,default=180)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import arrays
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    source=None;results=[];curves={};source_hashes=None
    for iterations in a.iterations:
        example,solvers,_=make_example(a.demo,reference=True,preserve_defaults=True,iterations=iterations)
        assert len(solvers)==1 and solvers[0][0].iterations==iterations
        static=arrays(example.model)
        if source is None:
            source=static
            source_hashes={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in static.items()}
        else:
            assert source.keys()==static.keys()
            assert all(np.array_equal(value,static[key]) for key,value in source.items()), 'The reference asset changed'
        first=example.state_0.body_q.numpy().copy();mobile=example.model.body_inv_mass.numpy()>0
        dz=[];begin=time.perf_counter()
        for _ in range(a.frames):
            example.step();pose=example.state_0.body_q.numpy();assert np.isfinite(pose).all()
            dz.append(float((pose[mobile,2]-first[mobile,2]).mean()))
        example.test_final();pose=example.state_0.body_q.numpy().copy()
        results.append({'actual_solver_iterations':iterations,'frames':a.frames,'physical_substeps':a.frames*example.sim_substeps,
                        'physical_seconds':a.frames*example.frame_dt,'source_final_check':'PASS',
                        'mean_final_origin_vertical_displacement_m':dz[-1],
                        'maximum_body_origin_displacement_m':float(np.linalg.norm(pose[:,:3]-first[:,:3],axis=-1).max()),
                        'seconds':time.perf_counter()-begin})
        curves[str(iterations)+'_mean_dz']=np.asarray(dz);curves[str(iterations)+'_final_pose']=pose
        print(json.dumps(results[-1]),flush=True)
    r={'status':'OFFLINE_CONVERGENCE_PROBE_COMPLETED','demo':a.demo,'results':results,'all_source_asset_arrays_bitexact':True,
       'source_asset_array_sha256':source_hashes,
       'new_optimizer_updates':0,'new_training_admissions':0,'teacher_calls':sum(x['physical_substeps'] for x in results),
       'learned_model_prediction_calls':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'scope':'Offline numerical iteration convergence at fixed physical timestep, unchanged assets/material/control and original collision cadence. Not a model fallback, selected training, temporal convergence or complete model acceptance.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.report.with_suffix('.npz'),**curves)
    a.report.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()

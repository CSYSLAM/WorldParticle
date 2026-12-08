"""Offline original-example rigid contact refinement; never inference data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo',default='vbd.example_vbd_rigid_rigid_contact');p.add_argument('--frames',type=int,default=300);p.add_argument('--budgets',type=int,nargs='+');p.add_argument('--output',type=Path,default=ROOT/'.local/rigid_contact_v21');p.add_argument('--report-dir',type=Path,default=ROOT/'reports/rigid_contact_integration_v21')
    p.add_argument('--authored',action='store_true',help='Keep the original asset, controller and solver iteration budget')
    p.add_argument('--friction',type=float,help='Set the shape friction coefficients for a material comparison')
    p.add_argument('--contact-stiffness',type=float,help='Set the shape contact stiffness coefficients')
    p.add_argument('--contact-damping',type=float,help='Set the shape contact damping coefficients')
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if args.authored and args.budgets:p.error('The authored solver budget cannot be overridden')
    if args.frames<1 or args.budgets and min(args.budgets)<1:p.error('Positive recording budgets required')
    parameters={'contact_stiffness':args.contact_stiffness,'contact_damping':args.contact_damping,'friction':args.friction}
    for name,value in parameters.items():
        if value is not None and (not math.isfinite(value) or value<0):
            p.error(f'{name.replace("_", " ")} must be finite and nonnegative')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    from wp_vbd.gpu_ownership import claim_cuda
    activate_newton_source()
    ownership=claim_cuda(args.device,ROOT)
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rigid_contact_scene import export_model
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    sha=newton_revision()
    assert sha=='25298aea1691e060c86f95e8d2b773c898c006d3'
    args.output.mkdir(parents=True,exist_ok=True);args.report_dir.mkdir(parents=True,exist_ok=True)
    identifier=args.demo;prefix='rigid_contact' if identifier=='vbd.example_vbd_rigid_rigid_contact' else identifier.split('.')[-1].removeprefix('example_')
    for requested in [None] if args.authored else (args.budgets or [128,256]):
        suffix='authored' if requested is None else str(requested)
        path=args.output/f'{prefix}_{suffix}.npz'
        report_path=args.report_dir/(f'teacher_{suffix}.json' if prefix=='rigid_contact' else f'{prefix}_teacher_{suffix}.json')
        if path.exists() or report_path.exists():raise FileExistsError('Preserve previous reference evidence: '+str(path))
        example,solvers,authored=make_example(identifier,reference=True,iterations=requested,preserve_defaults=args.authored)
        solver,configuration=solvers[0]
        for name,attribute in (('contact_stiffness','shape_material_ke'),
                               ('contact_damping','shape_material_kd'),('friction','shape_material_mu')):
            if parameters[name] is not None:
                material=getattr(example.model,attribute)
                material.assign(np.full_like(material.numpy(),parameters[name]))
        static,metadata=export_model(example.model,configuration,identifier,newton,example.sim_dt)
        metadata['applied_parameters']=parameters
        budget=configuration['iterations'] if requested is None else requested
        model=example.model;trajectory=[];forces=[];contacts=[]
        def snapshot(state):
            pose=state.body_q.numpy().astype(np.float64);velocity=state.body_qd.numpy().astype(np.float64)
            q=pose[:,3:];com=static['body_com'];rotated=com+2*np.cross(q[:,:3],np.cross(q[:,:3],com)+q[:,3:]*com)
            return {'x':pose[:,:3]+rotated,'q':q,'v':velocity[:,:3],'omega':velocity[:,3:]}
        trajectory.append(snapshot(example.state_0));original=solver.step
        def observe(state_in,state_out,control,collision,dt):
            forces.append(state_in.body_f.numpy().copy());contacts.append(int(collision.rigid_contact_count.numpy()[0]))
            original(state_in,state_out,control,collision,dt);trajectory.append(snapshot(state_out))
        solver.step=observe;begin=time.perf_counter();failure=None;frames=0;final='NOT_RUN'
        try:
            for frame in range(args.frames):
                example.step();frames+=1
                if frames%60==0:print(f'teacher {budget}: {frames}/{args.frames}',flush=True)
            try:example.test_final();final='PASS'
            except Exception as error:final='FAIL: '+str(error)
        except Exception as error:failure=repr(error)
        finally:example.viewer.close()
        values={key:np.stack([v[key] for v in trajectory]) for key in trajectory[0]}
        finite=all(np.isfinite(v).all() for v in values.values());metadata.update(teacher_iterations=budget,teacher_substeps=len(trajectory)-1,teacher_frames=frames,reference_final_check=final,newton_sha=sha,native_preserve_defaults=args.authored,reference_contract='Original stateless rigid-only compliant ALM; original collision, control and physical substep sequence; explicit budget override offline only.')
        np.savez_compressed(path,**static,**values,force=np.asarray(forces),source_contact_count=np.asarray(contacts),metadata=json.dumps(metadata))
        report={'status':'RAW_REFERENCE_READY' if finite and failure is None else 'FAIL','demo':identifier,'iterations':budget,'frames':frames,'substeps':len(trajectory)-1,'seconds':time.perf_counter()-begin,'failure':failure,'finite':finite,'terminal_check':final,'teacher_path':str(path),'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'training_admission':False,'newton_sha':sha,'original_arguments':authored,'collector_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        report_path.write_text(json.dumps(report,indent=2,default=str)+'\n');print(json.dumps(report,indent=2,default=str),flush=True)
        if report['status']=='FAIL':raise RuntimeError(failure)


if __name__=='__main__':main()

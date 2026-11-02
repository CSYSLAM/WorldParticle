"""Reproduce source commands and tracking errors from an independent rollout."""
import argparse
import functools
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def source_final_verdict(example):
    """Evaluate the native check, including workspace bounds and both tolerances."""
    try:
        example.test_final()
    except (ValueError, RuntimeError) as error:
        return 'FAIL: '+str(error)
    return 'PASS'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-report',type=Path,default=ROOT/'reports/contact_motion_v185/native_full960_cpu.json')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    run=json.loads(args.run_report.read_text());archive=args.run_report.with_suffix('.npz')
    if run['demo']!='cable.example_cable_cross_slide_table':
        raise ValueError('Tracking audit requires the original cable cross-slide table demo')
    with np.load(archive,allow_pickle=False) as data:
        steps=data['physical_substep'];poses=data['body_pose']
    assert np.array_equal(steps,np.arange(run['physical_substeps']+1)) and np.isfinite(poses).all()
    assert poses.ndim==3 and poses.shape[0]==len(steps) and poses.shape[-1]==7
    original=newton.solvers.SolverVBD.__init__;calls={'construct':0,'step':0}
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in rollout command audit')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in rollout command audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    example,solvers,_=make_example(run['demo'],reference=False,preserve_defaults=True)
    assert len(solvers)==1 and poses.shape[1]==example.model.body_count
    assert np.array_equal(poses[0],example.model.body_q.numpy())
    source=importlib.import_module('newton.examples.'+run['demo'])
    substeps=example.sim_substeps;frames=run['frames'];ids=example.kinematic_body_indices.numpy()
    assert frames>0 and run['physical_substeps']==frames*substeps
    complete_frames=int(round(source.TABLE_RECT_PERIOD/example.frame_dt))
    complete=frames>=complete_frames
    times=[];expected=[];actual=[];command_error=[]
    clock=np.float32(0.);dt=np.float32(example.sim_dt)
    for frame in range(frames):
        for unused in range(substeps):
            command_clock=clock;clock=np.float32(clock+dt)
        example.sim_time_wp.assign([command_clock])
        wp.launch(source.drive_input_pulleys,len(ids),[
            example.sim_time_wp,example.kinematic_body_indices,example.kinematic_body_base_xforms,
            example.input_drive_radius,example.input_pulley_angles,example.target_table_xy,
            example.state_0.body_q,example.state_1.body_q],device='cpu')
        target=example.target_table_xy.numpy().copy();sample=poses[(frame+1)*substeps]
        table=np.asarray([float(sample[example.table_body,axis])-example.table_origin_xy[axis] for axis in range(2)],np.float32)
        expected.append(target);actual.append(table);times.append((frame+1)*example.frame_dt)
        command_error.append(float(np.abs(sample[ids]-example.state_0.body_q.numpy()[ids]).max()))
        # Reuse the source's accumulation and final checks. A PASS, RMS-only
        # failure or workspace failure must not be parsed as a max-error failure.
        example.state_0.body_q.assign(sample)
        example.record_diagrams()
    expected=np.asarray(expected);actual=np.asarray(actual);times=np.asarray(times)
    error=np.linalg.norm(actual-expected,axis=1);worst=int(error.argmax())
    independent_rms=float(np.sqrt(np.mean(error.astype(np.float64)**2)))
    rms=float(np.sqrt(example.table_tracking_error_sq_sum/frames))
    assert float(error.max())==example.table_tracking_max_error
    # NumPy's pairwise reduction and the native sequential accumulation can
    # differ by FP64 roundoff; the final verdict uses the native accumulation.
    assert np.isclose(rms,independent_rms,rtol=2e-14,atol=0.)
    verdict=source_final_verdict(example)
    declared=run['original_test_final']
    recorded_final_checked=declared=='PASS' or declared.startswith('FAIL: ')
    if recorded_final_checked and verdict!=declared:
        raise ValueError('Recomputed native final verdict differs from the recorded run: '+repr((verdict,declared)))
    prefix='FULL_NATIVE' if complete else 'PARTIAL_NATIVE'
    outcome='PASS' if verdict=='PASS' else 'FAILURE'
    suffix='REPRODUCED_FROM_SOURCE_COMMAND_KERNEL' if recorded_final_checked else 'EVALUATED_FROM_SOURCE_COMMAND_KERNEL'
    assert not any(calls.values())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.report.parent.mkdir(parents=True,exist_ok=True);plot=args.report.with_suffix('.png')
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for axis,label in enumerate(('X','Y')):
        axes[axis].plot(times,expected[:,axis],label='Original commanded target',linewidth=1.5)
        axes[axis].plot(times,actual[:,axis],label='Shared648 independent inference',linewidth=1.2)
        axes[axis].set_ylabel(label+' [m]');axes[axis].grid(alpha=.25)
    axes[0].legend();axes[0].set_title(f'XY table: {frames} frames; native final {outcome.lower()}'+('' if complete else ' (partial period)'))
    axes[2].plot(times,error,label='Tracking error',color='tab:red')
    axes[2].axhline(source.TABLE_TRACKING_MAX_ERROR_TOLERANCE,linestyle='--',color='black',label='Original maximum-error tolerance')
    axes[2].set_ylabel('Error [m]');axes[2].set_xlabel('Physical time [s]');axes[2].grid(alpha=.25);axes[2].legend()
    fig.tight_layout();fig.savefig(plot,dpi=150);plt.close(fig)
    result={'status':f'{prefix}_TRACKING_{outcome}_{suffix}',
        'frames':frames,'table_body':example.table_body,'prescribed_pulley_bodies':ids.tolist(),
        'complete_command_period':complete,'required_frames_for_one_command_period':complete_frames,
        'source_test_final':verdict,'recorded_test_final':declared,'recorded_final_verdict_reproduced':recorded_final_checked,
        'original_tracking_tolerances_met':bool(error.max()<=source.TABLE_TRACKING_MAX_ERROR_TOLERANCE and rms<=source.TABLE_TRACKING_RMS_ERROR_TOLERANCE),
        'full_native_quality_pass':bool(complete and verdict=='PASS' and run['failure'] is None),
        'maximum_tracking_error_m':float(error.max()),'rms_tracking_error_m':rms,
        'worst_frame':worst+1,'worst_time_seconds':float(times[worst]),
        'worst_expected_xy_m':expected[worst].tolist(),'worst_actual_xy_m':actual[worst].tolist(),
        'maximum_prescribed_pulley_raw_pose_difference':max(command_error),
        'actual_xy_peak_to_peak_m':np.ptp(actual,axis=0).tolist(),'commanded_xy_peak_to_peak_m':np.ptp(expected,axis=0).tolist(),
        'original_maximum_tolerance_m':source.TABLE_TRACKING_MAX_ERROR_TOLERANCE,
        'original_rms_tolerance_m':source.TABLE_TRACKING_RMS_ERROR_TOLERANCE,
        'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'plot':str(plot),'source_command_clock':'Exact float32 increment each physical substep; compare the last command of each source frame.',
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.run_report,archive,Path(source.__file__),Path(__file__),plot)},
        'scope':'Actual accepted native rollout, original command/diagnostic code and original final check only; no teacher trajectory or solver replay. Partial periods are identified explicitly. A native final PASS does not certify realtime or all-demo quality.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()

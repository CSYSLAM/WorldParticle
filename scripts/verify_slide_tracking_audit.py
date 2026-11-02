"""Exercise audit verdicts using native final-check fixtures, without dynamics."""
import argparse
import functools
import hashlib
import json
from pathlib import Path

from audit_slide_tracking import ROOT, source_final_verdict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0}
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):
        calls['construct']+=1;raise AssertionError('No VBD constructor in audit fixtures')
    def forbidden_step(*unused,**kwargs):
        calls['step']+=1;raise AssertionError('No VBD step in audit fixtures')
    newton.solvers.SolverVBD.__init__=forbidden
    newton.solvers.SolverVBD.step=forbidden_step
    example,_,_=make_example('cable.example_cable_cross_slide_table',reference=False,preserve_defaults=True)
    from newton.examples.cable import example_cable_cross_slide_table as source
    initial=example.state_0.body_q.numpy().copy()
    checks=[]
    # Fixture statistics deliberately select each native branch. They are
    # not neural trajectories and must never count as quality/coverage evidence.
    maximum=source.TABLE_TRACKING_MAX_ERROR_TOLERANCE
    rms_limit=source.TABLE_TRACKING_RMS_ERROR_TOLERANCE
    fixtures=[('pass',0.,0.,False,'PASS'),
              ('maximum_error',1.1*maximum,rms_limit/2,False,'FAIL: XY table drifted too far'),
              ('rms_error',maximum*.9,rms_limit*1.1,False,'FAIL: XY table tracking error stayed too high'),
              ('workspace_bounds',0.,0.,True,'FAIL: ')]
    for label,peak,rms,outside,expected in fixtures:
        example._last_body_q=initial.copy()
        if outside:example._last_body_q[example.cable_bodies[0],0]=source.CABLE_XY_ABS_BOUND*2
        example.table_tracking_sample_count=960
        example.table_tracking_max_error=peak
        example.table_tracking_error_sq_sum=rms*rms*960
        verdict=source_final_verdict(example)
        assert verdict.startswith(expected),(label,verdict)
        if outside:assert 'XY displacement' in verdict
        checks.append({'fixture':label,'verdict':verdict})
    assert not any(calls.values())
    result={'status':'NATIVE_FINAL_CHECK_FIXTURE_BRANCHES_PASS','checks':checks,
            'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'audit_script_sha256':hashlib.sha256((ROOT/'scripts/audit_slide_tracking.py').read_bytes()).hexdigest(),
            'scope':'CPU native test_final branch fixtures only. No model, inference trajectory, collision, VBD dynamics or quality claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

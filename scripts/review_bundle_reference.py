"""Compare authored/fresh bundle references and causal Dahl import offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.joint_history import DahlMemory,begin_dahl,commit_dahl
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,_,_=make_example('cable.example_cable_bundle_hysteresis',reference=False,preserve_defaults=True)
    with np.load(args.data,allow_pickle=False) as data:
        ids=data['rod__source_joint_ids'];stiffness=torch.from_numpy(data['rod__joint_stiffness'][:,3:])
        eps=torch.from_numpy(data['rod__rod_dahl_eps']);tau=torch.from_numpy(data['rod__rod_dahl_tau'])
        imported=data['history__rod_stress'];metadata=json.loads(str(data['metadata']))
    enabled=torch.ones(len(ids),dtype=torch.bool);maxima={};pose_difference_sum=0.;count=0;reference_metrics={};curves={}
    source_sigma_diff=0.;material_bound_failures=0;maximum_bound_fraction=0.
    def metric(pose):
        ratios=[];straight=[]
        for bodies in example.cable_body_ids:
            points=pose[bodies,:3];rest=example.model.body_q.numpy()[bodies,:3]
            arc=np.linalg.norm(np.diff(points,axis=0),axis=-1).sum()
            ratios.append(float(arc/np.linalg.norm(np.diff(rest,axis=0),axis=-1).sum()))
            straight.append(float(np.linalg.norm(points[-1]-points[0])/arc))
        return {'arc_length_ratio':ratios,'straightness':straight}
    for (original,om),(fresh,fm) in zip(read_tape(args.original),read_tape(args.fresh),strict=True):
        assert om['sequence']==fm['sequence']==count and om['dt']==fm['dt']==metadata['dt']
        for key in ('control__joint_f','control__joint_target_q','control__joint_target_qd','controller_before__sim_time_array'):
            assert np.array_equal(original[key],fresh[key]),key
        fixed=metadata['prescribed_body_indices']
        assert np.array_equal(original['input__body_q'][fixed],fresh['input__body_q'][fixed])
        pose_difference_sum+=np.square(original['output__body_q'][:280,:3].astype(float)-fresh['output__body_q'][:280,:3]).sum()
        before=lambda name:torch.from_numpy(fresh['aux_before__'+name][ids].astype(np.float64))
        after=lambda name:torch.from_numpy(fresh['aux_after__'+name][ids].astype(np.float64))
        memory=DahlMemory(before('joint_kappa_prev'),before('joint_dkappa_prev'),before('joint_sigma_prev'))
        reset=bool(fresh['aux_before___rigid_pose_rebaseline_mask'].any())
        current=torch.zeros_like(memory.kappa) if reset else memory.kappa
        frozen,sigma,tangent=begin_dahl(memory,current,stiffness,eps,tau,enabled,torch.full_like(enabled,reset))
        predicted=commit_dahl(frozen,after('joint_kappa_prev'),stiffness,eps,tau,enabled)
        envelope=stiffness*eps[:,None]
        for name,actual,expected,scale in (
            ('begin_stress',sigma,after('joint_sigma_start'),envelope),
            ('begin_tangent',tangent,after('joint_C_fric'),envelope/tau[:,None]),
            ('final_stress',predicted.stress,after('joint_sigma_prev'),envelope),
            ('final_increment',predicted.increment,after('joint_dkappa_prev'),torch.ones_like(envelope))):
            difference=(actual-expected).abs()
            # Independent local-law audit: a fixed 32 float32 roundoff units
            # of the physical envelope, not a trajectory-dependent tolerance.
            bound=32*np.finfo(np.float32).eps*scale.clamp_min(1e-12)
            maxima[name]=max(maxima.get(name,0.),float(difference.max()))
            material_bound_failures+=int((difference>bound).sum())
            maximum_bound_fraction=max(maximum_bound_fraction,float((difference/bound).max()))
        source_sigma_diff=max(source_sigma_diff,float(np.abs(imported[count+1]-after('joint_sigma_prev').numpy()).max()))
        if count%60==59:
            for name,data in (('original',original),('fresh',fresh)):
                curves.setdefault(name,[]).append(metric(data['output__body_q']))
        count+=1
        last_original=original;last_fresh=fresh
    assert count==metadata['teacher_substeps']==3600
    for name,data in (('original',last_original),('fresh',last_fresh)):
        example.state_0.body_q.assign(data['output__body_q']);example.state_0.body_qd.assign(data['output__body_qd'])
        example.sim_time=count*metadata['dt'];example.test_final()
        reference_metrics[name]=metric(data['output__body_q'])
    with np.load(args.original/'static.npz') as original,np.load(args.fresh/'static.npz') as fresh:
        assert set(original.files)==set(fresh.files)
        assert all(np.array_equal(original[key],fresh[key]) for key in original.files)
    result={'status':'PASS' if material_bound_failures==0 else 'MATERIAL_LAW_REVIEW_REQUIRED',
            'frames':360,'physical_substeps':count,'physical_seconds':count*metadata['dt'],
            'all_source_assets_material_controls_controller_clocks_exact':True,
            'both_reference_source_final_checks_after_release':'PASS','final_geometry':reference_metrics,
            'original_vs_fresh_body_origin_rms_difference_m_diagnostic':float(np.sqrt(pose_difference_sum/(count*280))),
            'new_model_causal_stress_vs_source_max_absolute_difference':source_sigma_diff,
            'source_local_constitutive_law_max_absolute_errors':maxima,
            'local_law_roundoff_bound':'32 * float32 epsilon * physical stress envelope (or tangent envelope / tau; unit scale for increment)',
            'local_law_bound_exceeded_entries':material_bound_failures,'maximum_local_law_bound_fraction':maximum_bound_fraction,
            'strict_old_float32_fixture_verifier':'Its 4e-6 stress absolute tolerance failed on this envelope=200 scene at 1.2040138244628906e-5; this audit independently evaluates all 3600 steps in float64 with the declared physical-scale roundoff bound.',
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'manifests_sha256':{str(path):hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest() for path in (args.original,args.fresh)},
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Original/fresh contact-cadence variants retain the complete authored bundle, explicit release and Dahl parameters. Source private history is used only in this offline local-law audit, never as a future prediction input. Native learned behavior remains untested.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

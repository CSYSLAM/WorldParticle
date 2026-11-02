"""Check the common motion-ray bound against the actual self-contact oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_motion_step import proposal_scale
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_solver import move
    from wp_vbd.self_contact_query import SelfContactSnapshot
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    torch.set_num_threads(1);torch.manual_seed(193)
    n=9;budget=.8;dtype=torch.float64
    mobile=torch.ones(n,dtype=torch.bool);mobile[-2:]=False
    dof=torch.zeros(n,6,dtype=torch.bool);dof[:,:3]=mobile[:,None]
    scene=SimpleNamespace(n=n,movable=mobile,dof=dof,body_radius=torch.zeros(n,dtype=dtype))
    oracle=object.__new__(SelfContactCollisionOracle)
    oracle.scene=scene;oracle.motion_budget=budget;oracle.self_query=SimpleNamespace(particle_count=n)
    scene.geometry_oracle=oracle
    reference=torch.randn(n,3,dtype=dtype)
    # Geometry rows are deliberately empty here: test the original query-ball
    # guard, including the different reference used for moving boundary pins.
    snapshot=SelfContactSnapshot(None,reference,(),(),(),budget,2*budget)
    oracle.self_snapshot=snapshot
    q=torch.zeros(1,n,4,dtype=dtype);q[...,3]=1.
    history={'pin_x_prev':reference[~mobile][None].clone()}
    records=[]
    for pin_fraction in (0.,.9,1.01):
        x=reference[None].clone();x[:,~mobile,1]+=budget*pin_fraction
        start=State(x,q,torch.zeros_like(x),torch.zeros_like(x),history)
        for used_fraction in (0.,.5,.99,.999999,1.01):
            direction=torch.randn(1,n,6,dtype=dtype)*dof
            direction=direction/(direction[...,:3].norm(dim=-1,keepdim=True).clamp_min(1e-30))
            current=move(scene,start,direction*budget*used_fraction,torch.ones(1,n,dtype=dtype))
            proposal=torch.randn_like(direction)*4
            cap,valid,detail=proposal_scale(scene,start,current,proposal)
            if pin_fraction>1 or used_fraction>1:
                assert not valid.any() and torch.count_nonzero(cap)==0
                records.append({'pin_fraction':pin_fraction,'used_fraction':used_fraction,'invalid_original_domain_rejected':True})
                continue
            assert valid.all() and 0<float(cap)<=1 and not cap.requires_grad,detail
            for alpha in sorted({.0625,.125,.25,.5,1.,*torch.linspace(0,1,33).tolist()}):
                trial=move(scene,current,proposal,alpha*cap[:,None])
                ok,_=oracle.motion(start,trial)
                assert ok.all() and snapshot.path_feasible(trial.x[0])
                assert torch.equal(trial.x[:,~mobile],start.x[:,~mobile])
            assert torch.equal(snapshot.reference,reference) and oracle.motion_budget==budget
            assert start.history is history and torch.equal(history['pin_x_prev'],reference[~mobile][None])
            records.append({'pin_fraction':pin_fraction,'used_fraction':used_fraction,'scale':float(cap),
                            'original_oracle_and_snapshot_envelopes_preserved':True})
    result={'status':'SELF_ORACLE_REMAINING_MOTION_BOUND_CPU_PASS','cases':records,
        'actual_oracle_class':'wp_vbd.self_contact_runtime.SelfContactCollisionOracle',
        'actual_snapshot_class':'wp_vbd.self_contact_query.SelfContactSnapshot',
        'all_five_original_alphas_and_intermediate_ray_points_checked':True,
        'moving_pin_reference_and_prescribed_dof_preserved':True,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()
                         for name in ('contact_motion_step.py','self_contact_runtime.py','self_contact_query.py')},
        'scope':'Actual self-oracle/query-envelope checks on particle rays, with empty primitive rows. Does not validate self primitive paths, full rollers inference/backward, quality or realtime.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'cases':len(records)}))


if __name__=='__main__':main()

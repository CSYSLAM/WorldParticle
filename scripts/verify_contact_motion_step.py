"""Verify remaining-envelope proposal bounds using the actual rigid oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_runtime import CollisionOracle
    from wp_vbd.rigid_contact_solver import move
    from wp_vbd.contact_motion_step import proposal_scale
    torch.set_num_threads(1);torch.manual_seed(184)
    n=9;b=2;dtype=torch.float64;budget=.1
    mobile=torch.ones(n,dtype=torch.bool);mobile[-1]=False
    radii=torch.tensor([0.,.02,.3]*3,dtype=dtype)
    dof=torch.cat((torch.ones(n,3,dtype=torch.bool),(radii>0)[:,None].expand(-1,3)),1)&mobile[:,None]
    scene=SimpleNamespace(n=n,movable=mobile,dof=dof,body_radius=radii)
    oracle=object.__new__(CollisionOracle);oracle.scene=scene;oracle.motion_budget=budget;scene.geometry_oracle=oracle
    x=torch.randn(b,n,3,dtype=dtype);q=so3.exp(.3*torch.randn_like(x))
    history={'sentinel':torch.tensor([184.])}
    start=State(x,q,torch.randn_like(x),torch.randn_like(x),history)
    values=[z.clone() for z in (start.x,start.q,start.v,start.omega)]
    records=[]
    for fraction in (0.,.5,.95,.999999,1.01):
        delta=torch.randn(b,n,6,dtype=dtype)*dof
        speed=delta[...,:3].norm(dim=-1)+radii*delta[...,3:].norm(dim=-1)
        delta=delta*(fraction*budget/speed.clamp_min(1e-30))[...,None]
        current=move(scene,start,delta,torch.ones(b,n,dtype=dtype))
        for magnitude in (0.,.001,1.,8.):
            update=magnitude*torch.randn_like(delta)*dof
            cap,valid,detail=proposal_scale(scene,start,current,update)
            assert not cap.requires_grad and torch.isfinite(cap).all() and bool(((cap>=0)&(cap<=1)).all())
            if fraction>1:
                assert not valid.any() and torch.count_nonzero(cap)==0
                records.append({'fraction':fraction,'proposal_magnitude':magnitude,'invalid_current_rejected':True});continue
            assert bool(valid.all()),detail
            maximum=0.
            # Samples include all five actual line-search alphas and finer
            # points along the bounded Exp/affine path, including long arcs.
            for alpha in sorted({0.,.0625,.125,.25,.5,1.,*torch.linspace(0,1,33).tolist()}):
                trial=move(scene,current,update,cap[:,None].expand(-1,n)*alpha)
                ok,travel=oracle.motion(start,trial)
                assert bool(ok.all()),(fraction,magnitude,alpha,detail,travel)
                maximum=max(maximum,float(travel[:,mobile].max()))
            assert all(torch.equal(a,getattr(start,k)) for a,k in zip(values,('x','q','v','omega')))
            assert start.history is history and torch.equal(history['sentinel'],torch.tensor([184.]))
            records.append({'fraction':fraction,'proposal_magnitude':magnitude,'scale':cap.tolist(),
                            'maximum_sampled_surface_travel':maximum,'unchanged_budget':budget})
    # The coefficient is intentionally frozen, as with trust radii and
    # discrete line-search choices, while the scaled proposal keeps its VJP.
    update=torch.randn(b,n,6,dtype=dtype,requires_grad=True)
    cap,valid,_=proposal_scale(scene,start,start,update)
    (update*cap[:,None,None]).sum().backward()
    assert torch.equal(update.grad,cap[:,None,None].expand_as(update)) and valid.all()
    bad=torch.zeros_like(update);bad[0,0,0]=float('nan')
    cap,valid,_=proposal_scale(scene,start,start,bad)
    assert not valid[0] and cap[0]==0 and valid[1]
    rejected=0
    for safety in (0.,1.,float('nan')):
        try:proposal_scale(scene,start,start,torch.zeros_like(update),safety=safety)
        except ValueError:rejected+=1
    assert rejected==3
    out={'status':'CONTACT_REMAINING_MOTION_RAY_BOUND_CPU_PASS','cases':records,
        'actual_oracle_class':'wp_vbd.rigid_contact_runtime.CollisionOracle','physical_budget_unchanged':budget,
        'all_original_line_search_scales_and_intermediate_path_samples_checked':True,'frozen_scale_vjp_preserved':True,
        'invalid_current_and_nonfinite_update_rejected':True,'invalid_safety_rejections':rejected,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('contact_motion_step.py','rigid_contact_solver.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Translation-plus-radius/geodesic collision envelope on unprojected affine/Exp rays; original guards still decide acceptance. No native task, full-model backward, CUDA, quality or realtime certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

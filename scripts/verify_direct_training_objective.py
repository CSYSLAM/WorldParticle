"""Exercise v35 seed-regression and teacher-contact losses on actual assets."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.augmentation_data import load_reference
    from wp_vbd.mixed_experiment import select
    from wp_vbd.data import State
    from wp_vbd.direct_objective import DirectObjective
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    rows=json.loads(a.collection.read_text())['scenes'];results=[]
    for family in ('rigid_soft','soft_cloth','joint'):
        row=next(r for r in rows if r['family']==family and r['split']=='training')
        scene,states=load_reference(row['path'],wp,newton,'cpu')
        target=select(states,slice(-1,None)).detach()
        scene.candidates=scene.geometry_oracle.query(target)
        base=DirectObjective(scene)
        objective=DirectObjective(scene,anti_degradation_weight=1.,contact_retention_weight=1.,state_regret_weight=1.)
        seed={'x':target.x,'q':target.q,'v':target.v,'omega':target.omega}
        reference=objective.proposal_supervision(target,target,seed)
        assert abs(float(reference))<1e-10,float(reference)
        points=target.x.clone();points[...,2]+=scene.movable[None]*.001;points.requires_grad_()
        moved=State(points,target.q,target.v,target.omega)
        loss=objective.proposal_supervision(moved,target,seed)
        old=base.proposal_supervision(moved,target)
        assert float(loss)>float(old)
        contact=objective.contact_retention(moved,target)
        if float(contact)>0:
            gradient=torch.autograd.grad(contact,points,retain_graph=True)[0]
            assert torch.isfinite(gradient).all() and float(gradient.norm())>0
        loss.backward();assert torch.isfinite(points.grad).all() and float(points.grad.norm())>0
        velocity=(target.v+.02*scene.movable[None,:,None]).detach().requires_grad_()
        changed=State(target.x,target.q,velocity,target.omega)
        regret=objective.state_regret(changed,target,seed)
        velocity_gradient=torch.autograd.grad(regret,velocity)[0]
        assert float(regret)>0 and torch.isfinite(velocity_gradient).all() and float(velocity_gradient.norm())>0
        results.append(dict(family=family,teacher_self_error=float(reference),teacher_self_error_tolerance=1e-10,
            seed_regression_penalty_positive=True,contact_retention_loss=float(contact.detach()),
            finite_position_gradient=True,endpoint_velocity_regret_has_gradient=True))
    assert any(r['contact_retention_loss']>0 for r in results),'An active physical contact fixture is required'
    report=dict(status='PASS',device='cpu',cases=results,scope='Actual saved assets, teacher-active contacts and differentiable loss contracts; no training or full-task claim')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

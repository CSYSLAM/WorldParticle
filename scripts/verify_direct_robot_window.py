"""Real causal robot-cloth rollout/backward with v35 retention supervision."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hops',type=int,default=8)
    p.add_argument('--segments',type=int,default=1)
    p.add_argument('--global-gain-limit',type=float,default=2.)
    p.add_argument('--contact-slip-weight',type=float,default=0.)
    a=p.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.multirate_data import load_reference,advance
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.mixed_experiment import select
    from wp_vbd.direct_objective import DirectObjective
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    cfg={**saved['model_config'],'direct_excitation_gated_basis':True,'direct_seed_preconditioned':True,
         'direct_global_gain_limit':a.global_gain_limit}
    model=MixedSolver(cfg).train();model.load_state_dict(saved['model'],strict=True)
    for name,param in model.named_parameters():param.requires_grad_(name.startswith(('direct_response.','protected_response.hierarchy.')))
    row=next(r for r in json.loads(a.replay_manifest.read_text())['scenes'] if r['loader']=='robot_cloth')
    scene,states=load_reference(row,wp,newton,'cpu')
    dt=row['reference_dt'];stride=4;start=min(round(1.5/dt),len(states['x'])-(a.hops*a.segments+1)*stride)
    begin=max(0,start-8*stride);current=select(states,slice(begin,begin+1))
    with torch.no_grad():
        for index in range(begin,start,stride):
            actions=inputs_for_span(states,index,stride,durations=[dt]*stride)
            current,info=advance(model,row,scene,current,actions,dt*stride,wp)
            assert bool(info['accepted'].all()),'History burn-in rejected'
    objective=DirectObjective(scene,anti_degradation_weight=1.,contact_retention_weight=1.,state_regret_weight=1.,contact_slip_weight=a.contact_slip_weight)
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=1e-7)
    contact=[];segments=[]
    for segment in range(a.segments):
        current=current.detach();optimizer.zero_grad(set_to_none=True);losses=[]
        for hop in range(a.hops):
            index=start+(segment*a.hops+hop)*stride;actions=inputs_for_span(states,index,stride,durations=[dt]*stride)
            current,info=advance(model,row,scene,current,actions,dt*stride,wp)
            assert bool(info['accepted'].all()),('Student rollout rejected',hop)
            target=select(states,slice(index+stride,index+stride+1))
            value,terms,_=objective(current,target,info)
            value=value+.25*objective.proposal_supervision(info['direct_proposal'],target,info['direct_seed_pose'])
            losses.append(value);contact.append(float(terms['contact_retention'].detach()))
        loss=sum(losses)/len(losses);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if a.segments>1:optimizer.step()
        segments.append(dict(segment=segment,start=start+segment*a.hops*stride,loss=float(loss.detach())))
    probes={name:float(param.grad.norm()) for name,param in model.named_parameters() if name in
            ('direct_response.local.1.weight','direct_response.velocity.1.weight','protected_response.hierarchy.encoder.0.query.weight') and param.grad is not None}
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(value>0 for value in probes.values()) and len(probes)==3,probes
    report=dict(status='PASS',device='cpu',hops=a.hops,history_burnin_steps=(start-begin)//stride,
        dt=dt*stride,mean_loss=float(loss.detach()),contact_losses=contact,gradient_norms=probes,
        optimizer_updates=a.segments if a.segments>1 else 0,segments=segments,
        scope='Real held-grasp windows with carried student state/history across truncated backward and optional optimizer boundaries; not an entire task')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

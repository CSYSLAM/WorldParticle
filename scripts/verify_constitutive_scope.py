"""Nonzero-head legacy isolation and active-contact gradient checks (CPU)."""
from dataclasses import fields,replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs
from verify_rigid_contact_integration import fixture


def main():
    torch.set_num_threads(1)
    parent=torch.load(ROOT/'checkpoints/shared_hierarchy_v20/shared_strict.pt',map_location='cpu',weights_only=True)
    candidate=ROOT/'checkpoints/shared_constitutive_v21/architecture_probe.pt';stored=torch.load(candidate,map_location='cpu',weights_only=True)
    old=MixedSolver(parent['config']['model']).eval();old.load_state_dict(parent['model'])
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model']);head=model.protected_response.coarse_response
    assert head.scope=='active_contact'
    with torch.no_grad():head.readout.weight.fill_(.1);head.readout.bias.fill_(2.)
    results=[];negative_control=0.
    for name in ('.local/coupling_v3/data/mixed_08.npz','.local/refined_analytic_v16/analytic_cpu256_full.npz'):
        scene,states=load_sample(ROOT/name,'cpu');assert bool((scene.layout.relation_kind<=6).all())
        state=controlled_start(scene,select(states,slice(60,61)),states,60);inputs=external_inputs(states,slice(60,61))
        with torch.no_grad():
            baseline,_=old(scene,state,scene.metadata['dt'],**inputs)
            result,diagnostic=model(scene,state,scene.metadata['dt'],**inputs)
            assert bool(diagnostic['accepted'].all())
            for key in ('x','q','v','omega'):assert torch.equal(getattr(baseline,key),getattr(result,key))
            if baseline.history is not None:assert all(torch.equal(baseline.history[k],result.history[k]) for k in baseline.history)
            if not negative_control:
                head.scope='all';broad,_=model(scene,state,scene.metadata['dt'],**inputs);head.scope='active_contact'
                negative_control=max(float((getattr(broad,k)-getattr(baseline,k)).abs().max()) for k in ('x','q','v','omega'))
        results.append({'dataset':name,'nonzero_head_legacy_state_and_history_bitexact':True})
    assert negative_control>0,'The check must detect the rejected broad-scope behavior'
    scene,start,c=fixture();subset={f.name:getattr(c,f.name)[1:] for f in fields(c) if torch.is_tensor(getattr(c,f.name))};c=replace(c,**subset,source_count=2,capacity=2)
    scene.candidates=c
    scene.geometry_oracle=SimpleNamespace(motion=lambda a,b:(torch.ones(len(a.x),dtype=torch.bool),torch.zeros_like(a.x[...,0])))
    with torch.no_grad():head.readout.weight.zero_();head.readout.bias.zero_()
    model.zero_grad(set_to_none=True);result,diagnostic=model(scene,start,1/300)
    assert bool(diagnostic['accepted'].all())
    (result.x.square().sum()+result.omega.square().sum()/300**2).backward()
    norm=sum(float(p.grad.double().square().sum()) for p in head.parameters())**.5
    assert norm>0 and all(bool(torch.isfinite(p.grad).all()) for p in head.parameters())
    report={'status':'PASS','results':results,'broad_scope_negative_control_max_state_difference':negative_control,'active_single_body_contact_head_gradient_norm':norm,'checkpoint_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'scope':'Legacy isolation for arbitrary nonzero head weights on actual mixed and rod fixtures; active contact uses the same shared head. No new training admission or full-task guarantee.'}
    target=ROOT/'reports/shared_constitutive_v21/nonzero_scope_verification.json';target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

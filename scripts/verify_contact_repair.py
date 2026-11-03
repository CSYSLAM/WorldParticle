"""Check finite-overlap repair on saved failed geometry and continuous rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    from wp_vbd.self_contact_geometry import edge_edge
    from wp_vbd.self_contact_repair import repair_positions,bounded_path
    from wp_vbd.self_contact_rows import SelfPointContacts,begin,rows
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    torch.set_num_threads(1)
    source=ROOT/'reports/cloth_twist_preview_v290/boundary_replay.pt'
    saved=torch.load(source,map_location='cpu',weights_only=True)[1]
    reference=saved['reference'].flatten(0,1);proposal=saved['candidate'].flatten(0,1).requires_grad_()
    owners=torch.arange(len(reference)).reshape(-1,4)
    geometry=edge_edge(reference[owners])
    rest=np.load(ROOT/'reports/cloth_twist_preview_v289/full_gpu/static.npz')
    rest_positions=torch.as_tensor(rest['rest'],dtype=torch.float64)[saved['owners']].flatten(0,1)
    movable=~torch.isin(saved['owners'].flatten()%12,torch.tensor([0,11]))
    snapshot=SimpleNamespace(reference=reference,owners=(owners,),geometry=(geometry,),motion_budget=.02)
    repaired,auxiliary,detail=repair_positions(snapshot,proposal,torch.ones(len(reference),dtype=torch.float64),movable,
        rest_positions=rest_positions,length=1.)
    assert detail['maximum_oriented_overlap_after_m']<detail['maximum_oriented_overlap_before_m']
    assert detail['remaining_excess_constraints']==0 and bool(bounded_path(snapshot,repaired,rest_positions,1.))
    assert torch.equal(repaired[~movable],proposal[~movable])
    auxiliary.backward();assert bool(torch.isfinite(proposal.grad).all()) and float(proposal.grad.norm())>0
    # The same signed feature row accepts a small finite overlap only when
    # explicitly configured. Exceeding its tolerance remains invalid.
    old=reference[:4].clone();feature=edge_edge(old[None]);normal=feature.normal
    ports=PointPorts(torch.arange(4)[None],feature.weights,torch.zeros(1,2,dtype=torch.bool),
        old.new_zeros(1,2,3),torch.zeros(4,dtype=torch.bool))
    contacts=SelfPointContacts(ports,normal,old.new_tensor([.02]),torch.tensor([10]))
    q=old.new_zeros(1,4,4);q[...,3]=1.;zero=old.new_zeros(1,4,3)
    past=State(old[None],q,zero,zero);context=begin(contacts,past,old.new_zeros(4,3),1/600,
        old.new_tensor([70.]),old.new_zeros(1),old.new_zeros(1),.02)
    shifted=old.clone();shifted[2:]-=(feature.distance[0]+.00025)*normal[0]
    state=State(shifted[None],q,zero,zero)
    assert not bool(rows(contacts,state,old.new_zeros(4,3),context)['valid'].all())
    context.allowed_overlap=old.new_tensor([.0005])
    assert bool(rows(contacts,state,old.new_zeros(4,3),context)['valid'].all())
    shifted[2:]-=.0005*normal[0]
    assert not bool(rows(contacts,state,old.new_zeros(4,3),context)['valid'].all())
    result={'status':'CONTACT_REPAIR_LOCAL_CPU_PASS','actual_saved_geometry_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'repair':detail,'repair_target_nonzero_finite_gradient':True,'prescribed_positions_unchanged':True,
        'small_signed_overlap_accepted_only_with_explicit_tolerance':True,'large_signed_overlap_rejected':True,
        'training_input_perturbations':False,'new_optimizer_updates':0,
        'scope':'Four saved failed feature rows in isolation and signed constitutive-row tolerance checks. Complete-scene CUDA admission, training convergence and visual quality remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Physical owner reactions and restarted coupling interval verification."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd import math3d as so3
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.coupled_history import CoupledStepTransaction
    from wp_vbd.data import State
    from wp_vbd.physical_loads import PhysicalLoadPacket,owner_loads,packets_from_rows,proxy_feedback
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd import surface_contact_rows as law
    torch.set_num_threads(1);torch.manual_seed(99)
    f=lambda value:torch.tensor(value,dtype=torch.float64)
    owners=torch.tensor([[0,1,2,-1],[0,1,1,-1]])
    weights=f([[[1,0,0,0],[0,.4,.6,0]],[[1,0,0,0],[0,.25,.75,0]]])
    ports=PointPorts(owners,weights,torch.tensor([[True,False]]*2),
        f([[[.04,.01,.03],[0,0,0]]]*2),torch.tensor([True,False,False,True]))
    x=f([[[0,0,.04],[.05,0,.1],[.1,.02,.1],[0,0,0]]])
    q=so3.exp(f([[[.1,-.2,.3],[0,0,0],[0,0,0],[0,0,0]]]))
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x))
    com=f([[.01,-.02,.03],[0,0,0],[0,0,0],[0,0,0]])
    point,jac=ports.geometry(state,com)
    delta=point[0,:,1]-point[0,:,0];normal=delta/delta.norm(dim=-1,keepdim=True)
    surface=SoftSurfacePorts(ports,torch.arange(2),torch.zeros(2,dtype=torch.long),
        owners[:,1:],torch.tensor([2,2]),torch.full((2,),-1,dtype=torch.long),normal,
        f([.2,.2]),f([0,0]),f([[0,0,0],[0,0,0]]))
    inverse=torch.eye(6,dtype=torch.float64)[None,None].repeat(1,4,1,1)
    inverse[:,0]=0;inverse[:,3]=0;inverse[:,1:3,3:,3:]=0
    material=law.SurfaceMaterial(f([100,200]),f([0,0]),f([0,0]))
    context=law.begin(surface,state,com,inverse,.01,material,.001)
    rows=law.rows(surface,state,com,context)
    scene=SimpleNamespace(n=4)
    contacts=SimpleNamespace(rigid=SimpleNamespace(owners=torch.empty(0,2,dtype=torch.long)),soft=surface)
    evaluated={'rigid_rows':{},'soft_rows':rows}
    packets=packets_from_rows(scene,contacts,evaluated,x)
    packet=packets[1];loads=owner_loads(packet)
    assert torch.equal(loads,-rows['residual'])
    assert loads[0,0].norm()>0 and not bool((inverse[:,0]@loads[:,0,:,None]).any())
    lever=point[:,:,0]-x[:,:1]
    assert torch.allclose(loads[:,0,3:],torch.linalg.cross(lever,rows['force'][:,:,0]).sum(1),atol=1e-12,rtol=1e-12)
    assert loads[:,:,:3].sum(1).abs().max()<1e-12
    moment=(torch.linalg.cross(x,loads[:,:,:3])+loads[:,:,3:]).sum(1)
    assert moment.abs().max()<1e-12
    # Independent finite difference of the material potential, including
    # nonzero body COM, a held proxy and repeated real particle ownership.
    direction=torch.randn(1,4,6,dtype=torch.float64);direction[:,1:,3:]=0
    def energy(alpha):
        moved=State(x+alpha*direction[:,:,:3],so3.multiply(so3.exp(alpha*direction[:,:,3:]),q),state.v,state.omega)
        return law.merit(surface,moved,com,context,rows).sum()
    eps=1e-6
    derivative=(energy(eps)-energy(-eps))/(2*eps)
    work_error=float((derivative+(loads*direction).sum()).abs())
    assert work_error<1e-7
    mapping=torch.tensor([0,-1,-1,-1]);owned=torch.tensor([False,True,True,False]);accepted=torch.tensor([True])
    feedback=proxy_feedback(packets,mapping,owned,1,accepted=accepted)
    assert torch.equal(feedback[:,0],loads[:,0])
    assert packets[0].wrench.shape==(1,0,2,6)
    # Contact slots are read before DOF masking and preserve snapshot storage.
    saved=packet.wrench.clone();rows['force'].zero_();assert torch.equal(packet.wrench,saved)
    pair_owners=torch.tensor([[0,1],[0,2],[0,3]])
    wrench=torch.zeros(1,3,2,6,dtype=torch.float64)
    wrench[0,:,0,0]=f([3,5,7]);wrench[:,:,1]=-wrench[:,:,0]
    rigid=PhysicalLoadPacket('rigid_contact',4,pair_owners,pair_owners>=0,wrench,torch.ones(1,3,dtype=torch.bool))
    proxy_map=torch.tensor([1,-1,0,-1]);responding=torch.tensor([False,True,False,False])
    only=proxy_feedback((rigid,),proxy_map,responding,2,accepted=accepted)
    assert only[0,1,0]==3 and not bool(only[0,0].any())
    joint=PhysicalLoadPacket('joint',4,pair_owners,pair_owners>=0,wrench,rigid.valid)
    assert torch.equal(proxy_feedback((rigid,joint),proxy_map,responding,2,accepted=accepted),only)
    assert torch.equal(proxy_feedback((rigid,joint),proxy_map,responding,2,accepted=accepted,families={'rigid_contact','joint'}),2*only)
    # Check finite-joint/rod residual sign, and split mixed rigid/particle rows.
    scene.joint_spec=SimpleNamespace(owners=pair_owners);scene.rod=SimpleNamespace(joints=pair_owners)
    direct={'force':wrench[:,:,:,:3],'torque':wrench[:,:,:,3:],'valid':rigid.valid,
        'joint_rows':{'pair_residual':-wrench,'valid':rigid.valid},
        'rod_rows':{'residual':-wrench,'in_domain':rigid.valid}}
    mixed=SimpleNamespace(owners=pair_owners,source_kind=torch.tensor([0,1,1]))
    split=packets_from_rows(scene,mixed,direct,x)
    assert [p.family for p in split]==['rigid_contact','surface_contact','joint','rod_joint']
    assert torch.equal(owner_loads(split[0])+owner_loads(split[1]),owner_loads(rigid))
    assert torch.equal(split[2].wrench,wrench) and torch.equal(split[3].wrench,wrench)
    rejected=[]
    def rejects(name,call,error=ValueError):
        try:call()
        except error:rejected.append(name)
        else:raise AssertionError(name+' was accepted')
    rejects('unaccepted_feedback',lambda:proxy_feedback((rigid,),proxy_map,responding,2,accepted=~accepted))
    rejects('overlapping_ownership',lambda:proxy_feedback((rigid,),proxy_map,responding|torch.tensor([True,False,False,False]),2,accepted=accepted))
    rejects('out_of_range_proxy_mapping',lambda:proxy_feedback((rigid,),proxy_map+10,responding,2,accepted=accepted))
    rejects('duplicate_physical_family',lambda:proxy_feedback((rigid,rigid),proxy_map,responding,2,accepted=accepted))
    bad=PhysicalLoadPacket('rigid_contact',4,pair_owners,pair_owners>=0,wrench,~rigid.valid)
    rejects('invalid_physical_rows',lambda:owner_loads(bad))
    rejects('loaded_nonparticipating_slot',lambda:PhysicalLoadPacket('rigid_contact',4,pair_owners,torch.zeros_like(pair_owners,dtype=torch.bool),wrench,rigid.valid))
    rejects('padding_participation',lambda:PhysicalLoadPacket('rigid_contact',4,torch.full_like(pair_owners,-1),pair_owners>=0,wrench,rigid.valid))
    scene.mimic_spec=object()
    rejects('missing_hard_mimic_reaction',lambda:packets_from_rows(scene,mixed,direct,x),NotImplementedError)
    # A coupling entry may contain nonuniform substeps. Numerical iterations
    # must restore one baseline, not age material history several times.
    history={'pin':f([[1,2,3]]),'winding':f([[7.]])}
    tx=CoupledStepTransaction(4,proxy_mask=proxy_map>=0,owned_response=responding)
    tx.begin(history,12,1.);history['pin'].add_(10)
    rejects('partial_feedback',lambda:tx.feedback())
    tx.record(history,13,.3,packets=(rigid,))
    before=(tx.elapsed,tx.substeps,{key:value.clone() for key,value in tx.impulses.items()})
    rejects('history_schema_change',lambda:tx.record({'other':f([0])},14,.7,packets=(rigid,)))
    rejects('entry_duration_overrun',lambda:tx.record(history,14,.8,packets=(rigid,)))
    rejects('substep_counter_skip',lambda:tx.record(history,15,.7,packets=(rigid,)))
    rejects('duplicate_substep_family',lambda:tx.record(history,14,.7,packets=(rigid,rigid)))
    assert (tx.elapsed,tx.substeps)==before[:2] and all(torch.equal(value,tx.impulses[key]) for key,value in before[2].items())
    triple=PhysicalLoadPacket('rigid_contact',4,pair_owners,pair_owners>=0,3*wrench,rigid.valid)
    tx.record(history,14,.7,packets=(triple,))
    local_feedback=tx.feedback()
    assert torch.allclose(local_feedback[0,0],2.4*wrench[0,0,0],atol=1e-14,rtol=1e-14)
    baseline,steps=tx.restart(1.);assert steps==12 and torch.equal(baseline['pin'],f([[1,2,3]])) and not tx.impulses
    baseline['pin'].zero_()
    for _ in range(3):
        restored,steps=tx.restart(1.);assert restored['pin'].sum()==6 and steps==12
        tx.record(restored,13,.3,packets=(rigid,));tx.record(restored,14,.7,packets=(triple,))
        assert torch.equal(tx.feedback(),local_feedback)
    restored,steps=tx.abort();assert restored['pin'].sum()==6 and steps==12
    rejects('aborted_feedback',lambda:tx.feedback())
    tx.restart(1.);tx.record(restored,13,1.,packets=(rigid,))
    assert torch.equal(tx.feedback()[0,0],wrench[0,0,0])
    tx.begin(restored,13,.5);assert tx.baseline_steps==13 and tx.entry_count==2
    primary=CoupledStepTransaction(4);primary.begin(restored,0,.1);primary.record(restored,1,.1)
    assert primary.complete
    rejects('history_only_proxy_readout',lambda:primary.feedback(),NotImplementedError)
    result={'status':'PHYSICAL_OWNER_REACTIONS_AND_COUPLED_INTERVAL_PASS','device':'cpu',
        'actual_surface_law_virtual_work_fd_error':work_error,'held_proxy_zero_delta_v_nonzero_physical_reaction':True,
        'weighted_repeated_owner_and_nonzero_com_verified':True,'proxy_proxy_and_proxy_static_feedback_excluded':True,
        'contact_only_default_and_explicit_joint_family_verified':True,'unmasked_evaluated_row_snapshot_verified':True,
        'nonuniform_substep_impulse_average_verified':True,'restarted_passes_do_not_duplicate_material_steps_or_impulses':True,
        'failed_record_is_atomic':True,'history_only_primary_verified':True,'invalid_cases_rejected':rejected,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__),ROOT/'src/wp_vbd/physical_loads.py',ROOT/'src/wp_vbd/coupled_history.py')},
        'scope':'Real surface constitutive force/potential, owner reaction extraction and coupling interval transaction. No complete Newton external coupled demo, refreshed ModelView, selected training or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

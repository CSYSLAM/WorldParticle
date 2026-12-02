"""CPU checks for finite-overlap side continuity and accepted-only history."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from wp_vbd import math3d
from wp_vbd.data import State
from wp_vbd.self_contact_geometry import vertex_face,edge_edge
from wp_vbd.self_contact_memory import compact_history,initial_history,ensure_history,orient,KEY,NORMAL,INTERIOR
from wp_vbd.self_contact_repair import bounded_path


def state(points,history=None):
    q=points.new_zeros(1,len(points),4);q[...,3]=1
    return State(points[None],q,points.new_zeros(1,len(points),3),points.new_zeros(1,len(points),3),history)


def features(points,kind):
    empty=points.new_empty(0,4,3);none=torch.empty(0,2,dtype=torch.long)
    if kind==9:return (torch.tensor([[3,0]]),none),(vertex_face(points[None]),edge_edge(empty))
    return (none,torch.tensor([[0,1]])),(vertex_face(empty),edge_edge(points[None]))


def run(kind,points,*,compact):
    scene=NS(metadata={'persistent_self_contact_sides':True,'self_side_history_capacity':4,
        'compact_self_contact_history':compact})
    old=initial_history(state(points),4,compact=compact)
    kwargs=dict(particle_count=4,triangle_count=1,edge_count=2,release_distance=.0035)
    dense,_=orient(*features(points,kind),initial_history(state(points),4),**kwargs)
    if compact:kwargs['compact_capacity']=4
    pairs,g=features(points,kind);accepted,held=orient(pairs,g,old,**kwargs);assert int(held)==0
    ensure_history(scene,state(points,accepted))
    expected=compact_history(dense) if compact else dense
    assert all(torch.equal(accepted[k],value) for k,value in expected.items())
    original={k:v.clone() for k,v in accepted.items()}
    candidate=points.clone();candidate[3 if kind==9 else 2:,2]=-.0001
    pairs,new=features(candidate,kind)
    pending,held=orient(pairs,new,accepted,**kwargs);assert int(held)==1
    frame=new[0 if kind==9 else 1]
    assert frame.normal[0,2]>.99
    assert all(torch.equal(v,accepted[k]) for k,v in original.items())
    further=candidate.clone();further[3 if kind==9 else 2:,2]=-.0003
    snapshot=NS(reference=candidate,owners=(torch.tensor([[0,1,2,3]]),),geometry=(frame,),motion_budget=.008)
    assert not bool(bounded_path(snapshot,further,points,1.5))
    ensure_history(scene,state(candidate,pending))
    far=candidate.clone();far[3 if kind==9 else 2:,2]=-.006
    _,held=orient(*features(far,kind),accepted,**kwargs);assert int(held)==0
    rotation=math3d.exp(torch.tensor([.21,-.32,.17],dtype=torch.float64));shift=points.new_tensor([2.,-1.,.4])
    rotated_history={k:v.clone() for k,v in accepted.items()}
    rotated_history[NORMAL]=math3d.rotate(rotation,accepted[NORMAL])
    rotated=math3d.rotate(rotation,candidate)+shift
    rg=features(rotated,kind);_,held=orient(*rg,rotated_history,**kwargs);assert int(held)==1
    assert torch.allclose(rg[1][0 if kind==9 else 1].normal,math3d.rotate(rotation,frame.normal),atol=1e-10)
    # Query preparation is not a commit. A rejected output retains every old
    # tensor, while an accepted output receives the complete new table.
    from wp_vbd import self_contact_system as backend
    previous_finish=backend.base.finish
    backend.base.finish=lambda scene,start,output,context,accepted:state(candidate,{})
    try:
        context=NS(contacts=NS(self_snapshot=NS(side_history=pending)))
        rejected=backend.finish(scene,state(points,accepted),state(candidate),context,torch.tensor([False]))
        committed=backend.finish(scene,state(points,accepted),state(candidate),context,torch.tensor([True]))
        assert all(torch.equal(rejected.history[k],accepted[k]) for k in accepted)
        assert all(torch.equal(committed.history[k],pending[k]) for k in pending)
    finally:backend.base.finish=previous_finish
    if kind==9:
        boundary=candidate.clone();boundary[3,1]=-.002
        exterior,held=orient(*features(boundary,kind),accepted,**kwargs);assert int(held)==0
        if compact:
            assert exterior[KEY].numel()==0
            # Capacity still bounds every queried pair, including two rows
            # whose witnesses would both be omitted from the history.
            pairs,geometry=features(boundary,kind)
            pairs=(torch.tensor([[3,0],[4,0]]),pairs[1])
            geometry=(vertex_face(boundary[None].expand(2,-1,-1)),geometry[1])
            try:
                orient(pairs,geometry,old,**{**kwargs,'particle_count':5,'compact_capacity':1})
            except ValueError as error:
                assert 'capacity exceeded' in str(error)
            else:
                raise AssertionError('Compaction bypassed the complete candidate budget')


if __name__=='__main__':
    torch.set_num_threads(1)
    for compact in (False,True):
        run(9,torch.tensor([[0.,0,0],[.02,0,0],[0,.02,0],[.004,.004,.0001]],dtype=torch.float64),compact=compact)
        run(10,torch.tensor([[-.01,0,0],[.01,0,0],[0,-.01,.0001],[0,.01,.0001]],dtype=torch.float64),compact=compact)
    print('PASS: dense and compact VF/EE continuity, overlap bounds, expiry, endpoint release, coordinate equivariance, accepted-only commit')

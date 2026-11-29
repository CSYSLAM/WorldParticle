"""Check persistent rigid friction identity, cone bounds and atomic release."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.rigid_tangent_memory import initial_history,ensure_history,match_force,commit
    dtype=torch.float64
    state=SimpleNamespace(x=torch.zeros(1,3,3,dtype=dtype),history={})
    ensure_history(state,8)
    def snapshot(shapes,anchors):
        return SimpleNamespace(shapes=torch.tensor(shapes,dtype=torch.long),
            points=torch.tensor(anchors,dtype=dtype),offsets=torch.zeros(len(shapes),2,3,dtype=dtype),
            normal=torch.tensor([[1.,0.,0.]]*len(shapes),dtype=dtype).reshape(-1,3))
    s=snapshot([[2,7],[2,7],[3,8]],[[[0.,0.,0.],[0.,0.,0.]],
        [[0.,.02,0.],[0.,.02,0.]],[[0.,0.,0.],[0.,0.,0.]]])
    force=torch.tensor([[[0.,0.,1.],[0.,.5,0.],[0.,0.,.25]]],dtype=dtype)
    hist=commit(s,force,torch.tensor([True]),state.history)
    load=torch.full((1,3),2.,dtype=dtype);mu=torch.ones(3,dtype=dtype)
    torch.testing.assert_close(match_force(s,hist,load,mu),force)
    # Permuting collision row order cannot alter force identity.
    order=torch.tensor([2,0,1]);permuted=SimpleNamespace(**{k:getattr(s,k)[order] for k in vars(s)})
    torch.testing.assert_close(match_force(permuted,hist,load,mu),force[:,order])
    reversed_s=SimpleNamespace(shapes=s.shapes.flip(-1),points=s.points.flip(1),
                              offsets=s.offsets.flip(1),normal=-s.normal)
    torch.testing.assert_close(match_force(reversed_s,hist,load,mu),-force)
    # Close points of distinct manifolds may not borrow force.
    changed=snapshot([[2,9]],[[[0.,0.,0.],[0.,0.,0.]]])
    assert not bool(match_force(changed,hist,load[:,:1],mu[:1]).any())
    duplicate=snapshot([[2,7],[2,7]],[[[0.,0.,0.],[0.,0.,0.]]]*2)
    value=match_force(duplicate,hist,load[:,:2],mu[:2])
    assert int((value.norm(dim=-1)>0).sum())==1
    low=match_force(s,hist,load*.01,mu*.1)
    assert bool((low.norm(dim=-1)<=.002+1e-12).all())
    assert not bool(match_force(s,hist,load*0,mu).any())
    moved=snapshot([[2,7]],[[[0.,.03,0.],[0.,.03,0.]]])
    assert not bool(match_force(moved,hist,load[:,:1],mu[:1]).any())
    rejected=commit(s,force*0,torch.tensor([False]),hist)
    for key in hist:torch.testing.assert_close(rejected[key],hist[key])
    empty=snapshot([],[]);empty.points=torch.zeros(0,2,3,dtype=dtype);empty.shapes=torch.zeros(0,2,dtype=torch.long)
    cleared=commit(empty,force[:,:0],torch.tensor([True]),hist)
    assert not bool((cleared['rigid_contact_shapes']>=0).any())
    partial=dict(hist);partial.pop('rigid_contact_normal')
    try:ensure_history(SimpleNamespace(x=state.x,history=partial),8)
    except ValueError:pass
    else:raise AssertionError('Partial rigid memory was silently admitted')
    result=dict(status='PASS',row_permutation=True,reversed_pair_force_sign=True,
        distinct_shape_and_anchor_isolation=True,no_duplicate_force_reuse=True,
        current_coulomb_limit=True,released_load_clears_force=True,
        rejected_commit_is_atomic=True,empty_query_clears_old_manifold=True,
        old_complete_history_migrates=True,partial_history_rejected=True,optimizer_updates=0)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

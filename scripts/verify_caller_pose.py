"""Check causal COM pose edits, degenerate branches and prediction gradients."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.caller_pose import RigidCallerPose,_swing
    torch.set_num_threads(1);torch.manual_seed(180)
    dtype=torch.float64;n=6
    com=.03*torch.randn(n,3,dtype=dtype)
    editor=RigidCallerPose(com,torch.tensor([2,3]),torch.tensor([3,4]),torch.tensor([[0.,0.,-.1],[0.,0.,-.15]],dtype=dtype),
        torch.tensor([1]),torch.tensor([0]),torch.tensor([[.1,.2,-.1]],dtype=dtype),so3.exp(torch.tensor([[.1,0.,.2]],dtype=dtype)))
    x=torch.randn(2,n,3,dtype=dtype);q=so3.exp(.2*torch.randn(2,n,3,dtype=dtype))
    v=torch.randn_like(x);omega=torch.randn_like(x)
    history={'previous_q':q.clone(),'previous_x':x.clone(),'stress':torch.randn(2,3,6,dtype=dtype)}
    snapshots={k:z.clone() for k,z in history.items()}
    state=State(x,q,v,omega,history);edited=editor.apply(state,align_previous_output=True)
    origins=x-so3.rotate(q,com);new_origins=edited.x-so3.rotate(edited.q,com)
    torch.testing.assert_close(origins[:,editor.align_ids],new_origins[:,editor.align_ids],rtol=1e-12,atol=1e-12)
    direction=origins[:,editor.next_ids]+so3.rotate(q[:,editor.next_ids],editor.next_offsets)-origins[:,editor.align_ids]
    z=torch.zeros_like(direction);z[...,2]=1.
    torch.testing.assert_close(so3.rotate(edited.q[:,editor.align_ids],z),so3.normalize(direction),rtol=1e-12,atol=1e-12)
    expected_origin=origins[:,editor.parent_ids]+so3.rotate(q[:,editor.parent_ids],editor.follower_offsets)
    torch.testing.assert_close(new_origins[:,editor.follower_ids],expected_origin,rtol=1e-12,atol=1e-12)
    assert torch.count_nonzero(edited.v[:,editor.follower_ids])==0 and torch.count_nonzero(edited.omega[:,editor.follower_ids])==0
    preserved=torch.tensor([0,2,3,4,5])
    assert torch.equal(edited.v[:,preserved],v[:,preserved]) and torch.equal(edited.omega[:,preserved],omega[:,preserved])
    first=editor.apply(state,align_previous_output=False)
    assert torch.equal(first.x[:,editor.align_ids],x[:,editor.align_ids]) and torch.equal(first.q[:,editor.align_ids],q[:,editor.align_ids])
    for output in (first,edited):
        assert output.history is history and all(torch.equal(z,history[k]) for k,z in snapshots.items())
    # Empty passes preserve object identity, not only floating-point values.
    empty=torch.empty(0,dtype=torch.long)
    noop=RigidCallerPose(com,empty,empty,com[:0],empty,empty,com[:0],q[0,:0])
    same=noop.apply(state,align_previous_output=True)
    assert all(getattr(same,k) is getattr(state,k) for k in ('x','q','v','omega','history'))
    # A zero segment performs no alignment and keeps the exact COM/quaternion.
    degenerate=dataclasses.replace(editor,next_offsets=torch.zeros_like(editor.next_offsets),follower_ids=empty,parent_ids=empty,follower_offsets=com[:0],follower_rotations=q[0,:0])
    zero_x=so3.rotate(q,com)
    unchanged=degenerate.apply(State(zero_x,q,v,omega,history),align_previous_output=True)
    assert torch.equal(unchanged.x,zero_x) and torch.equal(unchanged.q,q)
    # Parallel and antiparallel branches use a deterministic orthogonal axis.
    directions=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=dtype)
    for sign in (1.,-1.):
        rotation=_swing(directions,sign*directions)
        torch.testing.assert_close(so3.rotate(rotation,directions),sign*directions,rtol=1e-12,atol=1e-12)
        assert torch.isfinite(rotation).all()
    # Finite differences include nonzero COM offsets and both causal passes.
    leaves=tuple(z[:1].clone().requires_grad_() for z in (x,q,v,omega))
    def evaluate(*values):
        out=editor.apply(State(*values,history),align_previous_output=True)
        return out.x,out.q,out.v,out.omega
    assert torch.autograd.gradcheck(evaluate,leaves,eps=1e-6,atol=2e-6,rtol=2e-5)
    result=evaluate(*leaves)
    gradients=torch.autograd.grad(sum(z.square().sum() for z in result),leaves)
    assert all(torch.isfinite(z).all() for z in gradients)
    assert gradients[0][:,0].norm()>0 and gradients[1][:,0].norm()>0
    rejects=0
    for kwargs in ({'align_ids':torch.tensor([2,2])},{'next_ids':torch.tensor([3,99])},{'follower_rotations':torch.zeros_like(editor.follower_rotations)}):
        try:dataclasses.replace(editor,**kwargs)
        except ValueError:rejects+=1
    assert rejects==3
    try:editor.apply(state,align_previous_output=None)
    except ValueError:rejects+=1
    assert rejects==4
    out={'status':'CAUSAL_CALLER_POSE_COM_AND_GRADIENT_CPU_PASS','batched_nonzero_com':True,'alignment_uses_frozen_neighbour_poses':True,
        'follower_origin_frames_match':True,'only_follower_velocities_zeroed':True,'first_input_skips_alignment':True,
        'zero_segment_and_empty_passes_preserve_inputs':True,'parallel_and_opposite_branches_pass':True,'physical_history_object_and_values_unchanged':True,
        'state_input_finite_difference_gradient_check':True,'nonzero_parent_prediction_gradients':True,'invalid_contract_rejections':rejects,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/caller_pose.py').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'scope':'Differentiable caller-pose component only. No dynamics/history advancement, teacher endpoint, mesh collision, CUDA, training admission or native task claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()

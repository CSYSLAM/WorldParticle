"""Verify cache-only encoding, disjoint topology, labels and live gradients."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    # Cached optimization must work in a process where native engines cannot import.
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict,sequence_loss,sequence_queries,snapshot_motion,move_proposal,compact_frame
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import apply_update
    from types import SimpleNamespace as NS
    torch.set_num_threads(1);torch.manual_seed(42)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    manifest=json.loads(a.manifest.read_text());items=[]
    # Exercise a finite, non-bending collective retraction with a nonzero
    # increment, even if current trained readouts happen to emit zero.
    n=5;x=torch.randn(1,n,3,dtype=torch.float64);x[...,2]=0
    q=x.new_zeros(1,n,4);q[...,3]=1
    sc=NS(metadata={},mass=torch.rand(n,dtype=x.dtype)+.5,body_com=torch.zeros(n,3,dtype=x.dtype),
        movable=torch.ones(n,dtype=torch.bool),body=torch.zeros(n,dtype=torch.bool),
        dof=torch.tensor([[1,1,1,0,0,0]]*n,dtype=torch.bool),use_collective_retraction=True,
        use_bending_retraction=False,cloth_retraction_components=[torch.arange(n)])
    seed=State(x,q,torch.zeros_like(x),torch.zeros_like(x));motion=snapshot_motion(sc,seed)
    delta=(torch.randn(1,n,6,dtype=x.dtype)*.02).requires_grad_()
    actual=apply_update(sc,seed,delta,torch.ones(1,n,dtype=x.dtype));cx,cq=move_proposal(sc,seed,delta,motion)
    e0=max(float((actual.x-cx).detach().abs().max()),float((actual.q-cq).detach().abs().max()))
    g0=torch.autograd.grad(actual.x.square().mean(),delta)[0];g1=torch.autograd.grad(cx.square().mean(),delta)[0]
    e1=float((g0-g1).abs().max());assert e0<1e-12 and e1<1e-12,(e0,e1)
    for row in manifest['items']:
        data=torch.load(row['path'],map_location='cpu',weights_only=True);seq=data['sequences'][0]
        items.append(dict(frames=[data['frames'][i] for i in seq['frames']],context=seq['context']))
    def forbidden(*args,**kw):raise AssertionError('Online physical feature computation or SVD entered cache training')
    errors=[]
    with patch('wp_vbd.direct_response.inputs',side_effect=forbidden),patch('wp_vbd.geometric_response.prepare',side_effect=forbidden):
        for item in items:
            frame=item['frames'][-1]
            with torch.no_grad():
                one,_,_=predict(model,pack_graphs([frame]))
                compact,_,_=predict(model,pack_graphs([compact_frame(frame)]))
                compact_error=max(float((getattr(one,k)-getattr(compact,k)).abs().max()) for k in ('x','q','v','omega'))
                assert compact_error<2e-6,(frame['provenance'],compact_error)
                together,_,_=predict(model,pack_graphs([frame,frame]))
                error=max(float((getattr(one,k)-getattr(together,k)[:,:frame['scene']['n']]).abs().max()) for k in ('x','q','v','omega'))
                assert error<2e-6,(frame['provenance'],error)
                errors.append(dict(family=frame['provenance']['family'],packed_vs_single_max_error=error,compact_vs_full_max_error=compact_error))
                altered={**frame,'target':{**frame['target'],'x':frame['target']['x']+10}}
                unchanged,_,_=predict(model,pack_graphs([altered]))
                assert torch.equal(one.x,unchanged.x),'Target labels cannot affect prediction'
        # A changed second graph must not influence the first physical graph.
        frame=items[1]['frames'][-1];changed={**frame,'features':{**frame['features'],'nodes':frame['features']['nodes']+20}}
        with torch.no_grad():
            a0,_,_=predict(model,pack_graphs([frame,frame]));a1,_,_=predict(model,pack_graphs([frame,changed]))
        n=frame['scene']['n'];assert torch.allclose(a0.x[:,:n],a1.x[:,:n],atol=2e-7,rtol=0)
        value,detail=sequence_loss(model,[items[1]],'cpu',bucketed=False)
        value.backward()
        for name in ('protected_response.hierarchy.encoder.0.query.weight','direct_response.temporal.output.weight'):
            grad=dict(model.named_parameters())[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0,name
        assert detail['physical_steps_in_optimizer_loop']==0
        causal=next((item for item in items if item['context']>0),None)
        if causal is None:
            # Initial VBD windows have no past context. A contiguous later
            # query in the same sequence can still test the causality guard.
            causal=next((dict(item,context=1) for item in items if len(item['frames'])>1),None)
        if causal is None:raise ValueError('Causality audit needs at least two recorded transitions')
        bad=dict(causal);bad['frames']=list(bad['frames']);position=bad['context']-1
        bad['frames'][position]={**bad['frames'][position], 'provenance':{**bad['frames'][position]['provenance'],'time_end':1e6}}
        try:sequence_queries([bad],model.direct_response.temporal.slots)
        except ValueError:pass
        else:raise AssertionError('Future cached context was accepted')
    report=dict(status='PASS',cases=errors,no_native_imports=True,no_online_physics_or_svd=True,
        finite_collective_position_error=e0,finite_collective_gradient_error=e1,
        future_labels_do_not_enter_prediction=True,graphs_are_independent=True,
        future_context_rejected=True,shared_encoder_and_temporal_gradients_live=True,
        scope='Cached pre-contact neural proposals only; live A1 equivalence and autonomous task acceptance are separate')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

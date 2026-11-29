"""Check causal memory isolation, rollback, restart and live learned gradients."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    from wp_vbd.data import State
    from wp_vbd.temporal_dynamics import TemporalDynamics,PREFIX,KEYS,split_history
    torch.set_num_threads(1);torch.manual_seed(41)
    b,n,w=2,4,32
    x=torch.zeros(b,n,3,dtype=torch.float64);q=torch.zeros(b,n,4,dtype=torch.float64);q[...,3]=1
    physical={'pin_initialized':torch.ones(b,dtype=torch.bool)}
    state=State(x,q,x.clone(),x.clone(),physical)
    features=NS(nodes=torch.randn(b,n,28),strain_nodes=torch.randn(b,n,2),volume_nodes=torch.randn(b,n,2))
    latent=torch.randn(b,n,w)
    module=TemporalDynamics(w,hidden=16,slots=4).eval()
    initial=module.initial(state)
    exact,pending=module(latent,features,state,.01,{})
    assert torch.equal(exact,latent),'Zero temporal modulation must exactly preserve old latent'
    accepted=torch.tensor([True,False])
    next_state=module.commit(state,{},pending,accepted)
    assert next_state.history[PREFIX+'valid'].sum(1).tolist()==[1,0]
    assert torch.count_nonzero(next_state.history[PREFIX+'tokens'][1])==0
    assert torch.equal(state.history['pin_initialized'],next_state.history['pin_initialized'])
    stripped,memory=split_history(next_state)
    assert set(stripped.history)==set(physical) and set(memory)==KEYS
    _,pending2=module(latent,features,stripped,.025,memory)
    committed=module.commit(next_state,memory,pending2,torch.ones(b,dtype=torch.bool))
    assert torch.allclose(committed.history[PREFIX+'age'][0,-2:],torch.tensor([.025,0.]))
    assert committed.history[PREFIX+'valid'].sum(1).tolist()==[2,1]
    for key in KEYS:assert torch.equal(initial[key],module.initial(state)[key])
    partial=State(x,q,x,x,{**physical,PREFIX+'age':initial[PREFIX+'age']})
    try:split_history(partial)
    except ValueError:pass
    else:raise AssertionError('Partial memory must not silently reset')
    with torch.no_grad():module.output.weight.normal_(0,.03)
    a,proposal=module(latent,features,stripped,.01,memory)
    repeated,_=module(latent,features,stripped,.01,{k:v.clone() for k,v in memory.items()})
    assert torch.equal(a,repeated),'Restarting identical accepted history must repeat exactly'
    unused={k:v.clone() for k,v in memory.items()};unused[PREFIX+'tokens'][1].fill_(1e4)
    ignored,_=module(latent,features,stripped,.01,unused)
    assert torch.equal(a[1],ignored[1]),'Unaccepted padding cannot affect current output'
    changed={k:v.clone() for k,v in memory.items()};changed[PREFIX+'tokens'][0,:,-1]+=.5*torch.randn_like(changed[PREFIX+'tokens'][0,:,-1])
    other,_=module(latent,features,stripped,.01,changed)
    assert (a[0]-other[0]).abs().max()>1e-8,'Valid causal history must influence the update'
    module.train();modified,_=module(latent.requires_grad_(),features,stripped,.01,memory)
    modified.square().mean().backward()
    assert module.reads[0].key_value.weight.grad.norm()>0 and torch.isfinite(latent.grad).all()
    assert all(not v.requires_grad for v in proposal.values()),'Accepted past must truncate old computation graphs'
    report=dict(status='PASS',zero_output_exact=True,accepted_only_commit=True,variable_interval_ages=True,
                partial_memory_rejected=True,padding_masked=True,valid_history_changes_prediction=True,
                deterministic_restart=True,physical_history_isolated=True,finite_nonzero_attention_gradient=True,
                no_graph_retained_in_history=True,scope='Memory mathematics only; real asset migration and full GPU task verification are separate')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

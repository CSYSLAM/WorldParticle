"""Check declared continuation rates against actual Adam updates, on CPU."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.training_schedule import apply_learning_rate_migration,learning_rate_migration
    torch.set_num_threads(1)
    x=torch.nn.Parameter(torch.tensor([.3,-.7],dtype=torch.float64))
    optimizer=torch.optim.AdamW([x],lr=1e-5,eps=1e-12,weight_decay=0.,foreach=False)
    def update(parameter,opt):
        opt.zero_grad(set_to_none=True)
        ((parameter-torch.tensor([1.,2.])).square().sum()).backward();opt.step()
    for _ in range(4):update(x,optimizer)
    state=copy.deepcopy(optimizer.state_dict());initial=x.detach().clone()
    declaration=learning_rate_migration(1e-5,1e-6,'Uniform continuation rate after adding dense contact assets')
    assert apply_learning_rate_migration(optimizer,1e-6,declaration)==declaration
    actual=optimizer.state_dict()
    for key,values in state['state'].items():
        for field,value in values.items():
            assert torch.equal(value,actual['state'][key][field]),field
    expected=copy.deepcopy(state)
    for group in expected['param_groups']:group['lr']=1e-6
    assert actual['param_groups']==expected['param_groups']
    y=torch.nn.Parameter(initial.clone())
    independent=torch.optim.AdamW([y],lr=1e-6,eps=1e-12,weight_decay=0.,foreach=False)
    independent.load_state_dict(expected)
    for _ in range(2):update(x,optimizer);update(y,independent)
    assert torch.equal(x,y) and not torch.equal(x.detach(),initial)
    for key,values in optimizer.state_dict()['state'].items():
        for field,value in values.items():assert torch.equal(value,independent.state_dict()['state'][key][field])
    assert apply_learning_rate_migration(optimizer,1e-6) is None
    failures=[]
    invalid=[('undeclared',2e-6,None),('wrong_source',1e-6,declaration),
             ('wrong_target',2e-6,learning_rate_migration(1e-6,3e-6,'test')),
             ('extra_key',1e-6,{**declaration,'reset_moments':True})]
    for name,target,declared in invalid:
        before=copy.deepcopy(optimizer.param_groups)
        try:apply_learning_rate_migration(optimizer,target,declared)
        except ValueError:failures.append(name)
        else:raise AssertionError(name)
        assert all(a['lr']==b['lr'] for a,b in zip(before,optimizer.param_groups))
    for rate in [True,0,-1,float('inf'),float('nan'),'1e-6']:
        try:learning_rate_migration(1e-5,rate,'test')
        except ValueError:failures.append('invalid_rate_'+repr(rate))
        else:raise AssertionError(rate)
    # A mismatch in a later group must leave every earlier group untouched.
    z=torch.nn.Parameter(torch.ones(1))
    grouped=torch.optim.AdamW([{'params':[x],'lr':1e-5},{'params':[z],'lr':2e-5}],eps=1e-12)
    try:apply_learning_rate_migration(grouped,1e-6,declaration)
    except ValueError:failures.append('all_groups_checked_before_mutation')
    else:raise AssertionError('Mixed source rates accepted')
    assert [g['lr'] for g in grouped.param_groups]==[1e-5,2e-5]
    result={'status':'PASS','device':'cpu','adam_steps_and_moments_bitexact_after_rate_change':True,
            'all_other_group_settings_unchanged':True,'two_actual_updates_match_independent_continuation_bitexact':True,
            'negative_cases_rejected':failures,'declaration':declaration,'new_model_optimizer_updates':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/training_schedule.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'CPU optimizer semantics only; synthetic updates add no official coverage or quality acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

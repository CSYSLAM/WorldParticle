"""Check real cold/short histories and gradients for shared-network training."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    # Cached numerical supervision must not invoke a native solver.
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval()
    model.load_state_dict(saved['model'],strict=True);model.requires_grad_(False)
    data=torch.load(a.data,map_location='cpu',weights_only=True)
    selected={}
    for sample in data['samples']:
        count=len(sample['context_frames'])
        if count in (0,1,15,16):selected.setdefault(count,sample)
    assert set(selected)=={0,1,15,16},'Actual cold and mature histories required'
    comparisons=[]
    for count,sample in sorted(selected.items()):
        with torch.no_grad():
            cached=supervised_loss(model,sample)[0]
            fresh=supervised_loss(model,sample,current_encoding=True)[0]
        # The identified parent has the same encoder/history tensors as the
        # cache source. CPU re-encoding and cached GPU encoding may round
        # differently; the actual loss must still agree at float32 accuracy.
        torch.testing.assert_close(fresh,cached,rtol=3e-4,atol=2e-5)
        comparisons.append(dict(valid_history=count,cached_loss=float(cached),fresh_loss=float(fresh)))
    model.requires_grad_(True)
    value=supervised_loss(model,selected[16],current_encoding=True)[0]
    value.backward()
    def norm(prefix):
        return sum(float(v.grad.square().sum()) for k,v in model.named_parameters()
                   if k.startswith(prefix) and v.grad is not None)**.5
    encoder=norm('protected_response.hierarchy.')
    temporal=norm('direct_response.temporal.')
    assert encoder>0 and temporal>0
    assert torch.isfinite(torch.tensor([encoder,temporal])).all()
    sample=selected[1];future=dict(sample['context_frames'][0])
    future['provenance']={**future['provenance'],'time_end':sample['frame']['provenance']['time_start']+.01}
    try:supervised_loss(model,{**sample,'context_frames':[future]},current_encoding=True)
    except ValueError as error:assert 'Future context' in str(error)
    else:raise AssertionError('Future physical context was accepted')
    report=dict(status='PASS',actual_cold_history_comparisons=comparisons,
        encoder_query_gradient_norm=encoder,temporal_query_gradient_norm=temporal,
        future_context_rejected=True,native_solver_imports_forbidden=True,
        scope='Cache/fresh equivalence requires unchanged upstream weights; current-query training gradients and actual cold histories, not autonomous task acceptance')
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

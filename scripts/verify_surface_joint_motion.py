"""Verify real cached joint-motion targets and both live readout derivatives."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import state
    from wp_vbd.direct_objective import DirectObjective
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    prefixes=('direct_response.surface_velocity.',*(f'direct_response.surface_additive.{k}.'
        for k in ('output','chart_gate','contact_material_output','coupled_free_output')))
    for name,parameter in model.named_parameters():parameter.requires_grad_(name.startswith(prefixes))
    def forbid(*args,**kwargs):raise AssertionError('Encoder forbidden in cached joint-motion verification')
    model.protected_response.hierarchy.forward=forbid
    manifest=json.loads(a.manifest.read_text());files=Files()
    source=next(s for s in manifest['sources'] if s['source_id']=='grasp_03')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    records=[r for r in encoded['records'] if r['split']=='training']
    record=records[len(records)//2];sample=data['samples'][record['locator']['sample_index']]
    native,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
    objective=DirectObjective(audit['scene']);frame=sample['frame']
    args=(audit['target'],state(frame['seed'],'cpu'),sample['contact_packet']['seed_velocity'],frame['dt'])
    loss,terms=objective.surface_joint_motion(audit['proposal'],*args)
    loss.backward()
    norms={prefix:sum(float(p.grad.norm()) for n,p in model.named_parameters()
        if n.startswith(prefix) and p.grad is not None) for prefix in prefixes}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert norms[prefixes[0]]>0 and norms[prefixes[1]]>0 and norms[prefixes[2]]>0
    gradient=model.direct_response.surface_additive.output[-1].weight.grad
    impulse_gradient=float(gradient[:10].norm());defect_gradient=float(gradient[10:].norm())
    assert impulse_gradient>0 and defect_gradient>0
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith(prefixes))
    exact,_=objective.surface_joint_motion(audit['target'],*args)
    assert float(exact)==0
    shifted=SimpleNamespace(x=audit['target'].x+.001,v=audit['target'].v+.02)
    shift_loss,_=objective.surface_joint_motion(shifted,*args)
    assert float(shift_loss)>0,'Object transport must remain supervised'
    assert all(torch.equal(v.detach(),saved['model'][n]) for n,v in model.state_dict().items())
    report=dict(status='PASS',checkpoint_sha256=digest(a.checkpoint),source='grasp_03',split='training',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        head_gradients=norms,impulse_gradient=impulse_gradient,defect_gradient=defect_gradient,
        perfect_native_target_loss=0.,transport_error_detected=True,encoder_calls=0,native_calls=0,
        optimizer_updates=0,all_model_tensors_unchanged=True,task_qualified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

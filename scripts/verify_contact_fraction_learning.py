"""Check that Native supervision can remove the contact-induced strain floor.

One training query, Gamma's existing tangent row only. This is an operator
learning check, never a qualified checkpoint or an autonomous task result.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',required=True);p.add_argument('--time',type=float,default=.7)
    a=p.parse_args();sys.modules['warp']=sys.modules['newton']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.material_velocity_scope import ContactFractionScope
    from wp_vbd.cloth_closed_loop import IntrinsicClothShape
    from train_surface_consolidation import Files
    torch.set_num_threads(1);files=Files()
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False);model.load_state_dict(saved['model'])
    scope=ContactFractionScope(model)
    optimizer=torch.optim.AdamW(scope.parameters,lr=.003,weight_decay=0.)
    def forbid(*args,**kwargs):raise AssertionError('No encoder in local response learning check')
    model.protected_response.hierarchy.forward=forbid
    source=next(s for s in json.loads(a.manifest.read_text())['sources'] if s['source_id']==a.source)
    if source['split']!='training' or source['group']!='grasp':raise ValueError('Training-only Native query required')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    record=min(encoded['records'],key=lambda r:abs(data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-a.time))
    sample=data['samples'][record['locator']['sample_index']];history=[]
    for update in range(33):
        optimizer.zero_grad(set_to_none=True)
        native,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
        shape=IntrinsicClothShape.from_scene(audit['scene'])
        loss=native+shape.penalty(audit['proposal'],audit['target'],worst_weight=1.)
        maximum=float(shape.values(audit['proposal'])[0].detach().max())
        history.append(dict(update=update,loss=float(loss.detach()),maximum_principal_stretch=maximum))
        if update and maximum<1.6 and history[-1]['loss']<history[0]['loss']:break
        if update==32:break
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(scope.parameters,1.)
        if not torch.isfinite(norm) or not norm>0:raise AssertionError('Non-finite/zero tangent learning gradient')
        optimizer.step();scope.check()
    passed=history[-1]['maximum_principal_stretch']<1.6 and history[-1]['loss']<history[0]['loss']
    report=dict(status='PASS' if passed else 'FAIL',history=history,effective_parameters=scope.effective_parameters,
        normal_and_unused_rows_exact=True,encoder_calls=0,native_calls=0,qualified_checkpoint_written=False,scope=__doc__)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()

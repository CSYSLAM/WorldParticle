"""Verify zero migration and live gradients on actual native cached inputs."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--require-material-output-gradient',action='store_true')
    p.add_argument('--require-contact-gradient',action='store_true')
    p.add_argument('--require-body-gradient',action='store_true')
    p.add_argument('--require-free-gradient',action='store_true')
    p.add_argument('--require-free-chart-gradient',action='store_true')
    p.add_argument('--require-contact-material-gradient',action='store_true')
    p.add_argument('--require-coupled-free-gradient',action='store_true')
    a=p.parse_args()
    sys.modules['newton']=None
    sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import supervised_loss
    torch.set_num_threads(1)
    models=[]
    for path in (a.base,a.checkpoint):
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=MixedSolver(saved['model_config']).to(a.device).eval()
        model.load_state_dict(saved['model'],strict=True)
        models.append(model)
    old,new=models
    for key in ('direct_surface_dynamics_weight','direct_surface_increment_weight',
                'direct_surface_relative_membrane_rate','direct_surface_self_contact_weight'):
        if key in new.config:old.config[key]=new.config[key]
    for name,value in old.state_dict().items():
        assert torch.equal(value,new.state_dict()[name]),name
    manifest=json.loads((ROOT/'outputs/official_twist_v49/combined_native_manifest.json').read_text())
    rows=[r for r in manifest['items'] if r['split']=='training']
    checks=[]
    for row in (rows[0],rows[len(rows)//2]):
        shard=torch.load(row['path'],map_location='cpu',weights_only=True,mmap=True)
        frame=shard['frames'][shard['sequences'][0]['frames'][-1]]
        results=[];counts=[]
        for model in models:
            count=[0]
            hook=model.protected_response.hierarchy.register_forward_hook(lambda *args:count.__setitem__(0,count[0]+1))
            try:
                with torch.no_grad():value,delta,velocity=predict(model,pack_graphs([frame],a.device))
                results.append([getattr(value,k).clone() for k in ('x','q','v','omega')]+[delta.clone(),velocity.clone()])
                counts.append(count[0])
            finally:hook.remove()
        assert all(torch.equal(x,y) for x,y in zip(*results)),row['dataset']
        assert counts==[1,1],counts
        checks.append(dict(dataset=row['dataset'],zero_output_bit_identical=True,backbone_calls=counts))
    data=torch.load(ROOT/'outputs/cloth_v46/course/cache/grasp_00.pt',map_location='cpu',weights_only=True,mmap=True)
    sample=data['samples'][len(data['samples'])//2]
    values=[]
    for model in models:
        for parameter in model.parameters():parameter.requires_grad_(False)
        with torch.no_grad():value,terms,audit=supervised_loss(model,sample,a.device,current_encoding=True)
        values.append((value,{k:v for k,v in terms.items()}))
    assert torch.equal(values[0][0],values[1][0]),'Zero increment changed contact-filtered objective'
    for key in values[0][1]:
        assert torch.equal(values[0][1][key],values[1][1][key]),key
    new.train()
    for name,parameter in new.named_parameters():parameter.requires_grad_(name.startswith('direct_response.surface_additive.'))
    value,terms,_=supervised_loss(new,sample,a.device,current_encoding=True)
    value.backward()
    branch=new.direct_response.surface_additive
    heads=dict(material=branch.output[-1],amplitude=None if branch.gate is None else branch.gate[-1],
        chart=None if branch.chart_gate is None else branch.chart_gate[-1],
        contact=None if branch.contact_output is None else branch.contact_output[-1],
        contact_material=None if branch.contact_material_output is None else branch.contact_material_output[-1],
        body=None if branch.body_contact is None else branch.body_contact.output[-1],
        free=None if branch.free_output is None else branch.free_output[-1],
        free_chart=branch.free_chart_output)
    heads['coupled_free']=branch.coupled_free_output
    head_norms={}
    for name,head in heads.items():
        if head is None:continue
        grads=[p.grad for p in head.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        head_norms[name]=sum(float(g.norm()) for g in grads)
    norm=max(head_norms.values())
    assert norm>0,'No gradient reaches the zero-initialized output'
    material_norm=sum(float(p.grad.norm()) for p in branch.output[-1].parameters() if p.grad is not None)
    if a.require_material_output_gradient:assert material_norm>0,'Zero material readout is blocked'
    if a.require_contact_gradient:assert head_norms.get('contact',0)>0,'No live explicit-contact output gradient'
    if a.require_body_gradient:assert head_norms.get('body',0)>0,'No live driven-body surface-coupling gradient'
    if a.require_free_gradient:assert head_norms.get('free',0)>0,'No live free-material adapter gradient'
    if a.require_free_chart_gradient:assert head_norms.get('free_chart',0)>0,'No live free integration gradient'
    if a.require_contact_material_gradient:assert head_norms.get('contact_material',0)>0,'No live coupled material gradient'
    if a.require_coupled_free_gradient:assert head_norms.get('coupled_free',0)>0,'No live articulation-conditioned free material gradient'
    assert all(p.grad is None for n,p in new.named_parameters() if not n.startswith('direct_response.surface_additive.'))
    report=dict(status='PASS',device=a.device,native_query_checks=checks,
        zero_contact_filtered_loss_bit_identical=True,output_gradient_norm=norm,
        material_output_gradient_norm=material_norm,
        output_head_gradient_norms=head_norms,
        frozen_baseline_no_gradients=True,native_dynamics_calls=0,
        scope='Real cached native inputs, exact zero migration and live output gradients; full autonomous tasks still required.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

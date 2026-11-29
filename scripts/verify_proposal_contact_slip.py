"""Exercise release/zero-friction contracts of the neural slip readout."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',default='own_held03_native')
    a=p.parse_args()
    sys.modules['newton']=None
    sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval()
    model.load_state_dict(saved['model'],strict=True)
    model.requires_grad_(False)
    branch=model.direct_response.surface_additive
    assert branch.contact_proposal_slip
    head=branch.contact_output[-1]
    def forbid(*args,**kwargs):raise AssertionError('Cached slip verification must not run the encoder')
    model.protected_response.hierarchy.forward=forbid
    files=Files()
    source=next(s for s in json.loads(a.manifest.read_text())['sources'] if s['source_id']==a.source)
    data=files.get(source['path'],source['sha256'])
    encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    record=min(encoded['records'],key=lambda r:abs(data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-1.3))
    sample=data['samples'][record['locator']['sample_index']]
    batch=pack_graphs([sample['frame']],'cpu')
    contact,_,_=restore(batch.scene,sample['contact_packet'])
    surface=(batch.scene.kind==1)&batch.scene.movable
    captured={}
    def capture(module,args,result):captured['raw']=tuple(v.clone() for v in result)
    hook=branch.register_forward_hook(capture)
    def proposal(bias):
        head.bias.zero_()
        head.bias[0]=bias
        predict(model,batch,readout_contact=contact,final_latent=record['final_latent'])
        return captured['raw']
    results={}
    try:
        with torch.no_grad():
            head.weight.zero_()
            baseline=proposal(0.)
            live=proposal(.5)
            assert any(not torch.equal(x,y) for x,y in zip(baseline,live)), 'No live contact compensation'
            for x,y in zip(baseline,live):
                assert torch.equal(x[:,~surface],y[:,~surface]), 'Other object types changed'
                assert torch.equal(x[...,3:],y[...,3:]), 'Angular material DOFs changed'
            results['maximum_live_velocity_change_m_s']=float((live[1]-baseline[1]).abs().max())
            friction=batch.scene.candidates.soft_material.friction.clone()
            load=contact['soft_rows']['normal_load'].clone()
            for mode in ('zero_friction','released'):
                if mode=='zero_friction':batch.scene.candidates.soft_material.friction.zero_()
                else:contact['soft_rows']['normal_load'].zero_()
                zero=proposal(0.)
                active=proposal(.5)
                assert all(torch.equal(x,y) for x,y in zip(zero,active)), mode+' retained neural adhesion'
                results[mode+'_extra_bit_zero']=True
                batch.scene.candidates.soft_material.friction.copy_(friction)
                contact['soft_rows']['normal_load'].copy_(load)
    finally:hook.remove()
    report=dict(status='PASS',**results,other_types_bit_identical=True,
        encoder_calls=0,native_solver_calls=0,optimizer_updates=0,
        scope='Nonzero same-input slip response and exact off-switches; not a friction-cone/energy theorem or autonomous grasp certificate')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

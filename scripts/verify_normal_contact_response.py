"""Test opening-only contact compensation on real frozen Native inputs."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();sys.modules['warp']=sys.modules['newton']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss,restore
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.actuated_response import actuated_nodes
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False);model.load_state_dict(saved['model'])
    branch=model.direct_response.surface_additive
    if not branch.coupled_contact_normal or branch.coupled_contact_normal_version!=3:
        raise ValueError('Opening-only version3 is required')
    head=branch.coupled_contact_adapter.output
    def forbid(*a,**k):raise AssertionError('Frozen encoding only')
    model.protected_response.hierarchy.forward=forbid
    files=Files();source=next(s for s in json.loads(args.manifest.read_text())['sources']if s['source_id']=='full_native_training')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    rows=[]
    def query(sample,z):
        _,_,audit=supervised_loss(model,sample,'cpu',final_latent=z,return_fields=True,return_proposal=True)
        scene=audit['scene'];contact,_,_=restore(scene,sample['contact_packet']);soft=scene.candidates.soft;row=contact['soft_rows'];ports=soft.ports
        initial=pack_graphs([sample['frame']],'cpu').start
        before=soft.geometry(initial,scene.body_com,jacobian=False)[0]
        after=soft.geometry(audit['proposal'],scene.body_com,jacobian=False)[0]
        displacement=after[:,:,1]-after[:,:,0]-before[:,:,1]+before[:,:,0]
        normal_speed=(displacement*soft.normal[None]).sum(-1)/sample['frame']['dt']
        active=row['force_eligible']&(row['raw_depth']>1e-7)&(row['normal_load']>0)&actuated_nodes(scene)[ports.ids[:,0]][None]
        return audit,normal_speed[active],branch.last_adapter_contact
    with torch.no_grad():
        head.weight[11].zero_();head.bias[11].zero_()
        for index in (144,540):
            record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']];z=record['final_latent']
            head.bias[11].zero_();before,speed_before,_=query(sample,z)
            head.bias[11].fill_(math.atanh(.9));after,speed_after,meta=query(sample,z)
            if index==144:
                assert bool((speed_before<0).all()), 'The fixture must be an actually compressing contact'
                assert torch.equal(before['filtered_fields'],after['filtered_fields']), 'Compression was changed'
                rows.append(dict(query=index,compression_fields_bit_exact=True))
            else:
                first=float(speed_before.clamp_min(0).mean());last=float(speed_after.clamp_min(0).mean())
                assert last<.5*first, 'Normal response did not reduce actual mapped opening'
                assert 0<float(meta['normal_impulse_budget_scale'])<=1
                rows.append(dict(query=index,opening_before_m_s=first,opening_after_m_s=last,
                    estimated_impulse_budget_scale=float(meta['normal_impulse_budget_scale']),
                    small_gpu_block_solves=meta['small_block_solves']))
        head.bias[11].zero_()
    head.bias.requires_grad_(True)
    loss=supervised_loss(model,sample,'cpu',final_latent=z)[0]
    gradient=torch.autograd.grad(loss,head.bias)[0][11]
    assert bool(torch.isfinite(gradient)) and bool(gradient.abs()>0)
    report=dict(status='PASS',queries=rows,normal_parameter_gradient=float(gradient),
        encoder_calls=0,native_calls=0,optimizer_updates=0,
        scope='Local opening-only response and compression preservation; not a complete grasp/release certificate')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Check that bulk replacement exposes A1 while retaining contact priors."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--contact-hops',type=int,default=2)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    config={**saved['model_config'],'direct_surface_additive_coupled_adapter_integrated':True,
            'direct_surface_additive_coupled_material_contact_hops':a.contact_hops,
            'direct_surface_additive_coupled_legacy_free_scale':0.}
    child=MixedSolver(config).eval().requires_grad_(False)
    for model in (parent,child):model.load_state_dict(saved['model'],strict=True)
    source=next(s for s in json.loads(a.manifest.read_text())['sources'] if s['source_id']=='full_native_training')
    files=Files();data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    rows=[]
    with torch.no_grad():
        for index in (0,180,540):
            record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']]
            batch=pack_graphs([sample['frame']]);contact,_,_=restore(batch.scene,sample['contact_packet'])
            _,first_x,first_v=predict(parent,batch,readout_contact=contact,final_latent=record['final_latent'])
            _,second_x,second_v=predict(child,batch,readout_contact=contact,final_latent=record['final_latent'])
            ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
            protected,outer=SurfaceDynamicsDecoder.contact_neighborhood(batch.scene,batch.seed,contact,ids,a.contact_hops,outer_ring=True)
            free=~outer
            error=max(float(second_x[:,ids,:3][free].abs().max()),float(second_v[:,ids,:3][free].abs().max()))
            assert error<1e-12,(index,error)
            assert torch.equal(first_x[:,ids][protected],second_x[:,ids][protected])
            assert torch.equal(first_v[:,ids][protected],second_v[:,ids][protected])
            rows.append(dict(query=index,free_neural_prior_removed_error=error,protected_parent_bit_exact=True))
    report=dict(status='PASS',queries=rows,encoder_calls=0,native_calls=0,
        scope='Only driven-body coupled free regions; no change to the analytic seed or protected contact outputs')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

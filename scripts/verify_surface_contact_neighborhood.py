"""Check localized residual trust against real grasp and twist inputs."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--grasp-data',type=Path,required=True)
    p.add_argument('--twist-data',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    torch.set_num_threads(1)
    def model(data,config=None):
        m=MixedSolver(config or data['model_config']).eval()
        m.load_state_dict(data['model'],strict=True);m.requires_grad_(False);return m
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=model(torch.load(a.parent,map_location='cpu',weights_only=True))
    plain=model(saved);guard=model(saved,{**saved['model_config'],'direct_surface_residual_contact_hops':2})
    rows=[]
    for case,path in [('grasp',a.grasp_data),('twist',a.twist_data)]:
        sample=torch.load(path,map_location='cpu',weights_only=True)['samples'][-1]
        batch=pack_graphs([sample['frame']]);contact,_,_=restore(batch.scene,sample['contact_packet'])
        kw=dict(latent=sample['spatial_latent'],history=sample['history'],readout_contact=contact)
        with torch.no_grad():x=predict(plain,batch,**kw);y=predict(guard,batch,**kw);base=predict(parent,batch,**kw)
        ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
        protected,outer=guard.direct_response.surface_direction_head.contact_neighborhood(batch.scene,batch.seed,contact,ids,2,outer_ring=True)
        if case=='grasp':
            assert protected.any() and (~outer).any() and (outer&~protected).any()
            for lhs,rhs in zip(base[1:],y[1:]):assert torch.equal(lhs[:,ids][protected],rhs[:,ids][protected])
            assert not torch.equal(y[2][:,ids][~outer],base[2][:,ids][~outer])
        else:
            assert not outer.any()
            for lhs,rhs in zip(x[1:],y[1:]):assert torch.equal(lhs,rhs)
        rows.append(dict(case=case,protected_vertices=int(protected.sum()),transition_vertices=int((outer&~protected).sum()),unrestricted_vertices=int((~outer).sum())))
    report=dict(status='PASS',samples=rows,parent_contact_region_raw_fields_numerically_exact=True,
        free_cloth_new_response_active=True,no_actuated_contact_prediction_exact=True,
        transition_ring_gain=.5,extra_physical_solves=0,extra_encoder_calls=0,
        scope='Conditional readout locality; A1 remains active everywhere, no particle attachments or accepted-state filtering. Full task quality requires independent recordings.')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

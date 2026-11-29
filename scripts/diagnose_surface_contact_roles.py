"""Compare cached material/contact-map roles; diagnostic only, no dynamics."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd import contact_response_trust
    from wp_vbd.surface_motion_readout import coupled_increment
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'],strict=True)
    for parameter in model.parameters():parameter.requires_grad_(False)
    files=Files();manifest=json.loads(a.manifest.read_text());original=contact_response_trust.filter_fields_with_surface_residual
    mode=['separate']
    def alternative(scene,state,start,fields,dt,contact,inverse,**kwargs):
        if mode[0]!='separate':kwargs['surface_residual']=None
        if mode[0].startswith('chart_joint'):
            ids=torch.where((scene.kind==1)&scene.movable)[0]
            version=int(mode[0].rsplit('_',1)[-1]) if mode[0][-1].isdigit() else 1
            position=coupled_increment(scene,start,fields[...,0,:],fields[...,1,:]/dt,kwargs['seed_velocity'],dt,ids,factor=1.5,version=version)
            fields=torch.stack((position,fields[...,1,:]),-2)
        return original(scene,state,start,fields,dt,contact,inverse,**kwargs)
    contact_response_trust.filter_fields_with_surface_residual=alternative
    rows=[]
    try:
        for source in manifest['sources']:
            if source['group']!='bag' and (source['group']!='grasp' or source['source_id'] not in ('grasp_00','grasp_06','own_grasp_06')):continue
            encoded=files.get(source['encoded_path'],source['encoded_sha256']);data=files.get(source['path'],source['sha256'])
            for index in sorted({len(encoded['records'])//3,2*len(encoded['records'])//3}):
                record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']]
                values={}
                for name in ('separate','joint_material','chart_joint','chart_joint_2','chart_joint_3'):
                    mode[0]=name
                    with torch.no_grad():value,terms,_=supervised_loss(model,sample,final_latent=record['final_latent'])
                    values[name]=dict(loss=float(value),contact_tangent=float(terms['contact_tangent_velocity']),
                        deformation=float(terms.get('surface_deformation_velocity',value*0)))
                rows.append(dict(source=source['source_id'],time=sample['frame']['provenance']['time_start'],values=values))
    finally:contact_response_trust.filter_fields_with_surface_residual=original
    a.output.write_text(json.dumps(dict(samples=rows,scope='Same cached inputs and weights, alternate increment parameterization/contact maps only; no autonomous or zero-compatibility claim for the diagnostic overrides.'),indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()

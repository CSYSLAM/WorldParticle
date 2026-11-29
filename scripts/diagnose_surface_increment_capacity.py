"""Native target corrections versus the additive branch's physical envelope."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda('cuda:0',ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    manifest=json.loads(a.manifest.read_text());stored=torch.load(manifest['checkpoint'],map_location='cpu',weights_only=True)
    model=MixedSolver(stored['model_config']).to('cuda:0').eval();model.load_state_dict(stored['model'],strict=True)
    files=Files();rows=[]
    for source in manifest['sources']:
        if source['group']=='replay' or source['split']=='development':continue
        if source['group']=='grasp' and source['source_id'] not in ('grasp_00','grasp_03','grasp_05'):continue
        data=files.get(source['encoded_path'],source['encoded_sha256'])
        native=files.get(source['path'],source['sha256'])
        for i in sorted({len(data['records'])//3,2*len(data['records'])//3}):
            record=data['records'][i];locator=record['locator']
            frame=native['samples'][locator['sample_index']]['frame'] if source['mode']=='contact' else native['frames'][locator['frame_index']]
            batch=pack_graphs([frame],'cuda:0');contact=None
            if source['mode']=='contact':contact,_,_=restore(batch.scene,native['samples'][locator['sample_index']]['contact_packet'])
            with torch.no_grad():
                predicted,_,_=predict(model,batch,final_latent=record['final_latent'].to('cuda:0'),readout_contact=contact)
                ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
                dt=frame['dt'];seed_v=model.direct_response.last_seed_velocity[...,:3]
                gravity=batch.scene.gravity.norm(dim=-1)
                if gravity.ndim:gravity=gravity[...,None]
                budget=6*((seed_v-batch.start.v).norm(dim=-1,keepdim=True)+gravity*dt+1e-6*batch.scene.length/dt)
                needed_v=batch.target.v-predicted.v;needed_x=batch.target.x-predicted.x
                impulse=needed_v[:,ids].norm(dim=-1)/budget[:,ids,0].clamp_min(1e-12)
                defect=(needed_x-.5*dt*needed_v)[:,ids].norm(dim=-1)/(.25*dt*budget[:,ids,0]).clamp_min(1e-12)
                rows.append(dict(group=source['group'],source=source['source_id'],time=frame['provenance']['time_start'],
                    impulse_outside_fraction=float((impulse>1).double().mean()),impulse_p90=float(torch.quantile(impulse,.9)),
                    defect_outside_fraction=float((defect>1).double().mean()),defect_p90=float(torch.quantile(defect,.9))))
    a.output.write_text(json.dumps(dict(samples=rows,scope='Raw desired correction versus a norm envelope, before the external contact map; not a task success certificate or a proof every direction inside the envelope is representable.'),indent=2)+'\n')
    for group in ('twist','grasp','bag'):
        selected=[r for r in rows if r['group']==group]
        print(group,{key:sum(r[key] for r in selected)/len(selected) for key in ('impulse_outside_fraction','defect_outside_fraction','impulse_p90','defect_p90')})


if __name__=='__main__':main()

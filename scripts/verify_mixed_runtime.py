"""New-model runtime checks: restart, reindexing, batching and solver isolation."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.data import State
from wp_vbd.mixed_state import MixedScene
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import load_sample,select,configure
from wp_vbd.runtime import CapturedStepper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/mixed_response_v1/shared.pt')
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/mixed_response_v1.json').read_text());configure(config)
    sys.modules['newton']=None
    p=torch.load(args.checkpoint,weights_only=True)
    config=p['config']
    model=MixedSolver(p['config']['model']).cuda().eval();model.load_state_dict(p['model'])
    scene,states=load_sample(ROOT/config['data_dir']/'mixed_00.npz');initial=select(states,slice(0,1))
    graph=CapturedStepper(model,scene,initial,config['dt'])
    with torch.no_grad():
        direct,d=model(scene,initial,config['dt'],force=torch.zeros_like(initial.x),torque=torch.zeros_like(initial.omega))
        replay,e=graph.step(initial)
        errors={key:float((getattr(direct,key)-getattr(replay,key)).abs().max()) for key in ('x','q','v','omega')}
        tolerance={'x':1e-6,'q':1e-6,'v':5e-5,'omega':5e-5}
        assert all(errors[k]<=tolerance[k] for k in errors),errors
        assert bool(d['accepted'].all()) and bool(e['accepted'].all())
        assert torch.equal(replay.x[:,~scene.movable],initial.x[:,~scene.movable])
        assert torch.equal(replay.q[:,~scene.movable],initial.q[:,~scene.movable])
        current=initial
        for _ in range(6):current,_=graph.step(current)
        buffer=io.BytesIO();torch.save({key:getattr(current,key).cpu() for key in ('x','q','v','omega')},buffer);buffer.seek(0)
        restored=torch.load(buffer,map_location='cuda',weights_only=True);restarted=State(*(restored[k] for k in ('x','q','v','omega')))
        for _ in range(6):
            current,_=graph.step(current);restarted,_=graph.step(restarted)
        restart=max(float((getattr(current,k)-getattr(restarted,k)).abs().max()) for k in ('x','q','v','omega'))
        assert restart<1e-7,restart
        order=torch.randperm(scene.n,device='cuda');inverse=torch.argsort(order)
        per_entity={'rest_x','rest_q','mass','movable','inertia','kind','object_id','body_com'}
        indices={'tets','triangles','bend_edges','joints','attachments'}
        values={}
        for key,value in scene.values.items():
            if key in per_entity:values[key]=value[order]
            elif key in indices:values[key]=torch.where(value>=0,inverse[value.clamp_min(0)],value)
            elif key=='site_owner':values[key]=inverse[value]
            else:values[key]=value
        shuffled=MixedScene(values,scene.metadata)
        state=State(*(getattr(initial,k)[:,order] for k in ('x','q','v','omega')))
        shuffled_result,valid=model(shuffled,state,config['dt'])
        permutation=float((shuffled_result.x[:,inverse]-direct.x).abs().max())
        assert bool(valid['accepted'].all()) and permutation<=2e-6,permutation
        batch=State(*(getattr(initial,k).repeat(2,1,1) for k in ('x','q','v','omega')))
        isolated,_=model(scene,batch,config['dt']);isolation=float((isolated.x[:1]-direct.x).abs().max())
        assert isolation<=2e-6,isolation
    report={'status':'PASS','architecture':model.architecture_id,'checkpoint_step':p['step'],'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'eager_cuda_replay_errors':errors,'eager_cuda_tolerances':tolerance,'snapshot_restart_max_error':restart,'entity_reindex_position_error':permutation,'batch_isolation_position_error':isolation,'fixed_position_and_quaternion_exact':True,'newton_import_blocked':True,'scope':'Stateless finite-elastic/regularized-friction mixed contract; no ALM/material-history or general self-contact claim'}
    out=args.report or ROOT/config['report_dir']/'runtime_verification.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

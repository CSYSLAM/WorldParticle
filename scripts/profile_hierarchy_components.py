"""Count full-scene metric actions made by separate vector components (CPU)."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import vector_response
from wp_vbd.mixed_experiment import configure,load_sample,select,controlled_start,external_inputs
from wp_vbd.mixed_solver import MixedSolver


def main():
    path=ROOT/'checkpoints/shared_hierarchy_v20/shared_strict.pt';stored=torch.load(path,weights_only=True,map_location='cpu')
    configure(stored['config']);sys.modules['newton']=None
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    original=vector_response.metric_action;calls=[]
    def measure(metric,columns):
        begin=time.perf_counter();result=original(metric,columns)
        calls.append({'scene_nodes':columns.shape[1],'nonzero_column_owners':int((columns.abs().sum((-1,-2))>0).sum()),'cpu_metric_action_seconds':time.perf_counter()-begin})
        return result
    vector_response.metric_action=measure;rows=[]
    try:
        for name in ('.local/coupling_v3/data/mixed_08.npz','.local/shared_multitype_reference_v20/softbody_train_512.npz'):
            scene,states=load_sample(ROOT/name,'cpu');current=controlled_start(scene,select(states,slice(60,61)),states,60)
            calls.clear();begin=time.perf_counter()
            with torch.no_grad():_,detail=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(60,61)))
            assert bool(detail['accepted'].all())
            rows.append({'dataset':name,'nodes':scene.n,'mobile_interaction_components':len(scene._vector_active_components),'unroll':model.config['unroll'],'full_scene_vector_projection_metric_calls':len(calls),'calls':list(calls),'cpu_forward_seconds':time.perf_counter()-begin})
    finally:vector_response.metric_action=original
    report={'status':'OPERATOR_CALL_COUNTS_MEASURED','checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'results':rows,'source_sha256':hashlib.sha256((ROOT/'src/wp_vbd/vector_response.py').read_bytes()).hexdigest(),'scope':'CPU diagnostic with unchanged model and equations; only this process temporarily wraps a call counter. Repeated full-scene actions on disjoint components identify a possible batching optimization. No GPU speedup, algebraic replacement equivalence or dynamics-quality improvement is asserted.'}
    output=ROOT/'reports/shared_hierarchy_v20/component_projection_profile.json';output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

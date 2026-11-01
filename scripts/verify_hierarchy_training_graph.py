"""Capture actual heterogeneous forward/backward without taking an update."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.heterogeneous_backbone import _Permutation,_TieAverage
from wp_vbd.mixed_experiment import configure,load_sample,TrainingGraph,scene_config,static_scene_fingerprint
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_state import MixedScene


def main():
    x=torch.randn(2,5,3,dtype=torch.float64,requires_grad=True);order=torch.tensor([[4,1,3,0,2],[2,4,1,3,0]])
    assert torch.autograd.gradcheck(lambda value:_Permutation.apply(value,order),(x,))
    sizes=torch.rand(2,5,1,dtype=torch.float64)+.1
    lower=torch.tensor([[0,0,2,2,4],[0,1,1,3,3]]);upper=torch.tensor([[2,2,4,4,5],[1,3,3,5,5]])
    assert torch.autograd.gradcheck(lambda value:_TieAverage.apply(value,sizes,lower,upper)[0],(x,))
    path=ROOT/'checkpoints/shared_hierarchy_v20/architecture_probe.pt';stored=torch.load(path,weights_only=True)
    configure(stored['config']);model=MixedSolver(stored['config']['model']).cuda();model.load_state_dict(stored['model'])
    for name,parameter in model.named_parameters():parameter.requires_grad_(name.startswith('protected_response.'))
    original={name:parameter.detach().clone() for name,parameter in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    names=['.local/coupling_v3/data/mixed_00.npz','.local/shared_multitype_reference_v20/softbody_train_512.npz','.local/qualified_windows_v20/cloth_train.npz','.local/qualified_windows_v20/rigid_train.npz','.local/refined_analytic_v16/analytic_cpu256_full.npz']
    rows=[];gradient_pointers=None
    for name in names:
        scene,states=load_sample(ROOT/name);fingerprint=static_scene_fingerprint(scene)
        carrier=MixedScene({key:value.clone() for key,value in scene.values.items()},scene.metadata)
        graph=TrainingGraph(model,carrier,states,scene_config(stored['config'],scene),optimizer)
        indices=torch.tensor([0],device='cuda');objective,accepted=graph.run(scene,states,indices)
        assert bool(accepted.all()) and bool(torch.isfinite(objective))
        assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
        pointers=[None if parameter.grad is None else parameter.grad.data_ptr() for parameter in model.parameters()]
        if gradient_pointers is not None:assert pointers==gradient_pointers
        gradient_pointers=pointers
        if scene.metadata.get('data_layout')=='teacher_queried_windows_v1':
            try:graph.run(scene,states,torch.tensor([2],device='cuda'))
            except ValueError as error:assert 'window boundary' in str(error)
            else:raise AssertionError('Unqualified boundary was sampled')
        assert static_scene_fingerprint(scene)==fingerprint
        rows.append({'dataset':name,'nodes':scene.n,'captured_forward_backward_accepted':True,'finite_gradients':True,'loss':float(objective),'source_static_values_unchanged':True})
        print(json.dumps(rows[-1]),flush=True)
        del graph,carrier,scene,states
        torch.cuda.empty_cache()
    assert all(torch.equal(parameter,original[name]) for name,parameter in model.named_parameters())
    report={'status':'PASS','checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'new_optimizer_updates':0,'frozen_selection_numerical_gradient_checks':True,'shared_gradient_buffers_across_topologies':True,'model_parameters_unchanged':True,'results':rows,'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('heterogeneous_backbone.py','hierarchical_response.py','vector_transport.py','mixed_experiment.py')},'scope':'First-order frozen-selection gradients and actual CUDA training graphs. No optimizer update or dynamics-quality acceptance.'}
    (ROOT/'reports/shared_hierarchy_v20/training_graph_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

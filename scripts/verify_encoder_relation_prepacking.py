"""Compare encoder entrance packing with the previous late-packing path."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import torch.utils.checkpoint as checkpoint_module
    import wp_vbd.hierarchical_response as hierarchical
    import wp_vbd.vector_response as vector
    from verify_protected_response import fixture
    from wp_vbd.data import State
    from wp_vbd.hierarchical_response import HierarchicalVectorResponse
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    results=[]
    for width in (32,648):
        torch.manual_seed(178)
        kwargs={'width':648,'hierarchy_heads':12,'hierarchy_encoder_layers':6,'hierarchy_decoder_layers':4} if width==648 else {}
        model=HierarchicalVectorResponse(**kwargs).to(torch.float64 if width==32 else torch.float32).train()
        model.compact_relations=True;model.hierarchy.compact_relations=True
        with torch.no_grad():
            for head in model.hierarchy.readout:head.weight.normal_(0,.01)
        early=copy.deepcopy(model);model.prepack_before_encode=False
        patterns=('all','sparse','mixed_batch','none','reactivated') if width==32 else ('sparse','mixed_batch')
        for component_batch in (False,True):
            for checkpointed in (False,True):
                for pattern in patterns:
                    scene,state,_,_,relation,_,baseline=fixture()
                    scene.object_id=torch.arange(scene.n)//6
                    scene.interaction_id=scene.object_id.clone();scene.topology_generation=0
                    if component_batch:
                        scene.kind[scene.kind==3]=2;scene.metadata['contract']='elastic_shape_contact_v33';scene.component_batch=True
                    original_layout=scene.layout
                    original_layout.relation_kind=torch.tensor([0,1,2,3,4,5,6,9,10,15])
                    original_layout.legacy_kind=torch.where(original_layout.relation_kind>6,6,original_layout.relation_kind)
                    relation=relation.expand(2,-1,-1).clone();relation[...,9:18].abs_()
                    state=State(*(v.expand(2,-1,-1).clone() for v in (state.x,state.q,state.v,state.omega)),history={'sentinel':torch.tensor([2.])})
                    baseline=baseline.expand(2,-1,-1,-1)
                    outputs=[[],[]];inputs=[[],[]];observations=[[],[]]
                    snapshots=[];expected=[]
                    for network in (model,early):
                        network.zero_grad(set_to_none=True);network.encoder_checkpointing=checkpointed;network.checkpoint_inputs_on_cpu=checkpointed
                    for step in range(2):
                        ids=torch.arange(10) if step==0 else torch.tensor([0,2,3,5,7,9])
                        incidence=original_layout.incidence[ids]
                        scene.layout=SimpleNamespace(incidence=incidence,relation_kind=original_layout.relation_kind[ids],legacy_kind=original_layout.legacy_kind[ids],
                            slots=tuple((torch.where(incidence[:,i]>=0)[0],incidence[incidence[:,i]>=0,i]) for i in range(incidence.shape[1])))
                        scene.topology_generation=step
                        values=relation[:,ids].clone();values[...,27]=1.
                        if pattern=='sparse':values[:,torch.arange(len(ids))%3!=0,27]=0.
                        if pattern=='mixed_batch':
                            values[0,::2,27]=0.;values[1,1::2,27]=0.
                        if pattern=='none':values[...,27]=0.
                        if pattern=='reactivated':values[...,27]=0.;values[:,-1:,27]=1.
                        expected.append(int(values[...,27].bool().any(0).sum()))
                        physical=torch.randn(2,scene.n,6,dtype=relation.dtype)*scene.dof
                        layout_before=scene.layout;components_before=scene.interaction_id.clone()
                        for branch,network in enumerate((model,early)):
                            tensors=[v.detach().clone().requires_grad_(True) for v in (state.x,state.q,state.v,state.omega,physical,baseline,values)]
                            inputs[branch].append(tensors)
                            normalize=vector.dimensionless_relations;checkpoint=checkpoint_module.checkpoint
                            def traced_normalize(current,relations,dt):
                                observations[branch].append({'normalization_rows':relations.shape[1]})
                                return normalize(current,relations,dt)
                            def traced_checkpoint(function,*values,**kwargs):
                                observations[branch].append({'checkpoint_relation_rows':values[-1].shape[1]})
                                return checkpoint(function,*values,**kwargs)
                            with patch.object(vector,'dimensionless_relations',traced_normalize),patch.object(hierarchical,'dimensionless_relations',traced_normalize),patch.object(checkpoint_module,'checkpoint',traced_checkpoint):
                                outputs[branch].append(network.encode(scene,State(*tensors[:4],history=state.history),*tensors[4:],.01))
                            assert scene.layout is layout_before and torch.equal(scene.interaction_id,components_before)
                        snapshots.append((scene.layout,scene.layout.incidence.clone()))
                    scene.layout=SimpleNamespace(incidence=original_layout.incidence[:0],relation_kind=original_layout.relation_kind[:0],slots=())
                    scene.interaction_id=torch.arange(scene.n);scene.topology_generation=99
                    for branch in range(2):sum(h.square().sum()+f.square().sum() for h,f in outputs[branch]).backward()
                    for old,incidence in snapshots:assert torch.equal(old.incidence,incidence)
                    assert torch.equal(state.history['sentinel'],torch.tensor([2.]))
                    maxima={'output':0.,'input_gradient':0.,'parameter_gradient':0.};bitexact=True;gradient_slots=0
                    def compare(a,b,key):
                        nonlocal bitexact
                        assert (a is None)==(b is None),key
                        if a is None:return
                        assert torch.isfinite(a).all() and torch.isfinite(b).all(),key
                        torch.testing.assert_close(a,b,rtol=1e-10 if width==32 else 2e-5,atol=1e-11 if width==32 else 2e-6,msg=key)
                        bitexact &= torch.equal(a,b)
                        if a.numel():maxima[key]=max(maxima[key],float((a-b).abs().max()))
                    for a,b in zip(outputs[0],outputs[1]):
                        for x,y in zip(a,b):compare(x.detach(),y.detach(),'output')
                    for a,b in zip(inputs[0],inputs[1]):
                        for x,y in zip(a,b):compare(x.grad,y.grad,'input_gradient')
                    for (name,a),(other,b) in zip(model.named_parameters(),early.named_parameters()):
                        assert name==other;gradient_slots+=1;compare(a.grad,b.grad,'parameter_gradient')
                    normalized=[o['normalization_rows'] for o in observations[1] if 'normalization_rows' in o]
                    stored=[o['checkpoint_relation_rows'] for o in observations[1] if 'checkpoint_relation_rows' in o]
                    assert normalized==[n for n in expected for _ in range(2)]
                    assert stored==(expected if checkpointed else [])
                    results.append({'width':width,'component_batch':component_batch,'checkpointed':checkpointed,'pattern':pattern,
                        'physical_relation_counts':[10,6],'active_neural_relation_counts':expected,'normalization_rows':normalized,
                        'checkpoint_relation_rows':stored,'maximum_differences':maxima,'outputs_and_input_parameter_gradients_bitexact':bitexact,
                        'parameter_gradient_slots':gradient_slots,'physical_topology_and_history_unchanged':True,'later_source_topology_mutated_before_backward':True})
                    del outputs,inputs,tensors
                    model.zero_grad(set_to_none=True);early.zero_grad(set_to_none=True);gc.collect()
        del model,early;gc.collect()
    paths=[ROOT/'src/wp_vbd/hierarchical_response.py',Path(__file__)]
    report={'status':'ENCODER_ENTRANCE_RELATION_PACKING_CPU_EQUIVALENCE_PASS','cases':results,'case_count':len(results),
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'scope':'Previous late packing versus entrance packing for both encoder branches,32/648 widths, empty/changing/batched activity, physical component batching and recomputation after live topology replacement. Observed normalization/checkpoint input sizes. Not a dense official scene, CUDA, training or realtime admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

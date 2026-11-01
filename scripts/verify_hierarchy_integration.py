"""Check the augmented response against v19, units and independent operators."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs
from wp_vbd.hierarchical_response import HierarchicalVectorResponse
import verify_vector_response as checks


def main():
    torch.set_num_threads(2);torch.manual_seed(722)
    old=torch.load(ROOT/'checkpoints/shared_vector_v19/shared_strict.pt',weights_only=True,map_location='cpu')
    probe_path=ROOT/'checkpoints/shared_hierarchy_v20/architecture_probe.pt';probe=torch.load(probe_path,weights_only=True,map_location='cpu')
    baseline=MixedSolver(old['config']['model']).eval();baseline.load_state_dict(old['model'])
    model=MixedSolver(probe['config']['model']).eval();model.load_state_dict(probe['model'])
    paths=[ROOT/row['path'] for row in json.loads((ROOT/'reports/shared_vector_v19/data_manifest.json').read_text())['scenes'] if row['split']=='validation']
    paths.append(ROOT/'.local/shared_multitype_reference_v20/softbody_train_512.npz')
    rows=[]
    for path in paths:
        scene,states=load_sample(path,'cpu')
        for step in (0,60):
            state=controlled_start(scene,select(states,slice(step,step+1)),states,step);saved=state.clone()
            with torch.no_grad():
                before,bd=baseline(scene,state,scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
                after,ad=model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
            errors={key:float((getattr(before,key)-getattr(after,key)).abs().max()) for key in ('x','q','v','omega')}
            assert all(error==0 for error in errors.values()),(str(path),step,errors)
            assert bool(bd['accepted'].all())==bool(ad['accepted'].all())
            if state.history is not None:
                assert all(torch.equal(after.history[key],before.history[key]) and torch.equal(state.history[key],saved.history[key]) for key in state.history)
            rows.append({'dataset':str(path.relative_to(ROOT)),'step':step,'nodes':scene.n,'accepted':bool(ad['accepted'].all()),'zero_hierarchy_state_history_bitexact':True,'errors':errors})
        if len(rows)==2:
            predicted,_=model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(60,61)))
            predicted.x.square().sum().backward()
            initial_gradient=sum(float(parameter.grad.norm()) for parameter in model.protected_response.hierarchy.readout.parameters() if parameter.grad is not None)
            assert initial_gradient>0,initial_gradient
    # Exercise nonzero hierarchy weights on the independent frozen-metric
    # oracle, including a unit transform derived from physical mass/inertia.
    original_fixture=checks.fixture
    def fixture():
        values=original_fixture();scene=values[0]
        scene.object_id=torch.cat((torch.zeros(6,dtype=torch.long),torch.ones(6,dtype=torch.long)))
        scene.interaction_id=scene.object_id.clone()
        return values
    class NonzeroHierarchy(HierarchicalVectorResponse):
        def __init__(self):
            super().__init__()
            with torch.no_grad():
                for layer in self.hierarchy.readout:layer.weight.normal_(0,.01)
                self.transport.gain.bias.fill_(.1)
    checks.fixture=fixture;checks.VectorInverseResponse=NonzeroHierarchy
    units=checks.unit_checks();response=checks.response_checks()
    result={'status':'PASS','checkpoint_sha256':hashlib.sha256(probe_path.read_bytes()).hexdigest(),'actual_integration':rows,'initial_hierarchy_readout_gradient_norm':initial_gradient,'units_with_nonzero_hierarchy':units,'response_with_nonzero_hierarchy':response,'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('mixed_solver.py','vector_response.py','vector_ports.py','heterogeneous_backbone.py','hierarchical_response.py','vector_transport.py')},'scope':'CPU integration/operator admission for the existing physical contracts. New reserved contact/joint/coupling kinds remain synthetic network interfaces only.'}
    output=ROOT/'reports/shared_hierarchy_v20/integration_cpu.json';output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Actual large/mixed topology eager, CUDA replay and backward checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.mixed_experiment import configure,load_sample,select,controlled_start,external_inputs
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_hierarchy_v20/architecture_probe.pt')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/shared_hierarchy_v20/runtime_initial.json')
    args=parser.parse_args();stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu');configure(stored['config']);sys.modules['newton']=None
    model=MixedSolver(stored['config']['model']).cuda().eval();model.load_state_dict(stored['model'])
    paths=['.local/coupling_v3/data/mixed_08.npz','.local/shared_multitype_reference_v20/softbody_train_512.npz','.local/shared_multitype_reference_v20/cloth_train_2048.npz','.local/shared_multitype_reference_v20/rigid_train_8.npz','.local/refined_analytic_v16/analytic_cpu256_full.npz']
    rows=[]
    for name in paths:
        scene,states=load_sample(ROOT/name);dt=scene.metadata['dt'];current=controlled_start(scene,select(states,slice(60,61)),states,60);saved=current.clone();inputs=external_inputs(states,slice(60,61))
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():eager,ed=model(scene,current,dt,**inputs)
        assert bool(ed['accepted'].all()),name
        graph=CapturedStepper(model,scene,current,dt)
        captured,diagnostic=graph.step(current,**inputs)
        error=max(float((getattr(eager,key)-getattr(captured,key)).abs().max())*(dt if key in ('v','omega') else 1) for key in ('x','q','v','omega'))
        assert bool(diagnostic['accepted'].all()) and error<3e-6,(name,error)
        again,_=graph.step(saved,**inputs)
        assert all(torch.equal(getattr(captured,key),getattr(again,key)) for key in ('x','q','v','omega'))
        if current.history is not None:assert all(torch.equal(current.history[key],saved.history[key]) and torch.equal(captured.history[key],again.history[key]) for key in current.history)
        model.zero_grad(set_to_none=True)
        predicted,_=model(scene,current,dt,**inputs)
        predicted.x.square().sum().backward()
        finite=all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None);assert finite,name
        gradient=sum(float(parameter.grad.double().norm()) for parameter in model.protected_response.hierarchy.parameters() if parameter.grad is not None)
        rows.append({'dataset':name,'nodes':scene.n,'relations':len(scene.layout.incidence),'cuda_eager_scaled_error':error,'restart_exact':True,'finite_backward':finite,'hierarchy_gradient_norm':gradient,'maximum_super_tokens_observed':max(c.coarse_count for c in next(iter(scene._hierarchy_plans.values())).components),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
        print(json.dumps(rows[-1]),flush=True)
        del graph,eager,ed,captured,diagnostic,again,predicted,current,saved,scene,states
        model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    result={'status':'PASS','architecture':model.architecture_id,'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'newton_import_blocked':True,'results':rows,'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('mixed_solver.py','vector_response.py','vector_ports.py','heterogeneous_backbone.py','hierarchical_response.py','vector_transport.py','unified_graph.py','runtime.py')},'scope':'Runtime topology fixtures only. Unqualified reference episodes supply current input snapshots, never supervisory labels or a dynamics-accuracy claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

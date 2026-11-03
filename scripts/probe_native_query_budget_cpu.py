"""Change only the fresh collision-query budget at one saved accepted state."""
import argparse
from copy import deepcopy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--adaptive',action='store_true');args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.elastic_rod_configuration import decode_configuration
    from wp_vbd.reference_tape import arrays
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in query-budget experiment')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD in query-budget experiment')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    with np.load(args.snapshot,allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']));native={k[8:]:archive[k].copy() for k in archive.files if k.startswith('native__')};history={k[9:]:archive[k].copy() for k in archive.files if k.startswith('history__')}
    assert meta['schema']=='causal_native_failure_snapshot_v272' and meta['physical_steps']==204 and not meta['asset']['mesh_sha256']
    assert meta['source_builder_sha256']==digest(ROOT/'src/wp_vbd/native_assets.py')
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt';assert digest(checkpoint)==meta['checkpoint_sha256'];stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    source=None;results=[]
    def portable(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
        if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [portable(v) for v in value]
        return value
    for budget in (.02,.04,.08):
        spec=deepcopy(meta['asset']['resolved_spec']);spec['simulation']['motion_budget']=.02 if args.adaptive else budget
        spec.update(_directory=str(ROOT/'assets/live'),_asset_file=meta['asset']['asset_file'],_asset_sha256=meta['asset']['asset_sha256'])
        model,configuration,provenance=build(spec,newton,wp,device='cpu');current=arrays(model)
        if source is None:source=current
        else:assert current.keys()==source.keys() and all(np.array_equal(v,source[k]) for k,v in current.items())
        assert decode_configuration(configuration)==decode_configuration(meta['native_solver_configuration'])
        network=MixedSolver(model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton)).eval();network.load_state_dict(stored['model'])
        scene,runtime=prepare(network,model,configuration,provenance,wp,newton,'cpu',learned=False)
        incoming=model.state();outgoing=model.state();control=model.control()
        for key,value in native.items():wp.to_torch(getattr(incoming,key)).copy_(torch.from_numpy(value))
        assert runtime.history.keys()==history.keys()
        runtime.history={key:torch.from_numpy(value).clone() for key,value in history.items()};runtime.steps=204
        if args.adaptive:
            from wp_vbd.query_budget import QueryBudgetBank
            runtime.query_budget_policy=QueryBudgetBank(runtime,budget)
        initial_out={key:wp.to_torch(getattr(outgoing,key)).clone() for key in native};failure=None
        try:incoming.clear_forces();runtime.step(incoming,outgoing,control,None,meta['physical_dt'])
        except RuntimeError as error:failure=str(error)
        keys=('accepted','finite','predictor_motion_valid','predictor_physics_domain_valid','predictor_maximum_surface_travel','final_physics_domain_valid','geometric_step_domain_valid')
        diagnostic={key:portable(runtime.last_diagnostic[key]) for key in keys if key in (runtime.last_diagnostic or {})}
        if failure is not None:
            assert runtime.steps==204 and all(torch.equal(torch.from_numpy(history[k]),v) for k,v in runtime.history.items())
            assert all(torch.equal(initial_out[k],wp.to_torch(getattr(outgoing,k))) for k in native)
        else:assert runtime.steps==205
        assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
        result={'motion_budget_m':budget,'failure':failure,'diagnostic':diagnostic,'physical_steps_after_attempt':runtime.steps,
            'all_static_numeric_fields_bitwise_equal':len(current),'actual_fresh_geometry_queries':runtime.oracle.queries,
            'self_query_radius_m':runtime.oracle.self_query.query_radius,'self_snapshot_motion_budget_m':runtime.oracle.self_snapshot.motion_budget if runtime.oracle.self_snapshot is not None else None,
            'actual_rigid_shape_query_padding_m':float((runtime.oracle.query_model.shape_gap.numpy()-model.shape_gap.numpy()).min()),
            'rigid_candidate_rows':runtime.last_diagnostic['contacts'] if runtime.last_diagnostic else None,'native_materials_and_solver_configuration_unchanged':True,
            'adaptive_policy':runtime.query_budget_policy.report() if args.adaptive else {'enabled':False}}
        if args.adaptive:
            trace=result['adaptive_policy']['physical_step_attempts'];assert len(trace)==1
            assert result['actual_fresh_geometry_queries']==(0 if budget==.02 else 1)
            assert trace[0]['selected_motion_budget_m']==(None if budget==.02 else .04)
        results.append(result);print(json.dumps(result),flush=True)
    assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_SAME_CAUSAL_STATE_WITH_REBUILT_GEOMETRY_QUERY_BUDGETS_CPU_MEASURED','adaptive':args.adaptive,'cases':results,
        'causal_snapshot_sha256':digest(args.snapshot),'checkpoint_sha256':digest(checkpoint),'full_vbd_prediction_calls':calls,
        'new_optimizer_updates':0,'new_training_admissions':0,'new_GPU_jobs':0,'script_sha256':digest(Path(__file__)),
        'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual accepted step204 native state and all histories held fixed; construct fresh complete query pipelines at each explicit motion budget. No acceptance flag, path certificate, material, h, K or history relaxation. Single physical-step experiment, not long stability, adaptive policy or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

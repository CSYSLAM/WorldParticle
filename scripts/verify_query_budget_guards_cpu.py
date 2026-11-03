"""Actual causal-state query-budget refusal and no-commit checks."""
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.query_budget import QueryBudgetBank
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in query guard verification')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD in query guard verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    snapshot=ROOT/'reports/native_predictor_v272/causal_rejection_cpu.snapshot.npz'
    with np.load(snapshot,allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']));native={k[8:]:archive[k].copy() for k in archive.files if k.startswith('native__')};history={k[9:]:torch.from_numpy(archive[k].copy()) for k in archive.files if k.startswith('history__')}
    stored=torch.load(ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt',weights_only=True,map_location='cpu');refused=[]
    def restore():
        spec=deepcopy(meta['asset']['resolved_spec']);spec.update(_directory=str(ROOT/'assets/live'),_asset_file=meta['asset']['asset_file'],_asset_sha256=meta['asset']['asset_sha256'])
        model,configuration,provenance=build(spec,newton,wp,device='cpu')
        network=MixedSolver(model_configuration(stored['config']['model'],model,.02,newton)).eval();network.load_state_dict(stored['model'])
        scene,runtime=prepare(network,model,configuration,provenance,wp,newton,'cpu',learned=False);incoming=model.state();outgoing=model.state()
        for key,value in native.items():wp.to_torch(getattr(incoming,key)).copy_(torch.from_numpy(value))
        runtime.history={k:v.clone() for k,v in history.items()};runtime.steps=204
        return model,runtime,incoming,outgoing
    model,runtime,incoming,outgoing=restore()
    def reject(name,call):
        try:call()
        except (ValueError,RuntimeError) as error:refused.append({'case':name,'failure':str(error)})
        else:raise AssertionError('Unsafe query policy accepted: '+name)
    for maximum in (.01,float('inf'),float('nan')):reject('invalid_maximum_'+str(maximum),lambda maximum=maximum:QueryBudgetBank(runtime,maximum))
    runtime.network.train();reject('training_policy',lambda:QueryBudgetBank(runtime,.04));runtime.network.eval()
    runtime._coupling_active=True;reject('external_iteration_restart_coupling',lambda:QueryBudgetBank(runtime,.04));runtime._coupling_active=False
    checks=[]
    for kind in ('over_maximum_motion','mutated_envelope_during_K'):
        model,runtime,incoming,outgoing=restore();runtime.query_budget_policy=QueryBudgetBank(runtime,.08)
        if kind=='over_maximum_motion':wp.to_torch(incoming.body_qd)[0,0]=100.
        else:
            def mutate(*unused):runtime.oracle.motion_budget*=2
            handle=runtime.network.register_forward_pre_hook(mutate)
        before_in={k:wp.to_torch(getattr(incoming,k)).clone() for k in native};before_out={k:wp.to_torch(getattr(outgoing,k)).clone() for k in native}
        reject(kind,lambda:runtime.step(incoming,outgoing,model.control(),None,meta['physical_dt']))
        if kind!='over_maximum_motion':handle.remove()
        assert runtime.steps==204 and all(torch.equal(v,runtime.history[k]) for k,v in history.items())
        assert all(torch.equal(v,wp.to_torch(getattr(incoming,k))) for k,v in before_in.items()) and all(torch.equal(v,wp.to_torch(getattr(outgoing,k))) for k,v in before_out.items())
        assert all(torch.equal(v,runtime.network.state_dict()[k]) for k,v in stored['model'].items())
        policy=runtime.query_budget_policy.report();assert len(policy['physical_step_attempts'])==1 and not policy['physical_step_attempts'][0]['physical_step_accepted']
        assert policy['actual_native_geometry_queries']==(0 if kind=='over_maximum_motion' else 1)
        checks.append({'case':kind,'native_input_output_history_clock_and_weights_unchanged':True,'actual_query_attempts':policy['actual_native_geometry_queries']})
    assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_QUERY_BUDGET_CAP_FROZEN_ENVELOPE_AND_NO_COMMIT_GUARDS_CPU_VERIFIED','refusals':refused,'causal_state_checks':checks,
        'causal_snapshot_sha256':digest(snapshot),'full_vbd_prediction_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,'new_GPU_jobs':0,
        'script_sha256':digest(Path(__file__)),'implementation_sha256':digest(ROOT/'src/wp_vbd/query_budget.py'),
        'scope':'Actual failed-frame state, invalid configuration guards and explicit velocity/envelope corruption canaries. Query/state/history commits are checked directly. Canaries are negative tests, not CUDA, all-geometry or long-trajectory certificates.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Replay a real rejection and save its causal native state and complete history."""
import argparse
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
    if args.report.exists() or args.report.with_suffix('.snapshot.npz').exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import read,build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd import elastic_rod_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in causal failure replay')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD in causal failure replay')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    asset=ROOT/'assets/live/native_five_families.json';overrides=['objects.1.material.mu=1000','objects.1.material.lambda=1000','simulation.dt=0.016666666666666666','simulation.substeps=1']
    model,configuration,provenance=build(read(asset,overrides),newton,wp,device='cpu')
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver(model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton)).eval();network.load_state_dict(stored['model'])
    scene,runtime=prepare(network,model,configuration,provenance,wp,newton,'cpu',learned=False)
    incoming=model.state();outgoing=model.state();control=model.control();names=('particle_q','particle_qd','body_q','body_qd')
    observer_path=ROOT/'reports/native_timestep_v268/full5s/physical_dt60_300frames_cpu.npz'
    with np.load(observer_path,allow_pickle=False) as archive:observer={k:archive[k].copy() for k in ('particle_q','body_q')}
    def arrays(state):return {name:getattr(state,name).numpy().copy() for name in names}
    failure=None;before_history=None
    for _ in range(300):
        incoming.clear_forces();before_in=arrays(incoming);before_out=arrays(outgoing);before_history={k:v.detach().clone() for k,v in runtime.history.items()};before_steps=runtime.steps
        try:runtime.step(incoming,outgoing,control,None,provenance['dt'])
        except RuntimeError as error:failure=str(error);break
        incoming,outgoing=outgoing,incoming
        for key in observer:assert np.array_equal(getattr(incoming,key).numpy(),observer[key][runtime.steps])
    assert failure is not None and before_steps==runtime.steps==204
    assert all(np.array_equal(before_in[k],v) for k,v in arrays(incoming).items())
    assert all(np.array_equal(before_out[k],v) for k,v in arrays(outgoing).items())
    assert all(torch.equal(v,runtime.history[k]) for k,v in before_history.items())
    state=runtime.read(incoming);zero=torch.zeros_like(state.x)
    tx,tq=predictor(scene,state,provenance['dt'],zero,zero)
    from wp_vbd.data import State
    forecast=State(tx,tq,state.v,state.omega);motion_valid,travel=runtime.oracle.motion(state,forecast)
    history=physics.selected_history
    domain={'composed':physics.predictor_domain(scene,state,forecast,network.config,dt=provenance['dt']),
        'elastic_and_self':physics.elastic.predictor_domain(scene,history(state,physics.surface.HISTORY_KEYS),forecast,network.config,dt=provenance['dt']),
        'rod':physics.rod.predictor_domain(scene,history(state,physics.rod.HISTORY_KEYS),forecast,network.config,dt=provenance['dt']),
        'finite_joint':physics.surface.joints.predictor_domain(scene,state,forecast,network.config,dt=provenance['dt'])}
    def portable(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
        if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [portable(v) for v in value]
        return value
    keys=('accepted','finite','predictor_motion_valid','predictor_physics_domain_valid','predictor_maximum_surface_travel','final_physics_domain_valid','geometric_step_domain_valid','contact_motion_domain_valid')
    diagnostics={key:portable(runtime.last_diagnostic[key]) for key in keys if key in runtime.last_diagnostic}
    snapshot=args.report.with_suffix('.snapshot.npz');args.report.parent.mkdir(parents=True,exist_ok=True)
    metadata={'schema':'causal_native_failure_snapshot_v272','asset':provenance,'native_solver_configuration':configuration,
        'model_configuration':network.config,'checkpoint_sha256':digest(checkpoint),'physical_steps':runtime.steps,'physical_dt':provenance['dt'],
        'source_builder_sha256':digest(ROOT/'src/wp_vbd/native_assets.py'),'script_sha256':digest(Path(__file__))}
    np.savez_compressed(snapshot,metadata=json.dumps(metadata),**{'native__'+k:v for k,v in before_in.items()},**{'history__'+k:v.numpy() for k,v in before_history.items()})
    assert calls=={'construct':0,'step':0} and all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
    result={'status':'ACTUAL_DT60_PHYSICAL_REJECTION_CAUSAL_STATE_AND_DOMAIN_GATES_REPLAYED_CPU','failure':failure,
        'physical_steps_before_rejection':runtime.steps,'all204_native_positions_bitwise_equal_to_previous_control':True,
        'native_input_output_history_and_clock_unchanged_by_rejection':True,'diagnostic':diagnostics,
        'independently_recomputed_forecast_motion_valid':portable(motion_valid),'maximum_forecast_surface_travel_m':float(travel.max()),
        'largest_forecast_entity':int(travel.argmax()),'actual_motion_budget_m':runtime.oracle.motion_budget,
        'independently_recomputed_forecast_domains':portable(domain),'causal_snapshot':str(snapshot),'causal_snapshot_sha256':digest(snapshot),
        'old_control_observer_recording_sha256':digest(observer_path),'teacher_trajectory_reads_during_prediction':0,
        'observer_recording_reads_not_used_as_model_input':1,'full_vbd_prediction_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual physical-only replay from authored initial state; old prediction recording is an observer only. Save the last accepted native state and every history tensor for controlled single-step diagnostics. No gate relaxation, new admissible policy, training or realtime claim.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('status','diagnostic','maximum_forecast_surface_travel_m','independently_recomputed_forecast_domains')},indent=2))


if __name__=='__main__':main()

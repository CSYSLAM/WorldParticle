"""Locate CPU costs in actual authored inference; this is not a live FPS test."""
import argparse
import cProfile
import functools
import hashlib
import json
import os
from pathlib import Path
import pstats
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',type=Path,default=ROOT/'assets/live/native_five_families.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt')
    parser.add_argument('--set',action='append',default=[],dest='overrides');parser.add_argument('--physics-only',action='store_true')
    parser.add_argument('--warmup',type=int,default=2);parser.add_argument('--steps',type=int,default=6)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.steps<1 or args.warmup<0:parser.error('Positive profile steps and nonnegative warmup required')
    if args.report.exists() or args.report.with_suffix('.pstats').exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import read,build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD construction during inference profile')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step during inference profile')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    model,configuration,provenance=build(read(args.asset,args.overrides),newton,wp,device='cpu')
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver(model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton)).eval();network.load_state_dict(stored['model'])
    scene,solver=prepare(network,model,configuration,provenance,wp,newton,'cpu',learned=not args.physics_only)
    incoming=model.state();outgoing=model.state();control=model.control();count={'calls':0,'seconds':0.};began=[]
    def before(*unused):began.append(time.perf_counter())
    def after(*unused):count['calls']+=1;count['seconds']+=time.perf_counter()-began.pop()
    first=network.protected_response.register_forward_pre_hook(before);last=network.protected_response.register_forward_hook(after)
    def advance():
        nonlocal incoming,outgoing
        incoming.clear_forces();solver.step(incoming,outgoing,control,None,provenance['dt']);incoming,outgoing=outgoing,incoming
    with torch.no_grad():
        for _ in range(args.warmup):advance()
        count.update(calls=0,seconds=0.);profiler=cProfile.Profile();started=time.perf_counter();profiler.enable()
        try:
            for _ in range(args.steps):advance()
        finally:profiler.disable()
    elapsed=time.perf_counter()-started;first.remove();last.remove()
    assert count['calls']==(0 if args.physics_only else 4*args.steps) and calls=={'construct':0,'step':0}
    assert all(torch.equal(value,network.state_dict()[key]) for key,value in stored['model'].items())
    assert all(np.isfinite(value.numpy()).all() for value in (incoming.particle_q,incoming.body_q) if value is not None)
    stats=pstats.Stats(profiler)
    ranked=sorted(stats.stats.items(),key=lambda entry:entry[1][3],reverse=True)
    def row(entry):
        key,value=entry
        return {'function':f'{key[0]}:{key[1]}:{key[2]}','primitive_calls':value[0],'calls':value[1],
                'self_seconds':value[2],'cumulative_seconds':value[3]}
    result={'status':'ACTUAL_NATIVE_ASSET_CPU_PROFILE_RECORDED','asset':provenance,'physics_only':args.physics_only,
        'warmup_physical_steps':args.warmup,'profiled_physical_steps':args.steps,'physical_seconds':args.steps*provenance['dt'],
        'profiled_wall_seconds':elapsed,'profiled_neural_calls':count['calls'],'profiled_neural_seconds':count['seconds'],
        'top_cumulative':[row(entry) for entry in ranked[:60]],
        'top_self':[row(entry) for entry in sorted(stats.stats.items(),key=lambda entry:entry[1][2],reverse=True)[:40]],
        'all_model_tensors_unchanged':True,'checkpoint_sha256':digest(args.checkpoint),'full_vbd_prediction_calls':calls,
        'teacher_trajectory_reads':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'cProfile and module timing hooks instrument actual short CPU inference after warmup. Startup/model loading/rendering excluded; profiler and concurrent-host overhead apply. No isolated realtime, CUDA or complete-trajectory physics claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);profiler.dump_stats(args.report.with_suffix('.pstats'))
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','profiled_wall_seconds','profiled_neural_calls','profiled_neural_seconds')},indent=2))


if __name__=='__main__':main()

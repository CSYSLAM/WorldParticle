"""Actual native rollout equality and unprofiled CPU timing for merit geometry."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import types

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=60);parser.add_argument('--warmup',type=int,default=4)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt')
    parser.add_argument('--comparison',choices=('distance','completed-rays','rod-jacobian'),default='distance')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if args.steps<1 or args.warmup<0:parser.error('Positive steps and nonnegative warmup required')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import read,build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import self_contact_refresh as refresh
    from wp_vbd import rigid_contact_solver as rigid
    from wp_vbd import rod_contact_system as rods
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD construction in native performance verification')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in native performance verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu');optimized=refresh.distances;results=[];optimized_choose=rigid.choose
    legacy_source=subprocess.check_output(['git','show','d6b60fa:src/wp_vbd/rigid_contact_solver.py'],cwd=ROOT)
    legacy_solver=types.ModuleType('wp_vbd._committed_rigid_solver');sys.modules[legacy_solver.__name__]=legacy_solver
    exec(compile(legacy_source,'committed_rigid_solver.py','exec'),legacy_solver.__dict__)
    optimized_rod=rods.evaluate
    rod_source=subprocess.check_output(['git','show','dcadecc:src/wp_vbd/rod_rows.py'],cwd=ROOT)
    legacy_rod=types.ModuleType('wp_vbd._committed_native_rod');sys.modules[legacy_rod.__name__]=legacy_rod
    exec(compile(rod_source,'committed_native_rod.py','exec'),legacy_rod.__dict__)
    def legacy(snapshot,state):return refresh.fields(snapshot,state)[2]
    for learned in (True,False):
        controls=[]
        # Alternate order between controls; this remains a short shared-host
        # timing experiment, not an isolated performance certification.
        variants={'distance':('full_geometry','distance_only'),'completed-rays':('full_rays','completed_rays'),
            'rod-jacobian':('six_pass_rod','batched_rod')}[args.comparison]
        for mode in (variants if learned else variants[::-1]):
            refresh.distances=legacy if mode=='full_geometry' else optimized
            rigid.choose=legacy_solver.choose if mode=='full_rays' else optimized_choose
            rods.evaluate=legacy_rod.evaluate if mode=='six_pass_rod' else optimized_rod
            model,configuration,provenance=build(read(ROOT/'assets/live/native_five_families.json',
                ['objects.1.material.mu=1000','objects.1.material.lambda=1000']),newton,wp,device='cpu')
            network=MixedSolver(model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton)).eval();network.load_state_dict(stored['model'])
            scene,solver=prepare(network,model,configuration,provenance,wp,newton,'cpu',learned=learned)
            incoming=model.state();outgoing=model.state();control=model.control();states=[];count={'calls':0,'merit_distance':0}
            hook=network.protected_response.register_forward_hook(lambda *unused:count.__setitem__('calls',count['calls']+1))
            target=refresh.distances
            def counted(snapshot,state):count['merit_distance']+=1;return target(snapshot,state)
            refresh.distances=counted
            def advance():
                nonlocal incoming,outgoing
                incoming.clear_forces();solver.step(incoming,outgoing,control,None,provenance['dt']);incoming,outgoing=outgoing,incoming
            with torch.no_grad():
                for _ in range(args.warmup):advance()
                count.update(calls=0,merit_distance=0);started=time.perf_counter()
                for _ in range(args.steps):
                    advance();states.append({name:getattr(incoming,name).numpy().copy() for name in ('particle_q','particle_qd','body_q','body_qd')})
                elapsed=time.perf_counter()-started
            hook.remove();assert count['calls']==(4*args.steps if learned else 0) and count['merit_distance']>0
            assert all(torch.equal(value,network.state_dict()[key]) for key,value in stored['model'].items())
            history={key:value.detach().clone() for key,value in solver.history.items()}
            print(json.dumps({'learned':learned,'mode':mode,'steps':args.steps,'seconds':elapsed,'calls':count}),flush=True)
            controls.append((mode,elapsed,states,history,count.copy()))
        first,second=controls
        for before,after in zip(first[2],second[2]):
            for name in before:assert np.array_equal(before[name],after[name]),name
        assert first[3].keys()==second[3].keys() and all(torch.equal(first[3][key],second[3][key]) for key in first[3])
        assert first[4]['calls']==second[4]['calls']
        if args.comparison in ('distance','rod-jacobian'):assert first[4]==second[4]
        times={row[0]:row[1] for row in controls}
        results.append({'learned':learned,'measured_physical_steps':args.steps,'physical_seconds':args.steps*provenance['dt'],
            'wall_seconds':times,'measured_speedup':times[variants[0]]/times[variants[1]],
            'all_native_states_bitwise_equal':True,'all_accepted_history_tensors_bitwise_equal':True,
            'all_model_tensors_unchanged':True,'actual_calls_per_variant':{row[0]:row[4] for row in controls}})
    refresh.distances=optimized;rigid.choose=optimized_choose;rods.evaluate=optimized_rod;assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_NATIVE_NEURAL_AND_PHYSICAL_PERFORMANCE_EQUALITY_CPU_VERIFIED','device':'cpu','comparison':args.comparison,
        'legacy_full_ray_source_sha256':hashlib.sha256(legacy_source).hexdigest(),'legacy_full_ray_commit':'d6b60fa',
        'legacy_rod_source_sha256':hashlib.sha256(rod_source).hexdigest(),'legacy_rod_commit':'dcadecc',
        'checkpoint_sha256':digest(args.checkpoint),'warmup_substeps':args.warmup,'results':results,
        'full_vbd_prediction_calls':calls,'teacher_trajectory_reads':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'implementation_sha256':{name:digest(ROOT/'src/wp_vbd'/name) for name in ('self_contact_geometry.py','self_contact_refresh.py','rigid_contact_solver.py','rod_rows.py')},
        'scope':'Unprofiled actual short CPU rollouts of identical static assets and weights, including active rod contact. Native positions/velocities and accepted histories are bitwise equal. Shared host, one timing sample per control, initial trajectory only; no CUDA/long-rollout/realtime or broad material-generalization acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

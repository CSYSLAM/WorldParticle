"""Offline numerical-budget study at fixed mixed assets, inputs and timestep.

Native VBD is used only in the explicitly marked reference phase. The model
phase forbids complete VBD and runs independent native rollouts for each K.
This diagnostic does not change the production K or admit any training data.
"""
import argparse
import functools
import hashlib
import inspect
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NEWTON=Path('/home/oem/code/engine/newton')
sys.path[:0]=[str(ROOT/'src'),str(NEWTON)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--iterations',type=int,nargs='+',default=[5,10,20,40,80,160])
    parser.add_argument('--rounds',type=int,nargs='+',default=[1,2,4,8,16])
    parser.add_argument('--refresh-self-geometry',action='store_true')
    parser.add_argument('--reciprocal-reference-topology',action='store_true',
                        help='Explicit offline source-profile counterfactual; the learned physics stays unchanged')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.steps<=0 or not args.iterations or not args.rounds or min(args.iterations+args.rounds)<=0:
        parser.error('Positive complete budgets required')
    if 10 not in args.iterations or 4 not in args.rounds:
        parser.error('Include the original native10 and production K4 budgets')
    if len(set(args.iterations))!=len(args.iterations) or len(set(args.rounds))!=len(args.rounds):
        parser.error('Repeated budgets are not separate evidence')
    if args.report.exists() or args.report.with_suffix('.npz').exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_demo import build_asset
    from wp_vbd.elastic_rod_scene import export_model
    from wp_vbd.elastic_rod_runtime import ElasticRodExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.reference_tape import arrays,read_tape
    from wp_vbd.elastic_rod_configuration import reciprocal_configuration
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=NEWTON,text=True).strip()
    if source_sha!='25298aea1691e060c86f95e8d2b773c898c006d3':raise ValueError('Pinned source required')
    tape=ROOT/'.local/elastic_rod_teacher_v225/default300'
    manifest=json.loads((tape/'manifest.json').read_text());dt=manifest['dt']
    parameters=manifest['physical_parameters']
    configuration={k:v.default for k,v in inspect.signature(newton.solvers.SolverVBD).parameters.items()
                   if k not in ('model','collision_pipeline')}
    configuration.update(particle_enable_self_contact=True,particle_self_contact_margin=.05,
                         particle_self_contact_gap=.02,deterministic=wp.DeterministicMode.RUN_TO_RUN)
    names=('particle_q','particle_qd','body_q','body_qd')
    references={};predictions={};records=[];reference_calls=0;prediction_calls=0;initial_static=None
    def asset_and_check():
        nonlocal initial_static
        asset,description=build_asset(newton,wp,**parameters)
        fields=arrays(asset)
        if initial_static is None:initial_static=fields
        else:
            assert fields.keys()==initial_static.keys()
            changed=[k for k,v in initial_static.items()
                     if not np.array_equal(v,fields[k],equal_nan=v.dtype.kind in 'fc')]
            assert not changed,changed
        return asset,description
    def read(native):return {name:getattr(native,name).numpy().copy() for name in names}
    def append(record,native):
        for name,value in read(native).items():record[name].append(value)
    def stack(record):return {name:np.stack(values) for name,values in record.items()}
    topology_evidence=None
    for iterations in args.iterations:
        asset,_=asset_and_check()
        reference_configuration=configuration
        if args.reciprocal_reference_topology:
            reference_configuration,topology_evidence=reciprocal_configuration(asset,configuration)
        pipeline=newton.CollisionPipeline(asset,deterministic=True,rigid_contact_max=4096,
            soft_contact_max=8192,enable_rigid_soft_full_surface_contact=True,publish_capacity=False)
        solver=newton.solvers.SolverVBD(asset,**{**reference_configuration,'iterations':iterations})
        assert solver.iterations==iterations
        native=asset.state();output=asset.state();control=asset.control();contacts=pipeline.contacts()
        record={name:[] for name in names};append(record,native);began=time.perf_counter()
        for _ in range(args.steps):
            native.clear_forces();pipeline.collide(native,contacts)
            solver.step(native,output,control,contacts,dt);reference_calls+=1
            native,output=output,native;append(record,native)
        references[iterations]=stack(record)
        assert all(np.isfinite(v).all() for v in references[iterations].values())
        records.append({'phase':'offline_native_reference','iterations':iterations,'steps':args.steps,
                        'seconds':time.perf_counter()-began})
        print(json.dumps(records[-1]),flush=True)
    # Reproduction is checked after reference generation; these labels never
    # become current states or history for a learned rollout below.
    expected={name:[] for name in names}
    for fields,timing in itertools.islice(read_tape(tape),args.steps):
        if not expected['particle_q']:
            for name in names:expected[name].append(fields['input__'+name])
        for name in names:expected[name].append(fields['output__'+name])
    expected=stack(expected)
    reproduces_original=all(np.array_equal(v,references[10][name]) for name,v in expected.items())
    if not args.reciprocal_reference_topology:
        assert reproduces_original,'Native10 differs from the original offline teacher'
    forbidden_calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):
        forbidden_calls['construct']+=1;raise AssertionError('Complete VBD forbidden during model phase')
    def forbidden_step(*unused,**kwargs):
        forbidden_calls['step']+=1;raise AssertionError('Complete VBD step forbidden during model phase')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    with torch.no_grad():
        for rounds in args.rounds:
            asset,_=asset_and_check()
            network=MixedSolver({**stored['config']['model'],'unroll':rounds,'elastic_rod_self_contact':True,
                'self_contact_refresh_geometry':args.refresh_self_geometry}).eval()
            network.load_state_dict(stored['model'])
            scene=export_model(asset,configuration,'research.native_five_families',newton,dt,
                               motion_budget=.02,full_surface=True)
            native=asset.state();output=asset.state();control=asset.control()
            runtime=ElasticRodExampleSolver(network,scene,dt,wp,newton,asset,native)
            record={name:[] for name in names};append(record,native);began=time.perf_counter();failure=None
            for _ in range(args.steps):
                native.clear_forces()
                try:runtime.step(native,output,control,None,dt)
                except (ValueError,RuntimeError,AssertionError) as error:
                    failure=str(error);break
                prediction_calls+=1;native,output=output,native;append(record,native)
            predictions[rounds]=stack(record)
            assert all(np.isfinite(v).all() for v in predictions[rounds].values())
            assert all(torch.equal(v,network.state_dict()[name]) for name,v in stored['model'].items())
            records.append({'phase':'independent_model','rounds':rounds,'steps':runtime.steps,
                'failure':failure,'geometry_queries':runtime.oracle.queries,
                'seconds':time.perf_counter()-began,'all_weights_unchanged':True})
            print(json.dumps(records[-1]),flush=True)
            del runtime,network,scene
    assert forbidden_calls=={'construct':0,'step':0}
    assert len(predictions[4]['particle_q'])==args.steps+1,'Production K4 did not finish'
    if args.steps==20:
        baseline=ROOT/('reports/elastic_rod_geometry_v230/native_first20_cpu.npz' if args.refresh_self_geometry
                       else 'reports/elastic_rod_impulse_v227/native_first20_motion2cm_cpu.npz')
        with np.load(baseline,allow_pickle=False) as data:
            assert all(np.array_equal(data[name],predictions[4][name]) for name in ('particle_q','body_q'))
    soft=np.unique(initial_static['tet_indices']);mobile=initial_static['particle_inv_mass']>0
    cloth=np.setdiff1d(np.arange(len(mobile)),soft);mass=initial_static['particle_mass'].astype(float)
    groups={'softbody':soft[mobile[soft]],'cloth_mobile':cloth[mobile[cloth]]}
    variants={**{f'native_{k}':v for k,v in references.items()},**{f'model_K{k}':v for k,v in predictions.items()}}
    if args.reciprocal_reference_topology:variants['original_source_native10']=expected
    errors={}
    for label,data in variants.items():
        count=len(data['particle_q']);q=data['particle_q'].astype(float);errors[label]={}
        for family,ids in groups.items():
            com=(q[:,ids]*mass[ids][None,:,None]).sum(1)/mass[ids].sum()
            error=data['particle_q'][:,ids].astype(float)-references[10]['particle_q'][:count,ids].astype(float)
            fine=data['particle_q'][:,ids].astype(float)-references[max(args.iterations)]['particle_q'][:count,ids].astype(float)
            errors[label][family]={'first_step_mass_centre_velocity_m_s':((com[1]-com[0])/dt).tolist() if count>1 else None,
                'rms_position_error_to_native10_m':float(np.sqrt(np.mean(np.sum(error**2,-1)))),
                'rms_position_error_to_highest_native_iterations_m':float(np.sqrt(np.mean(np.sum(fine**2,-1)))),
                'final_mass_centre_m':com[-1].tolist()}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    archive={f'{label}__{name}':value for label,data in variants.items() for name,value in data.items()}
    np.savez_compressed(args.report.with_suffix('.npz'),**archive)
    result={'status':'OFFLINE_MIXED_INITIAL_NUMERICAL_BUDGETS_MEASURED','steps_requested':args.steps,'dt':dt,
        'records':records,'errors':errors,'self_contact_refresh_geometry':args.refresh_self_geometry,
        'native10_reproduces_original_teacher_bitexact':reproduces_original,
        'reference_topology_policy':'explicit_reciprocal_union_counterfactual' if args.reciprocal_reference_topology else 'original_source_directional_filters',
        'reference_topology_evidence':topology_evidence,
        'production_K4_reproduces_prior_short_run_bitexact':args.steps==20,
        'all_source_asset_numeric_fields_bitexact':True,'source_asset_fields':len(initial_static),
        'reference_step_calls':reference_calls,'independent_model_predictions':prediction_calls,
        'model_phase_full_vbd_calls':forbidden_calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'source_sha':source_sha,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Offline iteration/round-budget ablation only. Fixed timestep and identical asset parameters; all learned rollouts independently start from the same native asset. Larger K is not a production change or an assumption of improved accuracy. No full trajectory quality, training coverage, GPU or realtime claim.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('module_sha256','errors')},indent=2))


if __name__=='__main__':main()

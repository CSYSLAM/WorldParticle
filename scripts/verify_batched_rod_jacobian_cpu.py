"""Compare batched inference rod derivatives with committed six-pass rows."""
import argparse
import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd import rod_rows,rod_contact_system as rods
    from wp_vbd.elastic_rod_data import load_reference
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD construction in rod equivalence')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in rod equivalence')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    original=subprocess.check_output(['git','show','dcadecc:src/wp_vbd/rod_rows.py'],cwd=ROOT)
    legacy=types.ModuleType('wp_vbd._committed_rod_rows');sys.modules[legacy.__name__]=legacy
    exec(compile(original,'committed_rod_rows.py','exec'),legacy.__dict__)
    datasets=[ROOT/'.local/native_asset_training_v254'/f'{tag}_authored.npz' for tag in ('stiff300','soft_bulk300')]
    datasets.append(ROOT/'.local/elastic_rod_definition_v234/default300_authored.npz');cases=[];timings=[]
    for data in datasets:
        scene,states=load_reference(data,wp,newton,'cpu',state_device='cpu');spec=scene.rod;ids=spec.joints
        for index in (0,1,180,900,2800):
            state=select(states,slice(index,index+1));context,_=rods.begin_material(scene,state,state.history,scene.metadata['dt'])
            position=state.x[:,ids]-rods.rotate_pinned(state.q[:,ids],scene.body_com[ids]);rotation=state.q[:,ids]
            tail=(scene.body_com[ids],spec.anchor_p,spec.anchor_c,spec.anchor_qp,spec.anchor_qc,spec.rod_rest_bend,spec.rod_rest_twist,context)
            with torch.no_grad():before=legacy.evaluate(position,rotation,*tail);after=rod_rows.evaluate(position,rotation,*tail)
            for key in before:assert torch.equal(before[key],after[key]),(data,index,key)
            # Independent leading batches exercise the VJP channel placement.
            with torch.no_grad():
                a=legacy.evaluate(position.expand(7,*position.shape[1:]),rotation.expand(7,*rotation.shape[1:]),*tail)
                b=rod_rows.evaluate(position.expand(7,*position.shape[1:]),rotation.expand(7,*rotation.shape[1:]),*tail)
            for key in a:assert torch.equal(a[key],b[key]),('batched',index,key)
            controls=[]
            for compute in (legacy.evaluate,rod_rows.evaluate):
                p=position.detach().requires_grad_(True);q=rotation.detach().requires_grad_(True);rows=compute(p,q,*tail)
                objective=rows['residual'].square().sum()+rows['blocks'].square().sum()
                gradient=torch.autograd.grad(objective,(p,q));assert all(bool(torch.isfinite(v).all()) for v in gradient)
                controls.append((rows,gradient))
            assert all(torch.equal(controls[0][0][key],controls[1][0][key]) for key in before)
            assert all(torch.equal(a,b) for a,b in zip(controls[0][1],controls[1][1]))
            cases.append({'data':str(data.relative_to(ROOT)),'data_sha256':digest(data),'index':index,'rod_rows':len(ids),
                'all_F64_row_outputs_bitwise_equal':True,'seven_leading_batches_bitwise_equal':True,'training_row_derivatives_bitwise_equal':True})
            if index==900:
                values={}
                with torch.no_grad():
                    for name,compute in (('six_pass',legacy.evaluate),('batched',rod_rows.evaluate)):
                        for _ in range(3):compute(position,rotation,*tail)
                        start=time.perf_counter()
                        for _ in range(40):compute(position,rotation,*tail)
                        values[name]=time.perf_counter()-start
                timings.append({'data':str(data.relative_to(ROOT)),'calls_per_variant':40,'wall_seconds':values,'observed_speedup':values['six_pass']/values['batched']})
            del controls,a,b,before,after
    assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_ROD_F64_OUTPUTS_AND_TRAINING_DERIVATIVES_BITWISE_EQUAL_CPU','cases':cases,'isolated_timing':timings,
        'legacy_commit':'dcadecc','legacy_source_sha256':hashlib.sha256(original).hexdigest(),'implementation_sha256':digest(ROOT/'src/wp_vbd/rod_rows.py'),
        'script_sha256':digest(Path(__file__)),'full_vbd_prediction_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'scope':'Fifteen real initial/early/late native data windows, leading-batch placement, every row output and training higher derivatives. Isolated shared-host CPU timing; full rollout, CUDA memory/speed, complete physics and realtime require separate evidence.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

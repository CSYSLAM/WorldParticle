"""Same-weight equivalence and timing for optional rigid singleton batching."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu');p.add_argument('--report',type=Path,default=ROOT/'reports/shared_constitutive_v21/fast_cpu_verification.json');args=p.parse_args()
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs
    from wp_vbd.rigid_contact_data import load_reference,query
    from wp_vbd.rigid_contact_system import begin,system,coarse,relation_features
    from wp_vbd.mixed_physics import predictor,mass_whitening
    from wp_vbd.protected_response import ProtectedCoarse
    torch.set_num_threads(2);torch.manual_seed(991);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    checkpoint=ROOT/'checkpoints/shared_constitutive_v21/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    slow=MixedSolver(stored['config']['model']).to(args.device).eval();slow.load_state_dict(stored['model'])
    cfg=copy.deepcopy(stored['config']['model']);cfg['rigid_contact_singleton_fast_path']=True
    fast=MixedSolver(cfg).to(args.device).eval();fast.load_state_dict(stored['model'])
    for model in (slow,fast):
        for name,param in model.named_parameters():param.requires_grad_(name.startswith('protected_response.coarse_response.'))
    cases=[('rigid_contact_128.npz',[0,100,160,600]),('balance_bird_authored.npz',[0,150,600]),('domino_spiral_authored.npz',[0,100,600])]
    loaded=[(name,*load_reference(ROOT/'.local/rigid_contact_v21'/name,wp,newton,args.device),indices) for name,indices in cases]
    def forbidden(*unused,**kwargs):raise AssertionError('Full SolverVBD forbidden in fast path verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    results=[]
    for name,scene,states,indices in loaded:
        dt=scene.metadata['dt']
        for index in indices:
            state=select(states,slice(index,index+1));saved=state.clone();query(scene,state,wp)
            context=begin(scene,state,scene.candidates,dt);tx,tq=predictor(scene,state,dt,**external_inputs(states,slice(index,index+1)))
            residual,metric,contact=system(scene,state,state,tx,tq,context);scene.update_graph(context.contacts.owners,contact['active'][0])
            reference=ProtectedCoarse(scene,metric,coarse(scene,state).blocks)
            optimized=ProtectedCoarse(scene,metric,coarse(scene,state).blocks,exact_rigid_singletons=True)
            probe=torch.randn(1,scene.n,6,3,device=args.device,dtype=torch.float64)
            error=float((reference(probe)-optimized(probe)).norm()/reference(probe).norm().clamp_min(1e-30))
            assert bool(reference.valid.all()) and bool(optimized.valid.all()) and error<1e-9,(name,index,error)
            w=mass_whitening(scene,state,dt);ghost=torch.diag_embed((~scene.dof).double())[None]
            inverse=torch.linalg.inv(w@metric.diagonal@w+ghost+1e-6*torch.eye(6,device=args.device,dtype=torch.float64))
            physical=-(w@inverse@w@residual[...,None])[...,0]
            relation=relation_features(scene,state,state,context,contact,torch.ones_like(state.x[...,0]))
            with torch.no_grad():
                scene.fast_rigid_contact=False;latent,_=slow.protected_response.encode(scene,state,physical,inverse,relation,dt)
                scene.fast_rigid_contact=True;batched,_=fast.protected_response.encode(scene,state,physical,inverse,relation,dt)
                latent_error=float((latent-batched).abs().max());assert latent_error<3e-6,(name,index,latent_error)
                before,bd=slow(scene,state,dt,**external_inputs(states,slice(index,index+1)))
                after,ad=fast(scene,state,dt,**external_inputs(states,slice(index,index+1)))
            assert bool(bd['accepted'].all()) and bool(ad['accepted'].all()),(name,index,bd['iterations'],ad['iterations'])
            errors={key:float((getattr(before,key)-getattr(after,key)).abs().max())*(dt if key in ('v','omega') else 1.) for key in ('x','q','v','omega')}
            assert max(errors.values())<3e-6,(name,index,errors)
            assert all(torch.equal(getattr(saved,key),getattr(state,key)) for key in ('x','q','v','omega'))
            if index==indices[1]:
                gradients=[]
                for model in (slow,fast):
                    model.zero_grad(set_to_none=True);predicted,d=model(scene,state,dt,**external_inputs(states,slice(index,index+1)))
                    value=predicted.x.square().sum()+predicted.omega.square().sum()*dt**2
                    value.backward();gradient=torch.cat([p.grad.flatten() for p in model.protected_response.coarse_response.parameters()])
                    assert bool(torch.isfinite(gradient).all());gradients.append(gradient.detach())
                torch.testing.assert_close(gradients[0],gradients[1],rtol=2e-4,atol=1e-7)
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            timings={}
            for label,model in (('reference',slow),('batched',fast)):
                values=[]
                for repeat in range(4):
                    begin_time=time.perf_counter()
                    with torch.no_grad():output,d=model(scene,state,dt,**external_inputs(states,slice(index,index+1)))
                    if args.device.startswith('cuda'):torch.cuda.synchronize()
                    values.append(time.perf_counter()-begin_time);assert bool(d['accepted'].all())
                timings[label]=float(np.median(values))
            row={'dataset':name,'index':index,'nodes':scene.n,'coarse_operator_relative_error':error,'latent_max_difference':latent_error,'scaled_state_max_differences':errors,'seconds_p50':timings,'same_input_operator_speedup':timings['reference']/timings['batched']}
            results.append(row);print(json.dumps(row),flush=True)
    report={'status':'PASS','device':args.device,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'full_vbd_constructor_and_step_forbidden':True,'results':results,'asset_builder_roundoff_kept_out_of_reference_physics':{name:scene.current_device_static_roundoff for name,scene,_,_ in loaded},'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},'scope':'Same weights and fixed input geometry. Exact singleton inverse span, independent batched attention, integer Boolean reductions and five-alpha component merit decisions. No extra physical iterations or enlarged factor. Timing excludes fresh collision queries/rendering and is not an end-to-end real-time claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

"""Complete-space bounds and real shared-network gradient/FD checks."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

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
    from wp_vbd.constitutive_coarse import ConstitutiveCoarseGain
    from wp_vbd.complete_response import coarse_gain
    from wp_vbd.native_assets import read,build
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(276)
    logits=torch.tensor([-1000.,-20.,-1.,0.,1.,20.,1000.],dtype=torch.float64)
    toy=SimpleNamespace(n=3,movable=torch.tensor([True,True,False]),dof=torch.tensor([[True]*6,[True]*6,[False]*6]),
        interaction_entities=[torch.tensor([i]) for i in range(3)],component_batch=False)
    coarse=SimpleNamespace(packed=False,ranks=[torch.full((7,),r) for r in (6,3,0)])
    head=ConstitutiveCoarseGain(1,scope='all',protect_complete_response=True).double()
    with torch.no_grad():head.readout.weight.fill_(1.);head.readout.bias.zero_()
    latent=logits[:,None,None].expand(-1,3,1).clone().requires_grad_(True)
    gain=coarse_gain(SimpleNamespace(coarse_response=head),toy,latent,None,coarse)
    assert bool(((gain[:,0]>=.98)&(gain[:,0]<=1.)).all()) and torch.equal(gain[:,1],1+.5*logits.tanh()) and torch.equal(gain[:,2],torch.ones_like(logits))
    derivative=torch.autograd.grad(gain[:,0].sum(),latent)[0][:,0,0]
    assert bool((derivative>0).all())
    matrix=torch.randn(6,6,dtype=torch.float64);matrix=matrix.T@matrix+torch.eye(6,dtype=torch.float64);inverse=torch.linalg.inv(matrix)
    initial=torch.randn(7,6,dtype=torch.float64);x=initial.clone()
    for _ in range(4):x=x-.8*gain[:,0,None].detach()*(x@matrix.T@inverse.T)
    ratio=torch.linalg.vector_norm(x@matrix.T,dim=-1)/torch.linalg.vector_norm(initial@matrix.T,dim=-1)
    assert bool((ratio<=.216**4+1e-12).all())
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu');calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in complete-response gradient probe')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD in complete-response gradient probe')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    model,configuration,provenance=build(read(ROOT/'assets/live/native_small_pendulum.json'),newton,wp,device='cpu')
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    config=model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton);config['protected_complete_response']=True
    network=MixedSolver(config).train();network.load_state_dict(stored['model'])
    scene,runtime=prepare(network,model,configuration,provenance,wp,newton,'cpu');runtime.refresh(model.control())
    initial_state=runtime.read(model.state());target_path=ROOT/'reports/native_response_v273/pendulum_reference_fixed_cpu.npz'
    with np.load(target_path,allow_pickle=False) as archive:targets=archive['body_q'][1:3].copy()
    head=network.protected_response.coarse_response;bias=head.readout.bias;original=bias.detach().clone();observed=[]
    hook=head.readout.register_forward_hook(lambda module,unused,result:observed.append(result.detach().clone()))
    def objective():
        current=State(initial_state.x,initial_state.q,initial_state.v,initial_state.omega,{k:v.clone() for k,v in initial_state.history.items()});loss=current.x.new_zeros(())
        for index in range(2):
            scene.candidates=runtime.oracle.query(current);scene.geometry_oracle=runtime.oracle
            current,diagnostic=network(scene,current,provenance['dt'],learned=True,force=torch.zeros_like(current.x),torque=torch.zeros_like(current.x))
            assert bool(diagnostic['accepted'].all())
            target=torch.from_numpy(targets[index]).to(current.x)
            dx=(current.x[:,:1]-target[None,:,:3])/scene.length
            dq=so3.log(so3.multiply(current.q[:,:1],so3.conjugate(target[None,:,3:])))
            loss=loss+(1e4*dx.square()+100*dq.square()).mean()/2
        return loss
    with torch.no_grad():original_loss=float(objective())
    initial_logit=float(observed[0].flatten()[0]);hook.remove();cases=[]
    print(json.dumps({'initial_logit':initial_logit,'original_two_hop_loss':original_loss}),flush=True)
    # A centered FD diagnostic point avoids FP32 output quantization hiding a
    # derivative at an already saturated inherited logit. It is not training.
    for label,shift in [('actual_inherited_head',0.),('finite_difference_center',-1-initial_logit)]:
        with torch.no_grad():bias.copy_(original+shift)
        network.zero_grad(set_to_none=True);value=objective();value.backward();gradient=float(bias.grad[0])
        norms={name:sum(float(p.grad.double().norm()) for key,p in network.named_parameters() if key.startswith('protected_response.'+name) and p.grad is not None)
            for name in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material')}
        assert all(np.isfinite(v) and v>0 for v in norms.values()) and np.isfinite(gradient) and gradient!=0
        measurements=[]
        for epsilon in ([.01,.05] if shift else [.5,1.]):
            with torch.no_grad():
                bias.copy_(original+shift+epsilon);plus=float(objective());bias.copy_(original+shift-epsilon);minus=float(objective());bias.copy_(original+shift)
            fd=(plus-minus)/(2*epsilon);relative=abs(fd-gradient)/max(abs(fd),abs(gradient),1e-30)
            measurements.append({'epsilon':epsilon,'finite_difference':fd,'autograd':gradient,'relative_error':relative})
        if shift:assert min(r['relative_error'] for r in measurements)<.05,measurements
        cases.append({'case':label,'bias_shift_for_diagnostic':shift,'two_hop_loss':float(value.detach()),'coarse_bias_gradient':gradient,'backbone_gradient_norms':norms,'finite_differences':measurements})
        print(json.dumps(cases[-1]),flush=True)
    with torch.no_grad():bias.copy_(original)
    assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items()) and calls=={'construct':0,'step':0}
    result={'status':'COMPLETE_SPACE_BOUNDS_AND_ACTUAL_SHARED_PENDULUM_GRADIENTS_CPU_VERIFIED',
        'synthetic_mask_and_frozen_quadratic_canaries':{'logits':logits.tolist(),'complete_gains':gain[:,0].tolist(),'nonzero_gain_derivatives':derivative.tolist(),
            'four_round_residual_ratios':ratio.tolist(),'bound_requires_complete_frozen_SPD_metric_and_relaxation_0_8':True},
        'actual_original_head_first_logit':initial_logit,'actual_original_head_two_hop_loss':original_loss,'actual_cases':cases,
        'all_original_model_tensor_values_restored':True,'checkpoint_sha256':digest(checkpoint),'offline_target_read_sha256':digest(target_path),
        'teacher_targets_used_only_in_loss':True,'full_vbd_prediction_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Conditional frozen-SPD accuracy bound plus real two-hop pendulum gradients/FD. The centered bias is an explicit derivative diagnostic, not trained/exported weights. Frozen metric derivatives remain an approximation; nonlinear/contact convergence, all42 caps and CUDA budget still require evaluation.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':result['status'],'initial_logit':initial_logit,'actual_cases':cases},indent=2))


if __name__=='__main__':main()

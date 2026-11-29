"""Check the v34 output fixed point and an actual unforced rest-pose step."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed-preconditioned',action='store_true')
    a=p.parse_args()
    import torch
    from wp_vbd.direct_response import DirectResponse
    torch.set_num_threads(1);torch.manual_seed(34)
    # Geometric/gravity directions alone cannot create a response. Motion
    # without a residual remains available for dynamic time-step compensation.
    polar=torch.randn(1,9,6,3,dtype=torch.float64)
    polar[:,:,:3]=0;polar[:,:,5]=0
    gated=DirectResponse.excitation_basis(polar)
    assert torch.count_nonzero(gated)==0
    moving=polar.clone();moving[:,:,2]=.01
    coefficients=torch.randn(1,9,6,dtype=torch.float64,requires_grad=True)
    result=(DirectResponse.excitation_basis(moving)*coefficients[...,None]).sum(-2)
    assert float(result.norm())>0
    result.square().sum().backward()
    assert torch.isfinite(coefficients.grad).all() and float(coefficients.grad.norm())>0
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import warp as wp
    import newton
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.augmentation_data import load_reference,advance
    from wp_vbd.mixed_experiment import select
    from wp_vbd.multirate_window import inputs_for_span
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config={**saved['model_config'],'direct_excitation_gated_basis':True,
            'direct_seed_preconditioned':a.seed_preconditioned}
    model=MixedSolver(config).eval();model.load_state_dict(saved['model'],strict=True)
    rows=json.loads(a.collection.read_text())['scenes']
    row=next(r for r in rows if r['family']=='rigid_soft' and r['split']=='training')
    scene,states=load_reference(row['path'],wp,newton,'cpu')
    scene.values['gravity']=torch.zeros_like(scene.gravity)
    state=select(states,slice(0,1)).clone();state.v.zero_();state.omega.zero_()
    dt=scene.metadata['dt'];actions=inputs_for_span(states,0,1,durations=[dt])
    results={}
    with torch.no_grad():
        for name,gated,fraction in [('v33',False,.08),('v34',True,.08),('zero',True,0.)]:
            model.direct_response.excitation_gated=gated
            model.direct_response.seed_preconditioned=a.seed_preconditioned and gated
            model.direct_response.maximum_fraction=fraction
            out,info=advance(model,scene,state.clone(),actions,dt,wp)
            assert bool(info['accepted'].all())
            results[name]=dict(maximum_translation_m=float((out.x-state.x).norm(dim=-1).max()),
                maximum_speed_m_s=float(out.v.norm(dim=-1).max()))
    threshold=max(1e-7,5*results['zero']['maximum_translation_m'])
    passed=results['v34']['maximum_translation_m']<=threshold
    report=dict(status='PASS' if passed else 'FAIL',device='cpu',rest_step=results,
        maximum_allowed_rest_translation_m=threshold,zero_excitation_readout_exact=True,
        dynamic_zero_residual_motion_and_gradients_preserved=True,
        scope='Output-basis contract and one actual unforced rest step; not a full-task or stability certificate')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()

"""CPU prototype qualification; no new integrated checkpoint or optimizer."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.anchored_subspace import AnchoredSubspaceFactor,anchored_delta
from wp_vbd.inverse_response import inverse_replacement

def main():
    torch.set_num_threads(2);torch.manual_seed(747);dtype=torch.float64;n=4
    a=torch.randn(n*6,n*6,dtype=dtype);h=a@a.T+.2*torch.eye(n*6,dtype=dtype)
    s=torch.randn(1,n,6,6,dtype=dtype)+3*torch.eye(6,dtype=dtype)
    u=torch.randn(1,n,6,6,dtype=dtype);flat=u.reshape(n*6,6);gh=(flat.T@h@flat)[None]
    r=torch.randn(1,n,6,dtype=dtype);features=torch.randn(1,32,dtype=dtype);model=AnchoredSubspaceFactor().double()
    physical,valid,_=inverse_replacement(r,u,s,gh,torch.full((1,),30.,dtype=dtype));delta,ok=anchored_delta(r,u,s,gh,model(features))
    assert bool((valid&ok).all()) and torch.equal(delta,physical)
    (delta*r).sum().backward();gradient=float(model.head.weight.grad.norm());assert gradient>0
    with torch.no_grad():model.head.weight.normal_(0,.4);model.head.bias.normal_(0,.2)
    b0=(s@s.transpose(-1,-2));local=torch.block_diag(*b0[0].unbind())
    def response(value):return (b0@value[...,None])[...,0]+anchored_delta(value,u,s,gh,model(features))[0]
    matrix=torch.autograd.functional.jacobian(response,r,vectorize=True).reshape(n*6,n*6).detach()
    symmetry=float((matrix-matrix.T).abs().max());minimum=float(torch.linalg.eigvalsh(matrix).min())
    assert symmetry<1e-8 and minimum>0
    assert torch.count_nonzero(response(torch.zeros_like(r)))==0
    # Missing soft mode: physical initialization is already about 100000x,
    # while its neural derivative is nonzero at that initialization.
    modes=torch.zeros(1,1,6,6,dtype=dtype);modes[0,0,0,0]=1;ss=torch.eye(6,dtype=dtype)[None,None]
    hh=torch.zeros(1,6,6,dtype=dtype);hh[0,0,0]=1e-5;rr=torch.zeros(1,1,6,dtype=dtype);rr[0,0,0]=1
    initial=AnchoredSubspaceFactor().double();value,ok=anchored_delta(rr,modes,ss,hh,initial(features));gain=float(1+value[0,0,0])
    value.sum().backward();slow_gradient=float(initial.head.weight.grad.norm());assert gain>99000 and slow_gradient>0 and bool(ok.all())
    t=model(features);factor_eigen=torch.linalg.eigvalsh(torch.eye(6,dtype=dtype)+t)
    assert float(factor_eigen.min())>=.6 and float(factor_eigen.max())<=1.4
    report={'status':'CPU_ANCHORED_FACTOR_PROBE_PASS','component_parameters':sum(p.numel() for p in model.parameters()),'optimizer_updates':0,'integrated_in_v19':False,
        'zero_modulation_matches_physical_vector_control_bitexactly':True,'initial_modulation_gradient':gradient,'response_symmetry_error':symmetry,'minimum_response_eigenvalue':minimum,
        'zero_residual_exact':True,'slow_mode_initial_physical_gain':gain,'slow_mode_initial_gradient':slow_gradient,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/anchored_subspace.py').read_bytes()).hexdigest(),
        'scope':'Fixed-direction CPU factor/root/gradient prototype. Does not integrate vector shape training, CUDA, physical rollout, source certification or realtime inference. Its physical initialization gain is not neural learning benefit.'}
    (ROOT/'reports/shared_vector_v19/anchored_factor_probe.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

"""Verify conditional analytic cloth refinement against an independent solve."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.surface_linear_response import correct
    torch.set_num_threads(1);torch.manual_seed(20);dtype=torch.float64;n=5
    raw=torch.randn(n*6,n*6,dtype=dtype);matrix=raw.T@raw+torch.eye(n*6,dtype=dtype)
    class Metric:
        terms=[]
        diagonal=torch.stack([matrix[i*6:(i+1)*6,i*6:(i+1)*6] for i in range(n)])[None]
        def __call__(self,value):return (matrix@value.flatten(1,2)).reshape_as(value)
    scene=SimpleNamespace(kind=torch.tensor([1,1,2,1,1]),movable=torch.tensor([True,True,True,False,True]))
    residual=torch.randn(1,n,6,dtype=dtype);initial=torch.randn_like(residual)*.01
    ids=torch.tensor([6*i+j for i in (0,1,4) for j in range(3)])
    rhs=(residual.flatten()+matrix@initial.flatten())[ids]
    expected=initial.flatten().clone();expected[ids]-=torch.linalg.solve(matrix[ids][:,ids],rhs)
    result=correct(scene,Metric(),residual,initial,iterations=16)
    error=float((result.flatten()-expected).abs().max());assert error<1e-10,error
    def energy(value):return float(residual.flatten()@value.flatten()+.5*value.flatten()@matrix@value.flatten())
    short=correct(scene,Metric(),residual,initial,iterations=4)
    assert energy(short)<=energy(initial)+1e-12
    assert torch.equal(correct(scene,Metric(),residual,initial,iterations=0),initial)
    assert torch.equal(result[:,2],initial[:,2]) and torch.equal(result[:,3],initial[:,3])
    force=residual.clone().requires_grad_();correct(scene,Metric(),force,initial,iterations=4).square().sum().backward()
    assert bool(torch.isfinite(force.grad).all()) and force.grad.norm()>0
    report=dict(status='PASS',maximum_independent_solution_error=error,
        energy_before=energy(initial),energy_after_four_iterations=energy(short),
        rigid_and_prescribed_updates_unchanged=True,zero_iterations_bit_exact=True,gradient_finite=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

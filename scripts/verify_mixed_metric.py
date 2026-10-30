"""Independent dense-oracle checks for the matrix-free mixed coarse metric."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(ROOT/'src'))

import torch

from wp_vbd.data import State
from wp_vbd.mixed_state import MixedScene
from wp_vbd.mixed_experiment import configure, load_sample, select
from wp_vbd.mixed_physics import predictor, residual_system
from wp_vbd.mixed_solver import relation_inputs
from wp_vbd.mixed_metric import FrozenMixedMetric
from wp_vbd.mixed_coarse import MixedCoarseLayout, PreparedMixedCoarse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/mixed_response_v1.json')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/mixed_coarse_v2/metric_verification.json')
    args=parser.parse_args()
    config=json.loads(args.config.read_text());configure(config)
    sys.modules['newton']=None
    original,states=load_sample(ROOT/config['data_dir']/'mixed_08.npz')
    scene=MixedScene({key:value.double() if value.is_floating_point() else value for key,value in original.values.items()}, original.metadata)
    start=select(states,torch.tensor([0,40,120],device=scene.device))
    start=State(*(getattr(start,key).double() for key in ('x','q','v','omega')))
    tx,tq=predictor(scene,start,config['dt'])
    current=State(tx,tq,start.v,start.omega)
    with torch.no_grad():
        residual,blocks,extras=residual_system(scene,current,start,tx,tq,config['dt'])
        jac,_=relation_inputs(scene,current,start,extras,config['dt'],torch.ones_like(residual[...,0]))
        metric=FrozenMixedMetric(scene,current,start,tx,tq,config['dt'],extras,jac)
    count=scene.n*6
    eye=torch.eye(count,device=scene.device,dtype=torch.float64).reshape(1,scene.n,6,count).expand(3,-1,-1,-1)
    dense=metric(eye).flatten(1,2)
    active=torch.where(scene.dof.flatten())[0]
    active_matrix=dense[:,active][:,:,active]
    asymmetry=float((active_matrix-active_matrix.transpose(-1,-2)).abs().max()/active_matrix.abs().amax())
    eigenvalues=torch.linalg.eigvalsh(active_matrix)
    assert asymmetry<1e-12 and bool((eigenvalues>0).all()),(asymmetry,eigenvalues.min())
    diagonal=torch.stack([dense[:,6*i:6*i+6,6*i:6*i+6] for i in range(scene.n)],1)
    diagonal_error=float((diagonal-metric.diagonal).abs().max()/diagonal.abs().max())
    assert diagonal_error<1e-12,diagonal_error
    # Material projected diagonal must agree with the previous audited node
    # metric except for bending, now explicitly a coupled GN relation.
    bend_nodes=torch.zeros(scene.n,device=scene.device,dtype=torch.bool)
    bend_nodes[scene.bend_edges[scene.bending_indices].flatten()]=True
    nonbend=~bend_nodes
    old=blocks*scene.dof[None,:,:,None]*scene.dof[None,:,None,:]
    old_error=float((metric.diagonal[:,nonbend]-old[:,nonbend]).abs().max()/old[:,nonbend].abs().max())
    assert old_error<1e-12,old_error

    records=[]
    for mode in (('rigid','patch','attachment') if len(scene.attachments) else ('rigid','patch')):
        layout=MixedCoarseLayout(scene,mode)
        coarse=PreparedMixedCoarse(scene,current,metric,layout)
        assert bool(coarse.valid.all())
        inverse=torch.linalg.inv_ex(metric.diagonal+torch.diag_embed((~scene.dof).double())[None],check_errors=False).inverse
        inverse=inverse*scene.dof[None,:,:,None]*scene.dof[None,:,None,:]
        def response(r):
            c,e=coarse.residual_complement(r)
            return -coarse.combine_negative_local(c,-(inverse@e[...,None])[...,0])
        r=torch.randn_like(residual);s=torch.randn_like(residual)
        pr,ps=response(r),response(s)
        symmetry=float(((r*ps).sum()-(s*pr).sum()).abs())
        assert symmetry<1e-9 and bool(((r*pr).sum((-1,-2))>0).all())
        assert torch.count_nonzero(response(torch.zeros_like(r)))==0
        assert torch.count_nonzero(pr[:,~scene.movable])==0
        gram_error=0.
        for plan,z,scale,factor,gain in coarse.blocks:
            # Independent dense submatrix oracle, including patch boundary
            # terms and fixed anchors. Runtime never constructs this matrix.
            indices=(6*plan.ids[:,None]+torch.arange(6,device=scene.device)).flatten()
            zflat=z.flatten(1,2)
            expected=zflat.transpose(-1,-2)@dense[:,indices][:,:,indices]@zflat
            value=metric.gram(plan,z)
            gram_error=max(gram_error,float((value-expected).abs().max()/expected.abs().max()))
        assert gram_error<1e-11,gram_error
        differentiable=r.detach().requires_grad_(True);response(differentiable).square().sum().backward()
        assert torch.isfinite(differentiable.grad).all()
        records.append({'mode':mode,'coarse_blocks':len(layout.plans),'coarse_gram_dense_oracle_relative_error':gram_error,'response_symmetry_error':symmetry,'zero_root_and_fixed_rows_exact':True,'finite_residual_gradient':True})
        gains=[torch.rand(3,6,device=scene.device,dtype=torch.float64,requires_grad=True) for _ in layout.plans]
        conditioned=PreparedMixedCoarse(scene,current,metric,layout,gains)
        def conditioned_response(r):
            c,e=conditioned.residual_complement(r)
            return -conditioned.combine_negative_local(c,-(inverse@e[...,None])[...,0])
        pr,ps=conditioned_response(r),conditioned_response(s)
        assert float(((r*ps).sum()-(s*pr).sum()).detach().abs())<1e-9
        assert bool(((r*pr).sum((-1,-2))>0).all())
        assert torch.count_nonzero(conditioned_response(torch.zeros_like(r)))==0
        pr.square().sum().backward()
        assert all(g.grad is not None and torch.isfinite(g.grad).all() for g in gains)
        records[-1]['conditioned_positive_gain_symmetry_and_backward']=True
    report={'status':'PASS','metric_symmetry_relative_error':asymmetry,'minimum_active_eigenvalue':float(eigenvalues.min()),'block_diagonal_oracle_relative_error':diagonal_error,'legacy_nonbending_diagonal_relative_error':old_error,'variants':records,'newton_import_blocked':True,'scope':'Real validation states, projected SPD preconditioning metric; nonlinear residual and production checkpoint unchanged.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Check high-precision curved-rod geometry independently of learned gains."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import load_sample,select,controlled_start
from wp_vbd.rod_solver import begin,physical_rows,strain
from wp_vbd.rod_rows import coordinates,rotate_pinned


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=ROOT/'reports/rod_precision_v14/geometry_verification.json')
    args=parser.parse_args()
    torch.set_num_threads(2);sys.modules['newton']=None
    scene,states=load_sample(ROOT/'.local/rod_history_v9/vbd.example_cable_twist_transfer_train.npz',device='cpu')
    g=scene.objective_scene;results=[]
    for index in (0,200,1199):
        state=controlled_start(scene,select(states,slice(index,index+1)),states,index)
        context,_,_=begin(scene,state,scene.metadata['dt'],precise=True)
        with torch.no_grad():rows=physical_rows(scene,state,context)
        assert rows['coordinates'].dtype==torch.float64 and rows['jacobian'].dtype==torch.float64
        x,q=state.x[:,scene.joints].double(),state.q[:,scene.joints].double()
        com=g.body_com[scene.joints]
        torch.manual_seed(714+index)
        direction=torch.randn(*x.shape[:-1],6,dtype=torch.float64)*.1
        def measure(step):
            qr=so3.multiply(so3.exp(step*direction[...,3:]),q)
            xr=x+step*direction[...,:3]+rotate_pinned(q,com)-rotate_pinned(qr,com)
            return coordinates(xr,qr,g.anchor_p,g.anchor_c,g.anchor_qp,g.anchor_qc,g.rod_rest_bend,g.rod_rest_twist,pinned=True)
        epsilon=2e-7
        fd=(context.terms(measure(epsilon))[2].sum()-context.terms(measure(-epsilon))[2].sum())/(2*epsilon)
        analytic=(rows['residual']*direction).sum()
        relative=float((fd-analytic).abs()/analytic.abs().clamp_min(1))
        assert relative<2e-6,(index,relative)
        tiny=1e-8
        differential=(measure(tiny)-measure(-tiny))/(2*tiny)
        expected=torch.einsum('brcsi,brsi->brc',rows['jacobian'],direction)
        error=float((differential-expected).abs().max())
        assert error<2e-6,(index,error)
        zero=float((measure(0)-strain(scene,state,precise=True)).abs().max())
        assert zero==0,zero
        assert bool(torch.isfinite(rows['blocks']).all())
        assert float(torch.linalg.eigvalsh(rows['blocks']).min())>-1e-6
        results.append({'state_index':index,'rows':len(scene.joints),'potential_directional_derivative_relative_error':relative,'tiny_increment_jacobian_absolute_error':error,'identical_pose_increment_exact_zero':True,'finite_psd_self_blocks':True})
    result={'status':'PASS','results':results,'device':'cpu','newton_import_blocked':True,'scope':'Independent FP64 potential/virtual-work and tiny-increment checks on curved authored states; does not claim exact FP32 source-force agreement or full task acceptance.','implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('rod_rows.py','rod_solver.py')}}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

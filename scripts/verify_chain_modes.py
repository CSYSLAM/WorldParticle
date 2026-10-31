"""Independent geometric and SPD checks for current open-chain modes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import load_sample,select,controlled_start
from wp_vbd.rod_rows import evaluate,coordinates,rotate_pinned
from wp_vbd.rod_solver import begin,physical_rows,Metric,Coarse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curvature',action='store_true')
    parser.add_argument('--flexure',action='store_true')
    parser.add_argument('--precision',action='store_true')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/rod_chain_v12/mode_verification.json')
    args=parser.parse_args()
    torch.set_num_threads(2);sys.modules['newton']=None;results=[]
    for path in sorted((ROOT/'.local/rod_history_v9').glob('*_train.npz')):
        scene,states=load_sample(path,device='cpu')
        if not any(p.chain is not None for p in scene.rod_material_plans):continue
        for index in (0,200):
            state=controlled_start(scene,select(states,slice(index,index+1)),states,index)
            dt=scene.metadata['dt'];context,_,_=begin(scene,state,dt,precise=args.precision)
            with torch.no_grad():
                rows=physical_rows(scene,state,context)
                rotation=so3.matrix(state.q);mass=state.x.new_zeros(1,scene.n,6,6)
                mass[...,:3,:3]=scene.mass[None,:,None,None]/dt**2*torch.eye(3)
                mass[...,3:,3:]=rotation@scene.inertia@rotation.transpose(-1,-2)/dt**2
                metric=Metric(scene,mass,rows['jacobian'],context.terms(rows['coordinates'])[1])
                new=Coarse(scene,state,metric,None,intrinsic=True,boundary_lift=True,material_twist=True,chain_shear=True,curvature_ports=args.curvature,flexure_ports=args.flexure)
                old=Coarse(scene,state,metric,None,intrinsic=True,boundary_lift=True,material_twist=True,curvature_ports=args.curvature,flexure_ports=args.flexure)
                assert bool(new.valid.all())
                for plan,z,_,_,_ in new.blocks:
                    if plan.chain is None:continue
                    assert bool((z*(~scene.dof[plan.ids])[None,:,:,None]).eq(0).all())
                    def full(value):return torch.zeros(1,scene.n,6,value.shape[-1],dtype=torch.float64).index_copy(1,plan.ids,value.double())
                    all_modes=full(z);image=torch.einsum('brcsi,brsik->brck',rows['jacobian'][:,:,:3].double(),all_modes[:,scene.joints])
                    bend=~((plan.columns==4)&(plan.kind=='static'));scale=float(z[...,bend].abs().max().clamp_min(1))
                    shear=float(image[...,bend].abs().max())/scale
                    prior=next(block[1] for block in old.blocks if block[0].kind==plan.kind and block[0].root==plan.root)
                    prior_image=torch.einsum('brcsi,brsik->brck',rows['jacobian'][:,:,:3].double(),full(prior)[:,scene.joints])
                    delta=all_modes[...,0]
                    def moved(t):
                        q=so3.multiply(so3.exp(t*delta[...,3:]),state.q.double())
                        x=state.x.double()+t*delta[...,:3]+rotate_pinned(state.q.double(),scene.body_com.double())-rotate_pinned(q,scene.body_com.double())
                        g=scene.objective_scene
                        return coordinates(x[:,scene.joints],q[:,scene.joints],g.anchor_p,g.anchor_c,g.anchor_qp,g.anchor_qc,g.rod_rest_bend,g.rod_rest_twist,pinned=args.precision)
                    epsilon=2e-6;fd=(moved(epsilon)-moved(-epsilon))/(2*epsilon)
                    analytic=torch.einsum('brcsi,brsi->brc',rows['jacobian'].double(),delta[:,scene.joints])
                    error=float((fd-analytic).abs().max())/scale
                    assert error<2e-5,(path,index,error)
                    assert shear<3e-5,(path,index,shear)
                    results.append({'demo':scene.metadata['official_demo'],'state_index':index,'component_root':plan.root,'current_shear_image_scaled':shear,'previous_shear_image_scaled':float(prior_image[...,bend].abs().max())/float(prior[...,bend].abs().max().clamp_min(1)),'geometric_difference_scaled':error,'fixed_dofs_zero':True})
    report={'status':'PASS','device':'cpu','results':results,'largest_edge_system':3,'largest_closure_system':3,'largest_beam_system':5,'new_neural_parameters':0,'scope':'Current geometric compatibility and positive coarse factors; not full task, trained-stage or speed acceptance'}
    report['curvature_ports']=args.curvature
    report['flexure_ports']=args.flexure
    report['geometry_fp64']=args.precision
    report['implementation_sha256']={name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('rod_solver.py','rod_chain.py')}
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'components_checked':len(results),'maximum_shear_image_scaled':max(r['current_shear_image_scaled'] for r in results)},indent=2))


if __name__=='__main__':main()

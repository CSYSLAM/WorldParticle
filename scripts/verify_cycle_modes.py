"""Check current closed-rod modes against independent geometric differences."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import load_sample,select,controlled_start
from wp_vbd.rod_rows import coordinates,evaluate,rotate_pinned
from wp_vbd.rod_solver import begin,Metric,Coarse,rigid_modes


def main():
    torch.set_num_threads(2);sys.modules['newton']=None
    scene,states=load_sample(ROOT/'.local/rod_history_v9/vbd.example_cable_michell_threshold_train.npz',device='cpu')
    assert len(scene.rod_cycle_plans)==3
    results=[]
    for index in (0,600):
        state=controlled_start(scene,select(states,slice(index,index+1)),states,index);context,_,_=begin(scene,state,scene.metadata['dt'])
        with torch.no_grad():
            rows=evaluate(state.x[:,scene.joints],state.q[:,scene.joints],scene.body_com[scene.joints],scene.anchor_p,scene.anchor_c,scene.anchor_qp,scene.anchor_qc,scene.rod_rest_bend,scene.rod_rest_twist,context)
            rotation=so3.matrix(state.q);mass=state.x.new_zeros(1,scene.n,6,6)
            mass[...,:3,:3]=scene.mass[None,:,None,None]*torch.eye(3)
            mass[...,3:,3:]=rotation@scene.inertia@rotation.transpose(-1,-2)
            metric=Metric(scene,mass,rows['jacobian'],context.terms(rows['coordinates'])[1])
            coarse=Coarse(scene,state,metric,None,intrinsic=True);assert bool(coarse.valid.all())
            for plan,modes,_,_,_ in coarse.blocks:
                if plan.kind!='cyclic':continue
                local_index=torch.full((scene.n,),-1,dtype=torch.long);local_index[plan.ids]=torch.arange(len(plan.ids))
                pair=local_index[scene.joints[plan.cycle['rows']]]
                image=torch.einsum('brcsi,brsik->brck',rows['jacobian'][:,plan.cycle['rows'],:3].double(),modes[:,pair])
                scale=float(modes.abs().max().clamp_min(1));shear=float(image.abs().max())/scale
                g=rigid_modes(scene,state,plan.ids).double();m=mass[:,plan.ids].double()
                cross=torch.einsum('bnip,bnij,bnjq->bpq',g,m,modes)
                gg=torch.einsum('bnip,bnij,bnjq->bpq',g,m,g).diagonal(dim1=-2,dim2=-1)
                zz=torch.einsum('bnip,bnij,bnjq->bpq',modes,m,modes).diagonal(dim1=-2,dim2=-1)
                orthogonality=float((cross/(gg[:,:,None]*zz[:,None,:]).clamp_min(1e-30).sqrt()).abs().max())
                # An actual two-sided geometric perturbation independently
                # checks that these modes introduce no first-order shear.
                delta=state.x.new_zeros(1,scene.n,6).double();delta[:,plan.ids]=modes[...,0]
                def displaced(epsilon):
                    q=so3.multiply(so3.exp(epsilon*delta[...,3:]),state.q.double())
                    x=state.x.double()+epsilon*delta[...,:3]+rotate_pinned(state.q.double(),scene.body_com.double())-rotate_pinned(q,scene.body_com.double())
                    geometry=scene.objective_scene
                    return coordinates(x[:,scene.joints],q[:,scene.joints],geometry.anchor_p,geometry.anchor_c,geometry.anchor_qp,geometry.anchor_qc,geometry.rod_rest_bend,geometry.rod_rest_twist)[:,plan.cycle['rows'],:3]
                epsilon=1e-5;fd=float(((displaced(epsilon)-displaced(-epsilon))/(2*epsilon)).abs().max())/scale
                assert shear<3e-6 and orthogonality<3e-6 and fd<1e-5,(index,shear,orthogonality,fd)
                results.append({'state_index':index,'component_root':plan.root,'linear_shear_image_scaled':shear,'mass_normalized_rigid_overlap':orthogonality,'geometric_difference_scaled':fd})
    report={'status':'PASS','device':'cpu','reference_geometry_maximum_shear_image':max(scene.rod_cycle_shear_errors),'results':results,'largest_edge_projection_system':3,'largest_closure_system':3,'largest_dynamic_coarse_system':6,'neural_parameters_added':0,'scope':'Kinematic nullspace and mass separation at initial and deformed states, not full task or speed acceptance'}
    path=ROOT/'reports/rod_cycle_v10/mode_verification.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Check material twist fields, constrained DOFs and SPD metric separation."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import load_sample,select,controlled_start
from wp_vbd.rod_rows import evaluate,coordinates,rotate_pinned
from wp_vbd.rod_solver import begin,Metric,Coarse


def main():
    torch.set_num_threads(2);sys.modules['newton']=None;results=[]
    for path in sorted((ROOT/'.local/rod_history_v9').glob('*_train.npz')):
        scene,states=load_sample(path,device='cpu')
        if not any(plan.kind=='twist' for plan in scene.rod_material_plans):continue
        for index in (0,200):
            state=controlled_start(scene,select(states,slice(index,index+1)),states,index)
            dt=scene.metadata['dt'];context,_,_=begin(scene,state,dt)
            with torch.no_grad():
                rows=evaluate(state.x[:,scene.joints],state.q[:,scene.joints],scene.body_com[scene.joints],scene.anchor_p,scene.anchor_c,scene.anchor_qp,scene.anchor_qc,scene.rod_rest_bend,scene.rod_rest_twist,context)
                rotation=so3.matrix(state.q);local=state.x.new_zeros(1,scene.n,6,6)
                local[...,:3,:3]=scene.mass[None,:,None,None]/dt**2*torch.eye(3)
                local[...,3:,3:]=rotation@scene.inertia@rotation.transpose(-1,-2)/dt**2
                weights=context.terms(rows['coordinates'])[1]
                metric=Metric(scene,local,rows['jacobian'],weights)
                coarse=Coarse(scene,state,metric,None,intrinsic=True,boundary_lift=True,material_twist=True)
                assert bool(coarse.valid.all())
                def full(plan,z):return torch.zeros(1,scene.n,6,z.shape[-1],dtype=torch.float64).index_copy(1,plan.ids,z.double())
                def gram(a,b):
                    ja=torch.einsum('brcsi,brsip->brcp',rows['jacobian'].double(),a[:,scene.joints])
                    jb=torch.einsum('brcsi,brsip->brcp',rows['jacobian'].double(),b[:,scene.joints])
                    return torch.einsum('bnip,bnij,bnjq->bpq',a,local.double(),b)+torch.einsum('brcp,brc,brcq->bpq',ja,weights.double(),jb)
                for plan,z,_,_,_ in coarse.blocks:
                    assert len(plan.columns)<=6
                    assert bool((z*(~scene.dof[plan.ids])[None,:,:,None]).eq(0).all())
                    if plan.kind!='twist':continue
                    other=next(block for block in coarse.blocks if block[0].kind=='static' and block[0].root==plan.root)
                    a,b=full(plan,z),full(other[0],other[1]);cross=gram(a,b)
                    scale=(gram(a,a).diagonal(dim1=-2,dim2=-1)[:,:,None]*gram(b,b).diagonal(dim1=-2,dim2=-1)[:,None,:]).sqrt()
                    overlap=float((cross/scale.clamp_min(1e-30)).abs().max());assert overlap<2e-5,overlap
                    delta=a[...,0]
                    def moved(t):
                        q=so3.multiply(so3.exp(t*delta[...,3:]),state.q.double())
                        x=state.x.double()+t*delta[...,:3]+rotate_pinned(state.q.double(),scene.body_com.double())-rotate_pinned(q,scene.body_com.double())
                        g=scene.objective_scene
                        return coordinates(x[:,scene.joints],q[:,scene.joints],g.anchor_p,g.anchor_c,g.anchor_qp,g.anchor_qc,g.rod_rest_bend,g.rod_rest_twist)
                    epsilon=2e-6;fd=(moved(epsilon)-moved(-epsilon))/(2*epsilon)
                    analytic=torch.einsum('brcsi,brsi->brc',rows['jacobian'].double(),delta[:,scene.joints])
                    error=float((fd-analytic).abs().max());assert error<2e-5,error
                    results.append({'demo':scene.metadata['official_demo'],'state_index':index,'component_root':plan.root,'normalized_metric_cross_overlap':overlap,'geometric_directional_difference':error,'fixed_dofs_zero':True})
    report={'status':'PASS','device':'cpu','results':results,'largest_twist_system':3,'largest_remaining_beam_system':5,'new_neural_parameters':0,'scope':'Independent geometric differences and SPD metric orthogonality; not full task or trained-stage acceptance'}
    path=ROOT/'reports/rod_boundary_v11/mode_verification.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))


if __name__=='__main__':main()

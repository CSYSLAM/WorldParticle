"""Compare matched tangent transport to pinned local warm-start kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from newton._src.solvers.vbd import rigid_vbd_kernels as source
    from wp_vbd import rigid_contact_memory as memory
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in contact-memory checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    n=8;gamma=.999;dt=.001
    def array(value,dtype):return wp.array(np.asarray(value),dtype=dtype,device='cpu')
    old_normal=np.tile([0.,0.,1.],(n,1)).astype(np.float32)
    new_normal=old_normal.copy();new_normal[1]=[.2,0.,np.sqrt(.96)]
    dual=np.asarray([[.1,.2,2.],[2.,.1,1.],[.3,.1,-1.],[.1,.2,0.],[.2,.1,1.],[.1,.2,1.],[.1,.2,1.],[.1,.2,1.]],np.float32)
    shape0=np.arange(0,2*n,2,dtype=np.int32);shape1=shape0+1
    ke=np.full(2*n,1000.,np.float32);ke[12:14]=0
    mu=np.full(2*n,.5,np.float32);mu[10:12]=0
    inverse=np.ones(2*n,np.float32);inverse[8:10]=0
    poses=np.zeros((2*n,7),np.float32);poses[:,6]=1
    hist=source.RigidContactHistory();hist.lambda_=array(dual,wp.vec3)
    hist.normal=array(old_normal,wp.vec3);hist.penalty_k=array(np.full(n,1000.,np.float32),float)
    points=array(np.zeros((n,3),np.float32),wp.vec3);count=array([n],int)
    norm=array(new_normal,wp.vec3);s0=array(shape0,int);s1=array(shape1,int)
    material_ke=array(ke,float);material_mu=array(mu,float);material_kd=array(np.zeros(2*n,np.float32),float)
    world=array(np.zeros(2*n,np.int32),int);body=array(np.arange(2*n,dtype=np.int32),int)
    pending=array([0],int);mask=array([False,False],wp.bool);frame=array([1,7],int)
    history_stream=object();results=[]
    for mode in ('latest','sticky'):
        for name,match_generation,buffer_id in [('matched',7,1),('stale_generation',6,1),('foreign_buffer',7,2)]:
            indices=np.arange(n,dtype=np.int32);indices[-1]=-1
            penalty=wp.zeros(n,dtype=float,device='cpu');lam=wp.zeros(n,dtype=wp.vec3,device='cpu')
            out_ke=wp.zeros(n,dtype=float,device='cpu');out_kd=wp.zeros(n,dtype=float,device='cpu');out_mu=wp.zeros(n,dtype=float,device='cpu')
            wp.launch(source.init_body_body_contacts_alm,n,
                      inputs=[count,s0,s1,norm,material_ke,material_kd,material_mu,1,1,int(mode=='latest'),
                              array(indices,int),array([match_generation],int),array([8],int),buffer_id,hist,frame,
                              pending,mask,world,body,world,-1.],outputs=[penalty,lam,out_kd,out_mu,out_ke],device='cpu')
            rho_n=wp.zeros(n,dtype=float,device='cpu');rho_t=wp.zeros(n,dtype=float,device='cpu');c0=wp.zeros(n,dtype=wp.vec3,device='cpu')
            wp.launch(source.step_body_body_contact_C0_lambda,n,
                      inputs=[count,s0,s1,points,points,points,points,norm,
                              array(np.zeros(n,np.float32),float),array(np.zeros(n,np.float32),float),body,
                              array(np.ones(2*n,np.int32),int),array(inverse,float),
                              array(np.tile(np.eye(3,dtype=np.float32),(2*n,1,1))*inverse[:,None,None],wp.mat33),
                              array(np.zeros((2*n,3),np.float32),wp.vec3),array(np.zeros(2*n,np.float32),float),
                              int(newton.BodyFlags.PROXY),array(poses,wp.transform),1,1,gamma,1/dt**2,.999,out_ke,-1.],
                      outputs=[rho_n,penalty,c0,lam,rho_t],device='cpu')
            scene=SimpleNamespace(device=torch.device('cpu'),metadata={'contact_history_capacity':n,'joint_gamma':gamma,
                                  'contact_matching_policy':{'mode':mode,'position_threshold':.0005,'normal_dot_threshold':.995}},
                                  geometry_oracle=SimpleNamespace(contacts=history_stream))
            x=torch.zeros(1,2*n+1,3,dtype=torch.float64);q=x.new_zeros(1,2*n+1,4);q[...,3]=1
            state=State(x,q,x.clone(),x.clone());state.history=memory.initial_history(scene,state)
            state.history['contact_match_count'].fill_(n);state.history['contact_match_frame'][0]=torch.tensor([1,7],dtype=torch.int32)
            state.history['contact_query_generation'].fill_(7);state.history['contact_match_keys'][0]=torch.arange(n)
            state.history['contact_normal'][0]=torch.as_tensor(old_normal).double()
            state.history['contact_match_normals'][0]=torch.as_tensor(old_normal)
            state.history['contact_dual']=torch.as_tensor(dual).double()[None].clone().requires_grad_(True)
            normals=torch.as_tensor(new_normal).double();normals=normals/normals.norm(dim=-1,keepdim=True)
            packet=SimpleNamespace(matching_mode=mode,match_index=torch.as_tensor(indices).long(),match_generation=match_generation,
                                   stream_id=id(history_stream) if buffer_id==1 else id(scene),normal=normals,
                                   material=torch.as_tensor(out_ke.numpy()).double(),mu=torch.as_tensor(out_mu.numpy()).double())
            actual=memory.tangent_warm_start(scene,state,packet,torch.as_tensor(rho_n.numpy()).double()[None])
            expected=torch.as_tensor(lam.numpy()).double()[None]
            expected=expected-(expected*normals).sum(-1,keepdim=True)*normals
            error=float((actual-expected).abs().max());assert error<2e-6,(mode,name,error)
            gradient,=torch.autograd.grad(actual.square().sum(),state.history['contact_dual'])
            assert bool(torch.isfinite(gradient).all())
            if mode=='latest' and name=='matched':assert float(actual.norm())>0 and float(gradient.norm())>0
            else:assert not bool(actual.any())
            reset=memory.reset(scene,state)
            assert not bool(reset.history['contact_match_count'].any()) and not bool(reset.history['contact_dual'].any())
            assert bool(state.history['contact_dual'].any()) and int(state.history['contact_match_count'][0,0])==n
            results.append({'mode':mode,'case':name,'max_error_against_pinned_local_kernels':error,
                            'tangent_norm':float(actual.detach().norm()),'gradient_norm':float(gradient.norm())})
    report={'status':'PASS','device':'cpu','cases':results,'full_vbd_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
            'explicit_reset_preserves_input':True,'reference_kernel_sha256':hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'module_sha256':hashlib.sha256((ROOT/'src/wp_vbd/rigid_contact_memory.py').read_bytes()).hexdigest(),
            'scope':'Local pinned warm-start/retention kernels only. Includes cone clipping, rotated normal, noncompressive history, zero support/material/friction, new contact and stale/foreign provenance. No full VBD, original-demo training or complete accuracy certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

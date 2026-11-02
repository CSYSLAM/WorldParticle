"""Compare particle and rigid point ports against immutable full rotations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--reference-commit',default='9da96a1')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.manual_seed(95);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device)
    source=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/contact_ports.py'],cwd=ROOT,text=True)
    old=ModuleType('wp_vbd._old_particle_ports');old.__package__='wp_vbd'
    exec(compile(source,'git:'+args.reference_commit+'/contact_ports.py','exec'),old.__dict__)
    results=[]
    for dtype in (torch.float32,torch.float64):
        for batch,rows,rigid_point in ((1,0,False),(2,7,False),(1,8192,False),(2,7,True)):
            node_count=11
            owners=torch.randint(0,node_count-1,(rows,4),device=args.device)
            weights=torch.rand(rows,2,4,device=args.device,dtype=dtype)+.01
            if rows:owners[::2,-1]=-1;weights[::2,:,-1]=0
            weights=weights/weights.sum(-1,keepdim=True)
            rigid=torch.zeros(rows,2,device=args.device,dtype=torch.bool)
            mask=torch.zeros(node_count,device=args.device,dtype=torch.bool);mask[-1]=True
            if rigid_point:
                owners[:,0]=node_count-1;weights[:,:,0]=0;weights[:,0]=0;weights[:,0,0]=1
                weights[:,1]=weights[:,1]/weights[:,1].sum(-1,keepdim=True);rigid[:,0]=True
            local=torch.randn(rows,2,3,device=args.device,dtype=dtype)*.03
            ports=PointPorts(owners,weights,rigid,local,mask)
            x=torch.randn(batch,node_count,3,device=args.device,dtype=dtype)
            q=torch.randn(batch,node_count,4,device=args.device,dtype=dtype)
            com=torch.randn(node_count,3,device=args.device,dtype=dtype)*.02
            probe=torch.randn(batch,node_count,6,device=args.device,dtype=dtype)
            observations=[]
            for point_only in (False,True):
                reference=None
                for use_reference in (True,False):
                    inputs=[t.detach().clone().requires_grad_() for t in (x,q,com)]
                    state=State(inputs[0],inputs[1],torch.zeros_like(inputs[0]),torch.zeros_like(inputs[0]))
                    traffic=0;storages={}
                    def pack(t):
                        nonlocal traffic
                        traffic+=t.numel()*t.element_size()
                        storage=t.untyped_storage();storages[(str(t.device),storage.data_ptr(),storage.nbytes())]=storage.nbytes()
                        return t
                    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
                        if use_reference:
                            point,jac=old.PointPorts.geometry(ports,state,inputs[2])
                            if point_only:jac=None
                        else:point,jac=ports.geometry(state,inputs[2],jacobian=not point_only)
                        objective=point.square().sum()*.03
                        if not point_only:
                            delta=point[:,:,1]-point[:,:,0]
                            force=torch.stack((-delta,delta),-2)
                            objective=objective+(ports.pullback(jac,force)*probe).sum()
                        gradients=torch.autograd.grad(objective,inputs,allow_unused=True)
                    record={'point':point.detach(),'jacobian':None if jac is None else jac.detach(),
                            'gradients':tuple(None if g is None else g.detach() for g in gradients)}
                    if use_reference:reference=record
                    else:
                        assert torch.equal(reference['point'],record['point'])
                        if not point_only:assert torch.equal(reference['jacobian'],record['jacobian'])
                        for a,b in zip(reference['gradients'],record['gradients']):
                            assert (a is None)==(b is None)
                            if a is not None:assert bool(torch.isfinite(b).all()) and torch.equal(a,b),(dtype,batch,rows,rigid_point,point_only)
                    observations.append({'point_only':point_only,'mode':'full_rotation_reference' if use_reference else 'typed_geometry',
                                         'saved_tensor_logical_bytes':traffic,'saved_tensor_unique_storage_bytes':sum(storages.values())})
            results.append({'dtype':str(dtype),'batch':batch,'rows':rows,'has_rigid_endpoint':rigid_point,
                            'points_jacobians_and_x_q_com_force_gradients_exact':True,'saved_tensor_observations':observations})
    # Invalid physical bodies must still be rejected even by particle-only
    # packets, as in the original geometry API.
    invalid=[]
    ports=PointPorts(torch.tensor([[0]],device=args.device),torch.ones(1,2,1,device=args.device,dtype=dtype),
                     torch.zeros(1,2,device=args.device,dtype=torch.bool),torch.zeros(1,2,3,device=args.device,dtype=dtype),mask)
    for label in ('nonfinite_x','nonfinite_com','degenerate_body_q','bad_q_shape'):
        a,b,c=x.clone(),q.clone(),com.clone()
        if label=='nonfinite_x':a[0,0,0]=float('nan')
        elif label=='nonfinite_com':c[0,0]=float('nan')
        elif label=='degenerate_body_q':b[:,-1]=0
        else:b=b[:,:-1]
        for method in (lambda:old.PointPorts.geometry(ports,State(a,b,a,a),c),lambda:ports.geometry(State(a,b,a,a),c,jacobian=False)):
            try:method()
            except ValueError:pass
            else:raise AssertionError(label)
        invalid.append(label)
    budget.observe(force=True)
    report={'status':'PARTICLE_PORT_VALUES_FORCE_GRADIENTS_AND_VALIDATION_EXACT','device':args.device,
            'reference_commit':args.reference_commit,'reference_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'current_source_sha256':hashlib.sha256((ROOT/'src/wp_vbd/contact_ports.py').read_bytes()).hexdigest(),
            'cases':results,'invalid_inputs_rejected':invalid,'gpu_resource_budget':budget.report(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'scope':'Synthetic port algebra, reciprocal force pullbacks and x/q/COM gradients against immutable full rotations. Saved-tensor numbers measure forward autograd payload traffic and unique storages seen by hooks, not allocator peak or whole-model GPU savings. Real two-step whole-backbone and native behavior checks remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

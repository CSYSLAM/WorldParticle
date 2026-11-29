"""Check physical regime activation isolates supported material objects."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from wp_vbd.surface_residual_activation import free_drape_confidence
    dtype=torch.float64
    ids=torch.tensor([[4,0,5,5],[5,0,5,5],[4,2,5,5],[5,2,5,5]])
    owners=ids.clone();owners[:,2:]=-1
    weights=torch.zeros(4,2,4,dtype=dtype);weights[:,0,0]=1;weights[:,1,1]=1
    mapping=torch.tensor([0,0,1,1,-1,-1])
    scene=NS(n=6,world=5,device='cpu',kind=torch.tensor([1,1,1,1,3,3]),
        body=torch.tensor([False]*4+[True]*2),movable=torch.tensor([True]*5+[False]),
        mass=torch.tensor([.5]*4+[10.,0.],dtype=dtype),gravity=torch.tensor([0.,0.,-10.],dtype=dtype),
        _surface_residual_object_groups_scaled=(None,mapping,2,None),
        candidates=NS(soft=NS(ports=NS(ids=ids,owners=owners,weights=weights),radius=torch.full((4,),.0015,dtype=dtype))),
        joint_spec=NS(owners=torch.tensor([[5,4]]),enabled=torch.tensor([True]),
            drive_k=torch.ones(1,6,dtype=dtype),drive_d=torch.zeros(1,6,dtype=dtype)))
    load=torch.tensor([[5.,1.2,5.,0.]],dtype=dtype)
    depth=torch.full((1,4),-.01,dtype=dtype)
    contact={'soft_rows':{'normal_load':load,'raw_depth':depth,'force_eligible':torch.ones(1,4,dtype=torch.bool)}}
    output=torch.arange(4);like=torch.zeros(1,6,3,dtype=dtype)
    supported=free_drape_confidence(scene,contact,output,like)
    assert torch.equal(supported[0,:,0],torch.tensor([0.,0.,1.,1.],dtype=dtype))
    load[0,1]=.5
    transition=free_drape_confidence(scene,contact,output,like)
    torch.testing.assert_close(transition[0,:,0],torch.tensor([.5,.5,1.,1.],dtype=dtype))
    scene.mass*=7;load*=7
    torch.testing.assert_close(free_drape_confidence(scene,contact,output,like),transition)
    load[0,1]=0
    assert torch.equal(free_drape_confidence(scene,contact,output,like),torch.ones(1,4,1,dtype=dtype))
    depth[0,1]=0
    near=free_drape_confidence(scene,contact,output,like,version=2)
    assert torch.equal(near[0,:,0],torch.tensor([0.,0.,1.,1.],dtype=dtype))
    depth[0,1]=-.0015
    transition_near=free_drape_confidence(scene,contact,output,like,version=2)
    assert bool(((transition_near[0,:2]>0)&(transition_near[0,:2]<1)).all())
    depth*=3;scene.candidates.soft.radius*=3
    torch.testing.assert_close(free_drape_confidence(scene,contact,output,like,version=2),transition_near)
    result=dict(status='PASS',objects_isolated=True,passive_support_disables_new_expert=True,
        transition_continuous=True,mass_force_scaling_invariant=True,
        unsupported_material_enabled=True,solver_calls=0,
        zero_force_near_support_protected=True,proximity_transition_continuous=True,length_scaling_invariant=True,
        scope='Current-force regime activation, not a total-contact or full-rollout certificate')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':main()

"""Check driven/fixed load-aware cloth conditions, without online dynamics."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    import torch
    from copy import copy
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    torch.set_num_threads(1)
    sample=torch.load(ROOT/'outputs/cloth_v47/onpolicy_intrinsic_native_pairs.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][8]
    b=pack_graphs([sample['frame']],a.device);scene=b.scene
    contact,_,_=restore(scene,sample['contact_packet'])
    ids=torch.where(scene.kind==1)[0]
    flags=Decoder.contact_flags(scene,b.seed,contact)[:,ids]
    def geometry(sc,state,features,selected,roles,contacts):
        return Decoder.geometry_features(sc,state,features,selected,roles,
            object_scale=True,load_support=True,contact=contacts)
    baseline=geometry(scene,b.seed,b.features,ids,flags,contact)
    no_floor=flags.clone();no_floor[...,1]=0
    torch.testing.assert_close(baseline,geometry(scene,b.seed,b.features,ids,no_floor,contact),rtol=0,atol=0)
    old=Decoder.geometry_features(scene,b.seed,b.features,ids,flags,object_scale=True)
    old_no_floor=Decoder.geometry_features(scene,b.seed,b.features,ids,no_floor,object_scale=True)
    old_floor_difference=float((old-old_no_floor).abs().max())
    assert old_floor_difference>.1
    def loads(scale):
        return {**contact,'soft_rows':{**contact['soft_rows'],'normal_load':contact['soft_rows']['normal_load']*scale}}
    zero=geometry(scene,b.seed,b.features,ids,flags,loads(0))
    tiny=geometry(scene,b.seed,b.features,ids,flags,loads(1e-8))
    tiny_difference=float((tiny-zero).abs().max())
    assert tiny_difference<1e-4 and not bool(zero[...,-1].any())
    torch.testing.assert_close(zero[...,:8],zero[...,8:16],rtol=0,atol=1e-7)
    scaled=copy(scene);scaled.mass=scene.mass*3
    torch.testing.assert_close(baseline,geometry(scaled,b.seed,b.features,ids,flags,loads(3)),rtol=1e-5,atol=1e-6)
    moved=b.seed.clone();moved.x=moved.x+.4
    torch.testing.assert_close(baseline,geometry(scene,moved,b.features,ids,flags,contact),rtol=1e-5,atol=1e-6)
    rotation=b.seed.x.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    moved=b.seed.clone();moved.x=moved.x@rotation.T
    features=NS(**{**vars(b.features),'polar':b.features.polar@rotation.to(b.features.polar).T,
        'material_directions':b.features.material_directions@rotation.to(b.features.material_directions).T})
    torch.testing.assert_close(baseline,geometry(scene,moved,features,ids,flags,contact),rtol=1e-5,atol=1e-6)
    moving=b.seed.clone();moving.x.requires_grad_()
    geometry(scene,moving,b.features,ids,flags,contact).square().sum().backward()
    assert moving.x.grad.norm()>0 and bool(torch.isfinite(moving.x.grad).all())
    # Prescribed ends keep their exact old support geometry.
    twist=torch.load(ROOT/'outputs/cloth_v46/course/cache/twist_val_00.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][0]
    tb=pack_graphs([twist['frame']],a.device);tc,_,_=restore(tb.scene,twist['contact_packet'])
    ti=torch.where(tb.scene.kind==1)[0];tf=Decoder.contact_flags(tb.scene,tb.seed,tc)[:,ti];tf[...,1]=0
    torch.testing.assert_close(geometry(tb.scene,tb.seed,tb.features,ti,tf,tc),
        Decoder.geometry_features(tb.scene,tb.seed,tb.features,ti,tf,object_scale=True),rtol=1e-5,atol=1e-6)
    # Two independent sheets and driven owners, including a node permutation.
    device=a.device;dtype=torch.float64
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[4.,1.,0.],[5.,1.,0.],[0.,0.,0.],[4.,1.,0.],[0.,0.,0.]]],device=device,dtype=dtype)
    q=x.new_zeros(1,7,4);q[...,3]=1;state=State(x,q,torch.zeros_like(x),torch.zeros_like(x))
    sc=NS(n=7,world=6,device=device,length=5.,kind=torch.tensor([1,1,1,1,2,2,2],device=device),
        object_id=torch.tensor([10,10,30,30,0,1,-1],device=device),rest_x=x[0].clone(),
        mass=x.new_tensor([1,1,2,2,10,10,0]),gravity=x.new_tensor([0.,0.,-9.81]),
        movable=torch.tensor([True]*6+[False],device=device),body=torch.tensor([False]*4+[True]*3,device=device))
    sc.joint_spec=NS(owners=torch.tensor([[6,4],[6,5]],device=device),drive_k=x.new_ones(2,1),drive_d=x.new_zeros(2,1),enabled=torch.ones(2,dtype=torch.bool,device=device))
    ports=PointPorts(torch.tensor([[4,0],[5,2]],device=device),torch.eye(2,device=device,dtype=dtype)[None].repeat(2,1,1),
        torch.tensor([[True,False]]*2,device=device),x.new_zeros(2,2,3),sc.body)
    sc.candidates=NS(soft=NS(ports=ports))
    c={'soft_rows':dict(raw_depth=x.new_full((1,2),.001),normal_load=x.new_tensor([[1.,4.]]),force_eligible=torch.ones(1,2,dtype=torch.bool,device=device))}
    polar=torch.cat((torch.eye(3,device=device,dtype=dtype),torch.eye(3,device=device,dtype=dtype)[:2]),0)
    f=NS(nodes=x.new_zeros(1,7,1).float(),polar=polar[None,None].repeat(1,7,1,1),material_directions=torch.eye(3,device=device,dtype=dtype)[None,None].repeat(1,7,1,1))
    si=torch.where(sc.kind==1)[0];sf=Decoder.contact_flags(sc,state,c)[:,si]
    expected=geometry(sc,state,f,si,sf,c)
    other=state.clone();other.x=other.x.clone();other.x[:,2:4]+=.3
    torch.testing.assert_close(expected[:,:2],geometry(sc,other,f,si,sf,c)[:,:2],rtol=0,atol=0)
    order=torch.tensor([2,5,0,4,1,3,6],device=device);inverse=torch.argsort(order)
    ps=NS(**{**vars(sc),**{k:getattr(sc,k)[order].clone() for k in ('kind','object_id','rest_x','mass','movable','body')}})
    ps.joint_spec=NS(**{**vars(sc.joint_spec),'owners':inverse[sc.joint_spec.owners]})
    ps.candidates=NS(soft=NS(ports=PointPorts(inverse[ports.owners],ports.weights,ports.rigid,ports.local_points,ps.body)))
    st=State(*(getattr(state,k)[:,order] for k in ('x','q','v','omega')))
    pf=NS(**{k:getattr(f,k)[:,order] for k in ('nodes','polar','material_directions')})
    pi=torch.where(ps.kind==1)[0];pr=Decoder.contact_flags(ps,st,c)[:,pi]
    permuted=geometry(ps,st,pf,pi,pr,c);lookup=torch.full((7,),-1,dtype=torch.long,device=device);lookup[pi]=torch.arange(len(pi),device=device)
    torch.testing.assert_close(expected,permuted[:,lookup[inverse[si]]],rtol=1e-5,atol=1e-6)
    if 'newton' in sys.modules:raise AssertionError('No native dynamics or collision query in feature checks')
    result=dict(status='PASS',device=a.device,old_floor_flag_feature_difference=old_floor_difference,
        new_floor_flag_feature_difference=0.,tiny_load_to_zero_feature_difference=tiny_difference,
        rigid_motion_invariance=True,mass_force_scale_invariance=True,fixed_end_legacy_geometry=True,
        packed_objects_and_permutation=True,finite_position_gradient=True,native_calls=0)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

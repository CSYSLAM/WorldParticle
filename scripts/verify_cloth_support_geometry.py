"""Check cached cloth geometry on prescribed endpoints and packed objects."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--object-scale',action='store_true')
    a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    import torch
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    torch.set_num_threads(1)
    data=torch.load(ROOT/'outputs/cloth_v46/course/cache/twist_val_00.pt',map_location='cpu',weights_only=True,mmap=True)
    frame=data['samples'][0]['frame']
    def geometry(frames,device):
        b=pack_graphs(frames,device);ids=torch.where(b.scene.kind==1)[0]
        flags=Decoder.contact_flags(b.scene,b.seed,None)[:,ids]
        g=Decoder.geometry_features(b.scene,b.seed,b.features,ids,flags,object_scale=a.object_scale)
        assert bool(torch.isfinite(g).all())
        fixed=~b.scene.movable[ids]
        assert bool(fixed.any()) and bool((g[..., -1]==1).all()),'Prescribed vertices must supply actual support'
        order=torch.arange(len(ids)-1,-1,-1,device=device)
        other=Decoder.geometry_features(b.scene,b.seed,b.features,ids[order],flags[:,order],object_scale=a.object_scale)
        error=float((other-g[:,order]).abs().max())
        assert error<5e-6,error
        if a.object_scale:
            b.scene.length*=9
            resized=Decoder.geometry_features(b.scene,b.seed,b.features,ids,flags,object_scale=True)
            assert torch.equal(g,resized),'Object geometry must not depend on surrounding robot/workspace extent'
        return g.cpu(),int(fixed.sum()),error
    reference,_,_=geometry([frame],'cpu')
    single,fixed,permutation=geometry([frame],a.device)
    packed,_,_=geometry([frame,frame],a.device)
    n=single.shape[1]
    device_error=float((single-reference).abs().max())
    packed_error=max(float((packed[:,:n]-single).abs().max()),float((packed[:,n:]-single).abs().max()))
    assert device_error<5e-6 and packed_error<5e-6,(device_error,packed_error)
    report=dict(status='PASS',device=a.device,prescribed_vertices=fixed,maximum_cpu_difference=device_error,
        object_rest_scale=a.object_scale,
        maximum_permutation_difference=permutation,maximum_packed_object_difference=packed_error,
        all_features_finite=True,prescribed_support_present=True,native_solver_calls=0)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

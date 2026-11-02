"""Compare bounded no-gradient particle endpoints to the full port formula."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    torch.set_num_threads(1);torch.manual_seed(181)
    results=[];n=17;b=2
    for dtype in (torch.float32,torch.float64):
        for count in (0,5,65549):
            for slots in (1,4):
                ids=torch.arange(count*slots).reshape(count,slots)%(n-1)
                weights=torch.rand(count,2,slots,dtype=torch.float64)+.1
                if slots==4:ids[:,-1]=-1;weights[:,:,-1]=0.
                weights=weights/weights.sum(-1,keepdim=True)
                ports=PointPorts(ids,weights,torch.zeros(count,2,dtype=torch.bool),torch.zeros(count,2,3,dtype=dtype),torch.zeros(n,dtype=torch.bool))
                x=torch.randn(b,n,3,dtype=dtype);q=torch.randn(b,n,4,dtype=dtype);com=torch.randn(n,3,dtype=dtype)
                state=State(x,q,torch.zeros_like(x),torch.zeros_like(x))
                with torch.no_grad():
                    # Independent endpoint contraction, using the port's
                    # actual normalized affine weights and padded owners.
                    zero=q[:,0,0]*0+com[0,0]*0
                    expected=((x[:,ids.clamp_min(0)][:,:,None]+zero[:,None,None,None,None])*ports.weights.to(x)[None,...,None]).sum(-2)
                    uncapped=ports.geometry(state,com,jacobian=False,point_chunk_rows=None)[0]
                    assert torch.equal(expected,uncapped)
                    for chunk in (7,65536):
                        actual,j=ports.geometry(state,com,jacobian=False,point_chunk_rows=chunk)
                        assert j is None and torch.equal(actual,expected),(dtype,count,slots,chunk)
                if count<=5:
                    # Requesting a small bound must leave the original
                    # gradient-enabled graph, including zero q/COM gradients.
                    leaves=[v.clone().requires_grad_() for v in (x,q,com)]
                    current=State(leaves[0],leaves[1],state.v,state.omega)
                    first=ports.geometry(current,leaves[2],jacobian=False,point_chunk_rows=None)[0]
                    second=ports.geometry(current,leaves[2],jacobian=False,point_chunk_rows=1)[0]
                    ga=torch.autograd.grad(first.square().sum(),leaves,retain_graph=True)
                    gb=torch.autograd.grad(second.square().sum(),leaves)
                    assert torch.equal(first,second) and all(torch.equal(a,z) for a,z in zip(ga,gb))
                results.append({'dtype':str(dtype),'batch':b,'rows':count,'owner_slots':slots,'padded_owners':slots==4,
                                'point_values_bitexact_for_chunks':[7,65536],'physical_rows_retained':count,
                                'gradient_path_preserved_when_checked':count<=5})
    out={'status':'PARTICLE_ENDPOINT_NO_GRAD_CHUNK_CPU_BITEXACT_PASS','cases':results,'case_count':len(results),
         'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
         'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/contact_ports.py').read_bytes()).hexdigest(),
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'scope':'Exact endpoint values for all physical rows, empty/uneven large batches,1/4 owners and padding, FP32/FP64. Gradient-enabled geometry is unchanged. Not full model, dense rollers, CUDA resources or training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

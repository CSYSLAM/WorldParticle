"""Verify complete contact compliance with a bounded inverse-block gather."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from wp_vbd.surface_contact_anticipation import _normal_compliance
    torch.set_num_threads(1);torch.manual_seed(110)
    cases=[]
    for dtype in (torch.float32,torch.float64):
        batch,rows,slots,nodes=3,23,4,9
        ids=torch.randint(nodes,(rows,slots))
        jacobian=torch.randn(batch,rows,slots,6,dtype=dtype)
        factor=torch.randn(batch,nodes,6,6,dtype=dtype)
        inverse=factor@factor.transpose(-1,-2)+torch.eye(6,dtype=dtype)
        expected=torch.einsum('brsi,brsij,brsj->br',jacobian,inverse[:,ids],jacobian)
        oracle=torch.stack([torch.stack([sum(jacobian[b,r,s]@inverse[b,ids[r,s]]@jacobian[b,r,s]
                                                  for s in range(slots)) for r in range(rows)]) for b in range(batch)])
        tolerance=2e-5 if dtype==torch.float32 else 2e-13
        assert torch.allclose(expected,oracle,atol=tolerance,rtol=tolerance)
        for maximum_rows in (3,7,16,16384):
            class GatherBound(TorchDispatchMode):
                def __init__(self):self.maximum_elements=0;self.calls=0
                def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                    out=func(*args,**(kwargs or {}))
                    if func==torch.ops.aten.index.Tensor and args[0].untyped_storage().data_ptr()==inverse.untyped_storage().data_ptr():
                        self.calls+=1;self.maximum_elements=max(self.maximum_elements,out.numel())
                    return out
            guard=GatherBound()
            with guard:actual=_normal_compliance(jacobian,inverse,ids,maximum_rows=maximum_rows)
            assert torch.equal(actual,expected),(dtype,maximum_rows,float((actual-expected).abs().max()))
            assert guard.calls>0 and guard.maximum_elements<=maximum_rows*slots*36
            cases.append({'dtype':str(dtype),'batch':batch,'physical_rows':rows,
                          'maximum_batch_rows_per_chunk':maximum_rows,'inverse_gather_calls':guard.calls,
                          'maximum_inverse_gather_elements':guard.maximum_elements,
                          'full_contraction_bitexact':True,
                          'independent_per_owner_quadratic_form_maximum_difference':float((actual-oracle).abs().max())})
        empty=_normal_compliance(jacobian[:,:0],inverse,ids[:0]);assert empty.shape==(batch,0)
        try:_normal_compliance(jacobian,inverse,ids,maximum_rows=0)
        except ValueError:pass
        else:raise AssertionError('Nonpositive chunk size accepted')
    result={'status':'BOUNDED_CONTACT_COMPLIANCE_FULL_ROWS_AND_GATHER_PASS','device':'cpu',
            'cases':cases,'empty_rows_verified':True,'nonpositive_chunk_size_rejected':True,
            'default_fp64_four_slot_maximum_inverse_gather_bytes':16384*4*36*8,
            'new_optimizer_updates':0,'new_training_admissions':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/surface_contact_anticipation.py').read_bytes()).hexdigest(),
            'scope':'Every physical row and its six-DOF inverse block contraction retained; only temporary inverse-block gather is chunked. Includes repeated owner indices and cross blocks. GPU backward and native quality require separate proof.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

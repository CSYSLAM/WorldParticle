"""Native integer AABB pair counter versus independent scalar enumeration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import warp as wp
    from wp_vbd.analytic_contact_capacity import _count_expanded_aabb_pairs,overlapping_pair_count
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    rng=np.random.default_rng(146);cases=[]
    def native(lo,hi):
        lower=wp.array(lo,dtype=wp.vec3,device='cpu');upper=wp.array(hi,dtype=wp.vec3,device='cpu')
        count=wp.zeros(1,dtype=wp.int64,device='cpu');invalid=wp.zeros(1,dtype=wp.int32,device='cpu')
        if len(lo):wp.launch(_count_expanded_aabb_pairs,dim=len(lo),inputs=[lower,upper,count,invalid],device='cpu')
        return int(count.numpy()[0]),int(invalid.numpy()[0])
    for n in (0,1,7,129,257):
        lo=rng.normal(size=(n,3)).astype(np.float32);hi=lo+rng.uniform(0,2,size=(n,3)).astype(np.float32)
        if n>=7:lo[1]=hi[0];hi[1]=lo[1];lo[2]=hi[2]=0.
        expected=sum(bool(np.all(lo[i]<=hi[j]) and np.all(hi[i]>=lo[j])) for i in range(n) for j in range(i+1,n))
        value,bad=native(lo,hi);assert bad==0 and value==expected==overlapping_pair_count(lo,hi)
        order=rng.permutation(n);assert native(lo[order],hi[order])==(expected,0)
        cases.append({'shapes':n,'native_and_scalar_pairs':expected,'permutation_exact':True})
    lo=np.array([[0,0,0],[1,0,0],[np.nextafter(np.float32(1),np.float32(2)),0,0]],np.float32)
    hi=np.array([[1,1,1],[2,1,1],[2,1,1]],np.float32)
    assert native(lo,hi)==(2,0) and overlapping_pair_count(lo,hi)==2
    for label,x,y in [('NaN',np.array([[np.nan,0,0]],np.float32),np.ones((1,3),np.float32)),
                       ('Inf',np.zeros((1,3),np.float32),np.array([[np.inf,1,1]],np.float32)),
                       ('reversed',np.ones((1,3),np.float32),np.zeros((1,3),np.float32))]:
        assert native(x,y)[1]>0,label
        try:overlapping_pair_count(x,y)
        except ValueError:pass
        else:raise AssertionError(label)
    result={'status':'NATIVE_INT64_AABB_COUNT_SCALAR_INVARIANTS_CPU_PASS','cases':cases,
        'touching_and_one_ulp_separation_exact':True,'NaN_infinity_reversed_bounds_flagged':True,
        'new_optimizer_updates':0,'full_vbd_prediction_calls':0,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/analytic_contact_capacity.py').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Native integer counter and scalar mathematical overlap definition. CPU only; no CUDA timing or full physical contact/trajectory claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(result['status'])


if __name__=='__main__':main()

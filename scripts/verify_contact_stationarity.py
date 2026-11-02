"""Independent incident-row oracle and scoped stationarity timing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_stationarity import incident_stationary
    torch.set_num_threads(1);generator=torch.Generator().manual_seed(20261102)
    cases=[]
    def legacy(owners,change,internal,threshold):
        result=internal.clone()
        for side in range(owners.shape[1]):
            for row,owner in enumerate(owners[:,side].tolist()):
                if owner>=0:result[:,owner]&=change[:,row]<=threshold
        return result
    for ports in (2,4):
        for rows in (0,1,257):
            owners=torch.randint(-1,13,(rows,ports),generator=generator)
            change=torch.rand(3,rows,generator=generator,dtype=torch.float64)
            if rows>1:change[0,:3]=torch.tensor([float('nan'),float('inf'),-float('inf')])
            internal=torch.rand(3,13,generator=generator)>.2
            expected=internal.clone()
            # Define the invariant by node, independently of either reduction
            # implementation: every incident row must satisfy <=threshold.
            for node in range(13):
                incident=(owners==node).any(-1)
                expected[:,node]&=(change[:,incident]<=.5).all(-1)
            actual=incident_stationary(owners,change,internal,.5)
            assert torch.equal(actual,expected) and torch.equal(actual,legacy(owners,change,internal,.5))
            cases.append({'ports':ports,'rows':rows,'batches':3,'equal':True})
    owners=torch.randint(-1,256,(4096,2),generator=generator)
    change=torch.rand(1,4096,generator=generator,dtype=torch.float64)
    internal=torch.ones(1,256,dtype=torch.bool)
    incident_stationary(owners,change,internal,.5)
    begin=time.perf_counter();old=legacy(owners,change,internal,.5);old_seconds=time.perf_counter()-begin
    begin=time.perf_counter();new=incident_stationary(owners,change,internal,.5);new_seconds=time.perf_counter()-begin
    assert torch.equal(old,new)
    result={'status':'PASS','device':'cpu','cases':cases,'single_scoped_timing':{'rows':4096,'ports':2,
            'legacy_seconds':old_seconds,'integer_reduction_seconds':new_seconds},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'module_sha256':hashlib.sha256((ROOT/'src/wp_vbd/contact_stationarity.py').read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,
            'scope':'Incident-row Boolean predicate only, including duplicate/missing owners, empty rows and NaN/infinity comparisons. Integer exactness and a single CPU helper timing; no full-model CUDA or frame-rate speed claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

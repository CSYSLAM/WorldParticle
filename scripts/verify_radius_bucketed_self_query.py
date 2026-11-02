"""Compare radius-bucketed trees with complete AABB and frozen tree queries."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType,SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--indices',type=int,nargs='+',default=[0,1400])
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_spatial import query_pairs
    torch.set_num_threads(1)
    baseline_path=ROOT/'.local/validation_cloth_twist_v117/src/wp_vbd/self_contact_spatial.py'
    baseline_bytes=subprocess.check_output(['git','show','9a999b1:src/wp_vbd/self_contact_spatial.py'],cwd=ROOT)
    assert baseline_path.read_bytes()==baseline_bytes
    spec=importlib.util.spec_from_file_location('wp_vbd._frozen_spatial_reference',baseline_path)
    baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    cases=[];negative=[]
    generator=torch.Generator().manual_seed(20261102)
    for label,offset,zero in [('multiscale',0.,False),('large_offset',1e10,False),('zero_radius',0.,True)]:
        centers=torch.randn(20,1,3,generator=generator,dtype=torch.float64)*3
        sizes=torch.logspace(-6,3,20,dtype=torch.float64)
        if zero:sizes.zero_()
        shape=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
        positions=(centers+sizes[:,None,None]*shape[None]).reshape(-1,3)+offset
        n=len(positions);triangles=torch.arange(n).reshape(-1,3)
        edges=torch.cat((triangles[:,:2],triangles[:,1:]),0)
        query=SimpleNamespace(particle_count=n,triangles=triangles,edges=edges,world=torch.zeros(n,dtype=torch.long),
                              filter_keys=(torch.tensor([1,35,80]),torch.tensor([3,20,31])),query_radius=.8,
                              chunk_size=7,device=torch.device('cpu'),rest_radius=0.,rest=positions,
                              broad_phase='chunked',responsive_particles=None)
        query._owners=MethodType(SelfContactQuery._owners,query)
        for response in [False,True]:
            query.responsive_particles=(torch.arange(n)%3==0) if response else None
            for kind in (9,10):
                full=SelfContactQuery._query_pairs(query,positions,kind,100000)
                old=baseline.query_pairs(query,positions,kind,100000)
                assert torch.equal(full,old)
                for buckets in (1,2,8,32):
                    new=query_pairs(query,positions,kind,100000,radius_buckets=buckets)
                    assert torch.equal(new,full),(label,kind,buckets)
                if len(full):
                    try:query_pairs(query,positions,kind,len(full)-1)
                    except ValueError:negative.append(label+str(response)+str(kind)+'/capacity')
                    else:raise AssertionError('Capacity overflow accepted')
                cases.append({'fixture':label,'responsive_pairs_only':response,'kind':kind,'rows':len(full),
                              'ordered_pairs_bitexact_to_full_chunked_and_original_tree':True})
    for bad in (0,-1,True,1.5):
        try:query_pairs(query,positions,9,100000,radius_buckets=bad)
        except ValueError:negative.append('invalid_bucket_count/'+repr(bad))
        else:raise AssertionError(bad)
    native=[]
    if args.data:
        import warp as wp
        import newton,newton.viewer
        from wp_vbd.self_contact_data import load_reference
        from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
        wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
        scene,states=load_reference(args.data,wp,newton,'cpu')
        scene.metadata.update(self_contact_broad_phase='kdtree',self_contact_responsive_pairs_only=True,
                              self_contact_max_rows=3000000,self_contact_motion_budget=.8)
        oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
        query=oracle.self_query;n=scene.metadata['particle_count']
        for index in args.indices:
            positions=states['x'][index,:n].clone()
            positions[scene.fixed_particle_ids]=states['history__pin_x_prev'][index]
            for kind in (9,10):
                begin=time.perf_counter();old=baseline.query_pairs(query,positions,kind,3000000);old_seconds=time.perf_counter()-begin
                begin=time.perf_counter();new=query_pairs(query,positions,kind,3000000);new_seconds=time.perf_counter()-begin
                assert torch.equal(old,new),(index,kind)
                row={'index':index,'kind':kind,'rows':len(new),'original_tree_seconds':old_seconds,
                     'bucketed_tree_seconds':new_seconds,'ordered_pairs_bitexact':True}
                native.append(row);print(json.dumps(row),flush=True)
    result={'status':'PASS','device':'cpu','synthetic_cases':cases,'negative_cases_rejected':negative,
            'native_cases':native,'source_data_sha256':sha(args.data) if args.data else None,
            'baseline_commit':'9a999b1','baseline_source_sha256':hashlib.sha256(baseline_bytes).hexdigest(),
            'implementation_sha256':sha(ROOT/'src/wp_vbd/self_contact_spatial.py'),'script_sha256':sha(Path(__file__)),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'scope':'Conservative tree prefilter only. Exact ordered pairs match the original implementation and synthetic full AABB enumeration, including response eligibility, outward rounding and capacity rejection. Native timings are single CPU pair-query measurements; unchanged complete snapshots are still large and no realtime or GPU-resource claim is made.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('synthetic_cases','negative_cases_rejected')},indent=2))


if __name__=='__main__':main()

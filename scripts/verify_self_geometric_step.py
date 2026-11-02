"""Verify analytic full-feature step caps and the saved rejected proposal."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--archive',type=Path,default=ROOT/'reports/cloth_self_contact_v67/twist_3273_path_parts_cpu_step3274.npz')
    args=p.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge,path_feasible
    from wp_vbd.self_contact_step import separating_plane_cap,proposal_scale
    from wp_vbd.data import State
    torch.set_num_threads(1);torch.manual_seed(73);torch.use_deterministic_algorithms(True)
    checks=[];samples=0
    for kind,compute in ((9,vertex_face),(10,edge_edge)):
        count=256;gap=1e-4+.005*torch.rand(count,dtype=torch.float64)
        reference=torch.zeros(count,4,3,dtype=torch.float64)
        if kind==9:
            reference[:,1,0]=.1;reference[:,2,1]=.1
            reference[:,3,0]=.02;reference[:,3,1]=.03;reference[:,3,2]=gap
        else:
            reference[:,0,0]=-.05;reference[:,1,0]=.05
            reference[:,2,1]=-.05;reference[:,3,1]=.05;reference[:,2:,2]=gap[:,None]
        geometry=compute(reference)
        current=reference+torch.randn(count,1,3,dtype=torch.float64)
        delta=.1*torch.randn_like(current)
        delta[:64]=delta[:64,:1].expand(-1,4,-1)
        delta[64:128,:,2]=0.
        cap,valid=separating_plane_cap(geometry,current,delta)
        assert bool(valid.all()) and bool((cap>0).all()) and bool((cap<=1).all())
        assert torch.equal(cap[:128],torch.ones_like(cap[:128]))
        assert not cap.requires_grad
        raw_rejected=int((~path_feasible(geometry,current+delta)).sum());assert raw_rejected>0
        minimum=float('inf')
        for time in np.linspace(0.,1.,11):
            candidate=current+float(time)*cap[:,None,None]*delta
            assert bool(path_feasible(geometry,candidate).all())
            points=candidate.numpy();axis=geometry.separating_axis.numpy()
            projected=np.sum(points*axis[:,None,:],axis=-1);split=3 if kind==9 else 2
            independent=projected[:,split:].min(-1)-projected[:,:split].max(-1)
            assert np.all(independent>0.)
            minimum=min(minimum,float(independent.min()));samples+=count
        bad=delta.clone();bad[0,0,0]=torch.nan
        invalid_cap,invalid=separating_plane_cap(geometry,current,bad)
        assert not bool(invalid[0]) and float(invalid_cap[0])==0
        checks.append({'kind':kind,'cases':count,'unscaled_path_rejections':raw_rejected,
                       'minimum_independent_projected_gap':minimum,'minimum_scale':float(cap.min())})
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd import self_contact_system as physics
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    data=ROOT/'.local/cloth_self_contact_v64/twist_authored.npz'
    scene,states=load_reference(data,wp,newton);del states
    scene.metadata.update(self_contact_max_rows=400000,self_contact_broad_phase='kdtree')
    oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    with np.load(args.archive,allow_pickle=False) as archive:
        current=State(*(torch.from_numpy(archive[k].copy()) for k in ('x','q','v','omega')))
        reference=torch.from_numpy(archive['reference'].copy());update=torch.from_numpy(archive['update'].copy())
    snapshot=oracle.self_query.snapshot(reference)
    from types import SimpleNamespace
    scene.candidates=SimpleNamespace(self_snapshot=snapshot)
    scale,valid,detail=proposal_scale(snapshot,current,update)
    assert bool(valid.all()) and 0<float(scale.min())<.0625
    raw=[];scaled=[]
    for alpha in (1.,.5,.25,.125,.0625):
        def candidate(multiplier):return State(current.x+multiplier[...,None]*update[...,:3],current.q,current.v,current.omega)
        raw.append(bool(physics.path_feasible(scene,current,candidate(torch.full_like(scale,alpha))).all()))
        scaled.append(bool(physics.path_feasible(scene,current,candidate(scale*alpha)).all()))
    assert not any(raw) and all(scaled)
    result={'status':'SELF_GEOMETRIC_CAP_CPU_PASS','unit_cases':checks,'independent_path_samples':samples,
        'actual_rejected_proposal_scale':detail,'original_five_path_results':raw,'capped_five_path_results':scaled,
        'source_archive_sha256':hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'F64 separating-plane bound, independent projected-gap witnesses and actual saved direction. Existing whole-path predicate remains unchanged. No model rollout, CUDA, training or realtime certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

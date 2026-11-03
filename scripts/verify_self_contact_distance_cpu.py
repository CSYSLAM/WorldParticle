"""Compare merit distances and derivatives with the committed full geometry."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--legacy-commit',default='c549348bf71bb280d308d5ea9c045af9068a40b4');args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    from wp_vbd import self_contact_geometry as current
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);generator=torch.Generator().manual_seed(263)
    original=subprocess.check_output(['git','show',args.legacy_commit+':src/wp_vbd/self_contact_geometry.py'],cwd=ROOT)
    legacy=types.ModuleType('wp_vbd._committed_geometry');sys.modules[legacy.__name__]=legacy
    exec(compile(original,'committed_self_contact_geometry.py','exec'),legacy.__dict__)
    cases={9:[torch.randn(512,4,3,dtype=torch.float64,generator=generator)],10:[torch.randn(512,4,3,dtype=torch.float64,generator=generator)]}
    vf=torch.tensor([[[0,0,0],[1,0,0],[0,1,0],[.2,.3,.1]],[[0,0,0],[1,0,0],[2,0,0],[.7,.1,0]]],dtype=torch.float64)
    cases[9]+=[vf,torch.zeros(1,4,3,dtype=torch.float64)]
    cases[10]+=[torch.tensor([[[-1,0,0],[1,0,0],[-1,-a,.02],[1,a,.02]] for a in (0.,1e-10,1e-7,1e-4,.2)],dtype=torch.float64),torch.zeros(1,4,3,dtype=torch.float64)]
    inputs=[];times=[0,1,180,600,900,1800,2800,3000]
    for tag in ('stiff300','soft_bulk300'):
        path=ROOT/'reports/native_asset_quality_v256'/f'{tag}_neural_cpu.json';run=json.loads(path.read_text())
        descriptor=Path(run['static_asset_descriptor']);trajectory=path.with_suffix('.npz')
        assert run['failure'] is None and run['physical_substeps']==3000 and digest(descriptor)==run['static_asset_descriptor_sha256']
        with np.load(descriptor,allow_pickle=False) as archive:faces=archive['source__tri_indices']
        with np.load(trajectory,allow_pickle=False) as archive:points=archive['particle_q'][times].astype(np.float64)
        vf_ids=[[*face,v] for face in faces for v in range(points.shape[1]) if v not in face]
        edges=sorted({tuple(sorted(pair)) for face in faces for pair in itertools.combinations(face,2)})
        ee_ids=[[*a,*b] for a,b in itertools.combinations(edges,2) if not set(a)&set(b)]
        for kind,ids in ((9,vf_ids),(10,ee_ids)):
            cases[kind].append(torch.from_numpy(points[:,np.asarray(ids)].reshape(-1,4,3)))
        inputs.append({'run_report':str(path.relative_to(ROOT)),'run_sha256':digest(path),'trajectory_sha256':digest(trajectory),'descriptor_sha256':digest(descriptor)})
    results=[]
    for kind,name in ((9,'vertex_face'),(10,'edge_edge')):
        points=torch.cat(cases[kind]);before=getattr(legacy,name);after=getattr(current,name)
        old=before(points);full=after(points);distance=after(points,distance_only=True)
        assert torch.equal(distance,old.distance)
        for key in ('reference','weights','distance','normal','separating_axis','separation_lower_bound'):
            assert torch.equal(getattr(old,key),getattr(full,key)),key
        direction=torch.randn(points.shape,dtype=torch.float64,generator=generator)
        def derivatives(compute):
            differentiable=points.detach().requires_grad_(True);value=compute(differentiable)
            first=torch.autograd.grad(value.sum(),differentiable,create_graph=True)[0]
            second=torch.autograd.grad((first*direction).sum(),differentiable)[0]
            assert bool(torch.isfinite(first).all()&torch.isfinite(second).all())
            return first,second
        old_grad=derivatives(lambda x:before(x).distance);new_grad=derivatives(lambda x:after(x,distance_only=True))
        assert all(torch.equal(a,b) for a,b in zip(old_grad,new_grad))
        empty=torch.empty(0,4,3,dtype=torch.float64)
        assert torch.equal(before(empty).distance,after(empty,distance_only=True))
        refused=0
        for invalid in (points[:1].float(),points[:1,:,:2],points[:1]*torch.nan,points[:1]*torch.inf):
            for compute in (lambda x:before(x).distance,lambda x:after(x,distance_only=True)):
                try:compute(invalid)
                except ValueError:refused+=1
                else:raise AssertionError('Invalid feature accepted')
        results.append({'kind':kind,'feature_cases':len(points),'full_geometry_bitwise_equal':True,'distance_bitwise_equal':True,
            'first_derivative_bitwise_equal':True,'second_directional_derivative_bitwise_equal':True,'invalid_feature_refusals':refused})
    result={'status':'COMMITTED_FULL_GEOMETRY_AND_DISTANCE_DERIVATIVES_BITWISE_EQUAL_CPU','device':'cpu',
        'legacy_commit':args.legacy_commit,'legacy_source_sha256':hashlib.sha256(original).hexdigest(),
        'recorded_substeps_sampled':times,'actual_recordings':inputs,'results':results,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'script_sha256':digest(Path(__file__)),'implementation_sha256':{name:digest(ROOT/'src/wp_vbd'/name) for name in ('self_contact_geometry.py','self_contact_refresh.py')},
        'scope':'Random, degenerate/nearly parallel and both real5s-recording feature inputs against frozen committed geometry. Exact values, full outputs and first/second derivatives; no complete solver rollout or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

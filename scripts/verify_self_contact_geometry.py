"""Independent active-set geometry and adversarial VF/EE path checks."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge,path_feasible
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);rng=np.random.default_rng(56)
    def vf_reference(points):
        triangle=points[:3];point=points[3];best=float('inf')
        for count in (1,2,3):
            for ids in itertools.combinations(range(3),count):
                matrix=triangle[list(ids)].T
                kkt=np.block([[matrix.T@matrix,np.ones((count,1))],[np.ones((1,count)),np.zeros((1,1))]])
                weights=np.linalg.lstsq(kkt,np.r_[matrix.T@point,1.],rcond=None)[0][:count]
                if weights.min()>=-1e-10 and abs(weights.sum()-1)<1e-8:
                    weights=weights.clip(0);weights/=weights.sum();best=min(best,np.linalg.norm(matrix@weights-point))
        return best
    def ee_reference(points):
        matrix=np.stack((points[1]-points[0],points[2]-points[3]),-1);rhs=points[2]-points[0];best=float('inf')
        for sa,sb in itertools.product((None,0.,1.),repeat=2):
            values=[sa,sb];free=[i for i,value in enumerate(values) if value is None]
            fixed=[i for i in range(2) if i not in free];target=rhs.copy()
            for i in fixed:target-=matrix[:,i]*values[i]
            if free:
                solved=np.linalg.lstsq(matrix[:,free],target,rcond=None)[0]
                for i,value in zip(free,solved):values[i]=value
            values=np.asarray(values)
            if values.min()>=-1e-10 and values.max()<=1+1e-10:
                best=min(best,np.linalg.norm(matrix@values.clip(0,1)-rhs))
        return best
    results=[];qp_max=0.;certificate_excess=0.;transformation_error=0.;path_samples=0
    for kind,compute,reference in ((9,vertex_face,vf_reference),(10,edge_edge,ee_reference)):
        cases=list(rng.normal(size=(120,4,3)))
        if kind==9:
            cases.extend([np.array([[0,0,0],[1,0,0],[0,1,0],[.2,.3,.1]]),np.zeros((4,3)),np.array([[0,0,0],[1,0,0],[2,0,0],[.7,.1,0]])])
        else:
            for angle in (0.,1e-10,1e-7,1e-4,.2):
                cases.append(np.array([[-1,0,0],[1,0,0],[-1,-angle,.02],[1,angle,.02]]))
            cases.append(np.zeros((4,3)))
        points=torch.from_numpy(np.asarray(cases,dtype=np.float64));geometry=compute(points)
        truth=np.array([reference(point) for point in points.numpy()]);actual=geometry.distance.numpy()
        difference=np.abs(actual-truth);qp_max=max(qp_max,float(difference.max()))
        assert np.all(difference<3e-9*(1+truth))
        excess=geometry.separation_lower_bound.numpy()-truth;certificate_excess=max(certificate_excess,float(excess.max()))
        assert np.all(excess<3e-9*(1+truth))
        assert bool((geometry.weights>=0).all())
        torch.testing.assert_close(geometry.weights.sum(-1),torch.ones_like(geometry.weights.sum(-1)),rtol=0,atol=1e-12)
        endpoints=torch.einsum('nps,nsi->npi',geometry.weights,points)
        torch.testing.assert_close((endpoints[:,1]-endpoints[:,0]).norm(dim=-1),geometry.distance,rtol=1e-9,atol=1e-12)
        rotation=so3.exp(torch.tensor([.3,-.2,.5],dtype=torch.float64));moved=so3.rotate(rotation,points)+points.new_tensor([2.,-3.,4.])
        transformed=compute(moved);error=float((transformed.distance-geometry.distance).abs().max());transformation_error=max(transformation_error,error)
        assert error<3e-9
        candidate=points+torch.from_numpy(rng.normal(size=points.shape))*.03
        allowed=path_feasible(geometry,candidate)
        for index in torch.where(allowed)[0].tolist():
            for time in np.linspace(0,1,17):
                value=reference((1-time)*points[index].numpy()+time*candidate[index].numpy())
                assert value>1e-12;path_samples+=1
        results.append({'kind':kind,'primitive_cases':len(points),'maximum_active_set_distance_error':float(difference.max()),
                        'positive_initial_certificates':int((geometry.separation_lower_bound>0).sum()),'random_linear_paths_admitted':int(allowed.sum())})
    # Both examples keep the original barycentric contact's frozen signed
    # separation positive at BOTH endpoints, but cross in the interior.
    vf_old=torch.tensor([[[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.],[0.,0.,.1]]],dtype=torch.float64)
    vf_new=torch.tensor([[[0.,0.,.3],[1.,-1.,-.3],[0.,1.,-.3],[0.,0.,.1]]],dtype=torch.float64)
    ee_old=torch.tensor([[[-1.,0.,0.],[1.,0.,0.],[0.,-1.,.1],[0.,1.,.1]]],dtype=torch.float64)
    ee_new=torch.tensor([[[-1.,0.,0.],[1.,0.,0.],[0.,0.,-.2],[0.,2.,.6]]],dtype=torch.float64)
    traps=[]
    for kind,compute,old,new,time in ((9,vertex_face,vf_old,vf_new,(.3+np.sqrt(1.53))/1.8),(10,edge_edge,ee_old,ee_new,(.1+np.sqrt(.17))/.8)):
        geometry=compute(old);endpoints=torch.einsum('nps,nsi->npi',geometry.weights,new)
        frozen_gap=float(((endpoints[:,1]-endpoints[:,0])*geometry.normal).sum(-1)[0])
        middle=compute((1-time)*old+time*new)
        assert frozen_gap>0 and float(middle.distance[0])<1e-12 and not bool(path_feasible(geometry,new).any())
        away=old.clone();away[:,3 if kind==9 else 2:,2]+=1.
        assert bool(path_feasible(geometry,away).all())
        traps.append({'kind':kind,'crossing_time':float(time),'frozen_contact_endpoint_signed_gap':frozen_gap,
                      'actual_interior_distance':float(middle.distance[0]),'whole_feature_path_rejected':True,'large_separating_motion_admitted':True})
    report={'status':'PASS','device':'cpu','geometry_cases':results,'maximum_active_set_distance_error':qp_max,
            'maximum_certificate_excess_over_independent_distance':certificate_excess,'maximum_rigid_transformation_distance_error':transformation_error,
            'admitted_paths_independently_sampled_points':path_samples,'adversarial_paths':traps,
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/self_contact_geometry.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'F64 feature geometry versus independent NumPy active-set constrained least squares, nearly parallel/degenerate cases and conservative whole-feature linear-path certificates. Sampling supports the certificate implementation; it is not a proof of candidate completeness or a full solver CCD guarantee.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

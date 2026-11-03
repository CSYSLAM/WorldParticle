"""Adversarial and independent convex-optimization checks of offline geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize,linprog
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.native_pair_geometry import (point_triangle_distance,segment_triangle_distance,
        segment_segment_distance,segment_box_distance,triangle_box_axis_gap,point_box_signed_distance,
        box_box_axis_gap,tet_containment,measure)
    checks={};rng=np.random.default_rng(252)
    triangle=np.array([[-3.,-2,0],[3,-2,0],[0,3,0]])
    a=np.array([0.,0,-1]);b=np.array([0.,0,1])
    assert segment_triangle_distance(a,b,triangle)==0 and point_triangle_distance(np.array([0.,0,2]),triangle)==2
    assert np.linalg.norm(triangle,axis=-1).min()>.2
    assert triangle_box_axis_gap(triangle,np.ones(3))<0
    assert np.isclose(triangle_box_axis_gap(triangle+np.array([0,0,2]),np.ones(3)),1.)
    assert np.isclose(triangle_box_axis_gap(triangle+np.array([0,0,1]),np.ones(3)),0.)
    assert np.isclose(segment_triangle_distance(a,a,triangle),1.)
    assert np.isclose(segment_segment_distance(a,b,a,b),0.)
    assert np.isclose(segment_segment_distance(a,a,b,b),2.)
    assert np.isclose(segment_box_distance(np.array([-3.,2,0]),np.array([3.,2,0]),np.ones(3)),1.)
    assert np.isclose(segment_box_distance(np.array([-3.,0,0]),np.array([3.,0,0]),np.ones(3)),0.)
    checks['face_interior_crossing_with_all_vertices_outside_detected']=True
    checks['touching_separation_degenerate_segments_and_parallel_cases']=True
    triangle_errors=[];box_errors=[];sat_mismatches=0;box_sat_mismatches=0;rigid_errors=[]
    for _ in range(80):
        tri=rng.normal(size=(3,3));p,q=rng.normal(size=(2,3));u,v=tri[1]-tri[0],tri[2]-tri[0];direction=q-p
        # Keep an independent quadratic objective, not the distance helper.
        def objective(x):
            difference=p+x[0]*direction-tri[0]-x[1]*u-x[2]*v
            return float(difference@difference)
        result=minimize(objective,[.5,.25,.25],method='SLSQP',bounds=[(0,1)]*3,
            constraints=[{'type':'ineq','fun':lambda x:1-x[1]-x[2]}],options={'ftol':1e-14,'maxiter':500})
        if not result.success:raise AssertionError(result.message)
        triangle_errors.append(abs(segment_triangle_distance(p,q,tri)-np.sqrt(max(result.fun,0))))
        h=rng.uniform(.2,1.2,size=3)
        result=minimize(lambda x:np.maximum(np.abs(p+x[0]*direction)-h,0)@np.maximum(np.abs(p+x[0]*direction)-h,0),[.5],
            method='SLSQP',bounds=[(0,1)],options={'ftol':1e-14,'maxiter':500})
        if not result.success:raise AssertionError(result.message)
        box_errors.append(abs(segment_box_distance(p,q,h)-np.sqrt(max(result.fun,0))))
        # Triangle-box overlap is independently a linear barycentric feasibility problem.
        matrix=np.stack((u,v),axis=-1)
        feasible=linprog(np.zeros(2),A_ub=np.concatenate((matrix,-matrix,[[1,1]])),
            b_ub=np.concatenate((h-tri[0],h+tri[0],[1.])),bounds=[(0,None)]*2,method='highs')
        if feasible.status not in (0,2):raise AssertionError(feasible.message)
        sat_mismatches+=int((triangle_box_axis_gap(tri,h)<=0)!=feasible.success)
        rotation=Rotation.random(random_state=rng).as_matrix();translation=rng.normal(size=3)
        observed=segment_triangle_distance(p@rotation.T+translation,q@rotation.T+translation,tri@rotation.T+translation)
        rigid_errors.append(abs(observed-segment_triangle_distance(p,q,tri)))
        other_h=rng.uniform(.2,1.2,size=3)
        feasible=linprog(np.zeros(3),A_ub=np.concatenate((np.eye(3),-np.eye(3),rotation.T,-rotation.T)),
            b_ub=np.concatenate((h,h,other_h+rotation.T@translation,other_h-rotation.T@translation)),bounds=[(None,None)]*3,method='highs')
        if feasible.status not in (0,2):raise AssertionError(feasible.message)
        first={'rotation':np.eye(3)[None],'center':np.zeros((1,3)),'scale':h}
        second={'rotation':rotation[None],'center':translation[None],'scale':other_h}
        box_sat_mismatches+=int((box_box_axis_gap(first,second)[0]<=0)!=feasible.success)
    assert max(triangle_errors)<2e-6 and max(box_errors)<2e-6 and sat_mismatches==box_sat_mismatches==0 and max(rigid_errors)<1e-11
    checks['eighty_segment_triangle_convex_optimization_comparisons']=True
    checks['eighty_segment_box_convex_optimization_comparisons']=True
    checks['eighty_triangle_box_independent_linear_programs']=True
    checks['eighty_oriented_box_pairs_independent_linear_programs']=True
    checks['eighty_rotation_translation_invariance_checks']=True
    # Real observer path, including shape-local rotation/translation and radius conventions.
    points=triangle[None];pose=np.array([[[0,0,0,0,0,0,1]]],float)
    source={'shape_type':np.array([4]),'shape_body':np.array([0]),'shape_transform':np.array([[0,0,0,0,0,0,1]],float),
        'shape_scale':np.array([[.2,1.,0]]),'particle_radius':np.full(3,.1),'tri_indices':np.array([[0,1,2]])}
    review=measure(source,points,pose)
    assert review['shape_vertex_gaps'][0]['surface_vertex']['minimum_recorded_m']>0
    assert review['shape_triangle_overlaps'][0]['recorded_steps_with_strict_overlap']==1
    # Rotating both asset geometry and body pose leaves measured physical gaps unchanged.
    rotation=Rotation.from_euler('xyz',[.4,-.7,1.1]);offset=np.array([1.,-2,.5])
    transformed=points@rotation.as_matrix().T+offset
    pose[0,0,:3]=offset;pose[0,0,3:]=rotation.as_quat()
    rotated=measure(source,transformed,pose)
    assert np.isclose(rotated['shape_triangle_overlaps'][0]['minimum_recorded_m'],review['shape_triangle_overlaps'][0]['minimum_recorded_m'])
    assert np.isclose(rotated['shape_vertex_gaps'][0]['particle_radius_surface']['minimum_recorded_m'],review['shape_vertex_gaps'][0]['particle_radius_surface']['minimum_recorded_m'])
    checks['actual_observer_catches_vertex_only_false_negative']=True
    checks['actual_observer_world_pose_and_physical_radius_conventions']=True
    tetrahedra=np.array([[[[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]]])
    interior,omissions=tet_containment(np.array([[[.1,.1,.1],[1.,1,1],[0,0,0]]]),tetrahedra,None)
    assert interior.tolist()==[[True,False,False]] and omissions==0
    degenerate=tetrahedra*0
    interior,omissions=tet_containment(np.array([[[0.,0,0]]]),degenerate,None)
    assert not interior.any() and omissions==1
    checks['strict_tet_containment_boundary_and_degenerate_omission']=True
    assert np.isclose(point_box_signed_distance(np.zeros(3),np.ones(3)),-1.)
    result={'status':'OFFLINE_NATIVE_PRIMITIVE_PAIR_GEOMETRY_VERIFIED','checks':checks,
        'maximum_segment_triangle_distance_error_m':float(max(triangle_errors)),
        'maximum_segment_box_distance_error_m':float(max(box_errors)),
        'triangle_box_lp_mismatches':sat_mismatches,'oriented_box_pair_lp_mismatches':box_sat_mismatches,
        'maximum_rigid_transform_error_m':float(max(rigid_errors)),
        'full_vbd_prediction_calls':0,'neural_response_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':hashlib.sha256((ROOT/'src/wp_vbd/native_pair_geometry.py').read_bytes()).hexdigest(),
        'scope':'Independent geometric helper validation on explicit synthetic adversarial primitives. This does not certify any physical trajectory, full containment coverage or continuous collision avoidance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

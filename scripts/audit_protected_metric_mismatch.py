"""A protected preconditioner direction need not be an exact physical solve."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    h=np.eye(3);a=np.diag([.1,1.,2.]);q=np.eye(3)[:,:1];c=q@q.T;p=np.eye(3)-c@h;r=q[:,0]
    rows=[]
    for seed in range(5):
        z=np.random.default_rng(seed).normal(size=(3,3));b=z@z.T+np.eye(3)
        response=c+p@b@p.T
        assert np.array_equal(response@r,r)
        assert np.array_equal((np.eye(3)-h@c)@r,np.zeros(3))
        rows.append(float((response@r)[0]))
    exact=np.linalg.solve(a,r);correct=q@np.linalg.solve(q.T@a@q,q.T)
    assert np.allclose(correct@r,exact)
    report={'status':'PROTECTED_METRIC_MISMATCH_COUNTEREXAMPLE_CONFIRMED',
        'physical_tangent_A_diagonal':a.diagonal().tolist(),'positive_preconditioner_H_diagonal':h.diagonal().tolist(),
        'protected_direction_response_for_five_arbitrary_spd_complements':rows,'exact_physical_response':exact.tolist(),
        'relative_response_error':float(np.linalg.norm(r-exact)/np.linalg.norm(exact)),
        'four_unrelaxed_iterations_remaining_error_fraction':float(.9**4),
        'correct_physical_coarse_metric_response':(correct@r).tolist(),
        'finding':'If the true force tangent differs from H on protected Q, complementary learning cannot change that direction when its complementary residual is zero. P_theta H Q=Q does not imply P_theta A Q=Q.',
        'next_check':'Measure actual coarse directional force/energy tangents before treating approximate soft modes as fully protected, or use a separately validated small physical coarse metric.',
        'scope':'Exact SPD linear algebra counterexample. Not a diagnosis of any particular nonlinear demo or proof that this is the cause of the current mixed/rod regressions. No model/data changes or quality acceptance.'}
    (ROOT/'reports/shared_vector_v19/protected_metric_counterexample.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

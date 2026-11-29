"""Check distinct student/reference pasts in cloth quadrature supervision."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.data import State
    from wp_vbd.direct_objective import DirectObjective
    torch.set_num_threads(1)
    data=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True)
    b=pack_graphs([data['samples'][0]['frame']]);obj=DirectObjective(b.scene);h=b.frames[0]['dt']
    value,terms=obj.surface_dynamics(b.target,b.target,b.start,h,previous_target=b.start)
    assert float(value)<1e-18, 'Matching moving native trajectories must incur zero defect loss'
    cloth=torch.where((b.scene.kind==1)&b.scene.movable)[0]
    x=b.start.x.clone();x[:,cloth[len(cloth)//2],2]+=.002;x.requires_grad_()
    previous=State(x,b.start.q,b.start.v,b.start.omega)
    loss,changed=obj.surface_dynamics(b.target,b.target,previous,h,previous_target=b.start)
    loss.backward()
    assert changed['surface_hinge_quadrature']>0
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm()>0
    # Sharing the wrong past would cancel this real integration mismatch.
    old,_=obj.surface_dynamics(b.target,b.target,previous,h)
    assert float(old)<1e-18
    shifted=State(b.start.x+.4,b.start.q,b.start.v+.3,b.start.omega)
    shifted_loss,_=obj.surface_dynamics(b.target,b.target,shifted,h,previous_target=b.start)
    assert float(shifted_loss)<1e-15, 'Material hinge quadrature must ignore bulk motion'
    phase=b.target.clone();phase.x[:,cloth[len(cloth)//2],2]+=.001
    _,one=obj.surface_increment(phase,b.target,b.start,h)
    _,window=obj.surface_increment(phase,b.target,b.start,h,position_interval=20*h,position_floor=.0005)
    assert window['surface_deformation_increment']<one['surface_deformation_increment']
    _,early_fixed=obj.surface_increment(phase,b.target,b.start,h,position_interval=.1,position_tolerance=.005)
    _,late_fixed=obj.surface_increment(phase,b.target,b.start,h,position_interval=4.,position_tolerance=.005)
    assert torch.equal(early_fixed['surface_deformation_increment'],late_fixed['surface_deformation_increment'])
    assert late_fixed['surface_deformation_increment']>0, 'Hanging pose error must remain observable at late times'
    report=dict(status='PASS',matching_native_dynamics_zero_loss=True,
        distinct_previous_states_detected=True,previous_student_gradient=float(x.grad.norm()),
        wrong_shared_previous_loss=float(old),correct_quadrature_mismatch=float(changed['surface_hinge_quadrature']),
        material_bulk_motion_invariant=True,rollout_position_tolerance_accounts_for_elapsed_time=True,
        fixed_material_pose_supervision_does_not_decay_with_elapsed_time=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

"""Check intrinsic training motion under a moving robot/world frame."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    from wp_vbd.material_frame import in_tool_frame
    from wp_vbd.franka_cloth_corner_scene import TOOL_OFFSET
    from wp_vbd.direct_objective import DirectObjective
    torch.set_num_threads(1)
    sample=torch.load(ROOT/'outputs/cloth_v46/own_panel_training_native_pairs.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][0]
    batch=pack_graphs([sample['frame']],'cpu');original=batch.target;n=int((batch.scene.kind==1).sum());wrist=n+6
    rotation=so3.exp(original.x.new_tensor([.3,-.2,.4]));translation=original.x.new_tensor([.2,-.4,.3])
    transport=original.x.new_tensor([.1,-.2,.05]);angular=original.x.new_tensor([.2,.3,-.1])
    rotated=so3.rotate(rotation,original.x)
    moved=State(rotated+translation,so3.multiply(rotation,original.q),
        so3.rotate(rotation,original.v)+transport+torch.linalg.cross(angular.expand_as(rotated),rotated),
        so3.rotate(rotation,original.omega)+angular)
    local=in_tool_frame(batch.scene,original,wrist,TOOL_OFFSET)
    other=in_tool_frame(batch.scene,moved,wrist,TOOL_OFFSET)
    errors={k:float((getattr(local,k)-getattr(other,k)).abs().max()) for k in ('x','v','omega')}
    assert max(errors.values())<1e-10,errors
    objective=DirectObjective(batch.scene)
    matching,_=objective.surface_increment(other,local,local,1/180,position_interval=.2,position_floor=.0005)
    changed=other.x.clone();changed[0,80,0]+=.002;changed.requires_grad_(True)
    altered=State(changed,other.q,other.v,other.omega)
    deformation,_=objective.surface_increment(altered,local,local,1/180,position_interval=.2,position_floor=.0005)
    deformation.backward()
    assert matching<1e-15 and deformation>0 and changed.grad.norm()>0 and torch.isfinite(changed.grad).all()
    report=dict(status='PASS',moving_frame_maximum_errors=errors,rigid_transport_shape_loss=float(matching),
        real_deformation_loss=float(deformation.detach()),deformation_gradient_norm=float(changed.grad.norm()),
        native_calls=0,scope='Loss coordinates only; no inference state alignment or trajectory changes')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()

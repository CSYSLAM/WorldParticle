"""Check the training-only panel loss against saved-geometry task metrics."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('native','recording','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    import torch
    from wp_vbd.cloth_closed_loop import NativePanelMoments
    from wp_vbd.cloth_drape_metrics import drape_metrics
    from wp_vbd import math3d as so3
    torch.set_num_threads(1)
    run=json.loads((a.recording/'run.json').read_text())
    native_run=json.loads((a.native/'run.json').read_text())
    with np.load(a.native/'trajectory.npz') as z:
        initial=z['particle_position'][0].copy();target=z['particle_position'][-1].copy();faces=z['faces'].copy()
    continuation_initial=initial.copy()
    continuation=native_run['mode']=='continuous_pure_vbd_continuation'
    if continuation:
        with np.load(Path(native_run['source_motor_schedule'])/'trajectory.npz') as z:
            initial=z['particle_position'][0].copy()
    with np.load(a.recording/'trajectory.npz') as z:
        assert np.array_equal(initial,z['particle_position'][0])
        assert np.array_equal(faces,z['faces'])
        position=z['particle_position'][-1].copy()
    panel=NativePanelMoments(initial,faces,run['corner_id'])
    own=torch.tensor(position,dtype=torch.float64)[None].requires_grad_()
    reference=torch.tensor(target,dtype=torch.float64)[None]
    measure=panel.values(own)
    offline=drape_metrics(initial,position,faces,run['corner_id'])
    errors=dict(width=abs(float(measure[0,1].detach())-offline['panel_width_ratio']),
                normal_coherence=abs(float(measure[0,3].detach())-offline['panel_normal_coherence']))
    assert max(errors.values())<1e-8
    assert float(panel.penalty(reference,reference))<1e-18
    loss=panel.penalty(own,reference)
    loss.backward()
    assert float(loss)>0 and torch.isfinite(own.grad).all() and own.grad.norm()>0
    rotation=so3.exp(torch.tensor([.4,-.6,.2],dtype=torch.float64))
    transformed=panel.penalty(so3.rotate(rotation,own.detach())+2.,so3.rotate(rotation,reference)+2.)
    assert abs(float(transformed-loss.detach()))<1e-10
    report=dict(status='PASS',offline_metric_errors=errors,self_reference_zero_loss=True,
        continuation_reference=continuation,
        lifted_phase_weight=float(panel.lifted_weight(reference)),
        rebased_phase_weight=float(NativePanelMoments(continuation_initial,faces,run['corner_id']).lifted_weight(reference)),
        rigid_frame_invariant=True,nonzero_finite_material_gradient=float(own.grad.norm()),
        observed_model_panel_loss=float(loss.detach()),native_calls=0,optimizer_updates=0,
        scope='Training-only broad-panel spectrum/coherence; no state edits or renderer changes')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

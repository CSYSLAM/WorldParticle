"""Autonomous learned recovery from one recorded own state and its history.

Use Native continuation controls only after reset. Reference future states
are read for descriptive comparisons after the rollout, never to advance it.
This short recovery screen does not certify a complete frame-zero task.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference','initial-own-prefixes','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,default=60)
    a=p.parse_args()
    if a.steps<1:p.error('Positive recovery interval count required')
    a.output.mkdir(parents=True,exist_ok=False)
    checkpoint=a.output/'model.pt';shutil.copy2(a.checkpoint,checkpoint)
    os.environ.update(WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'),
        WP_VBD_STATE_RESIDENCY='native',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,IntrinsicClothShape
    from wp_vbd.cloth_drape_metrics import drape_metrics
    from native_continuation_history import load_initial_history
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def forbid(*args,**kw):raise AssertionError('Native dynamics forbidden during learned recovery')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=cls.step=forbid
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(configure(dict(saved['model_config']),'assembly')).eval().requires_grad_(False)
    model.load_state_dict(saved['model'])
    env=ClothReferenceWindow(a.reference,model,wp,newton,'cpu')
    if a.steps>=len(env.arrays['physical_time']):raise ValueError('Recovery exceeds available controls')
    env.initial_history,history_report=load_initial_history(a.initial_own_prefixes,env.run,env.arrays,saved['model'])
    env.target=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No teacher states inside recovery'))
    env.reset(0);shape=IntrinsicClothShape(env)
    with np.load(Path(env.run['source_motor_schedule'])/'trajectory.npz') as tape:
        rest=tape['particle_position'][0].copy()
    faces=env.e.model.tri_indices.numpy();n=env.e.model.particle_count;rows=[];positions=[]
    calls=[0];hook=model.protected_response.hierarchy.register_forward_hook(lambda *a:calls.__setitem__(0,calls[0]+1))
    def record(step):
        state=env.state;points=state.x[0,:n].detach().cpu().numpy();positions.append(points.copy())
        stretch,area=shape.values(state)
        row=dict(step=step,maximum_stretch=float(stretch.max()),minimum_area=float(area.min()),
            corner_tool_distance_m=float(env.corner_tool_distance(state)),
            **drape_metrics(rest,points,faces,env.e.corner_id))
        rows.append(row)
        if step%15==0:print(json.dumps(row),flush=True)
    try:
        record(0)
        for step in range(1,a.steps+1):env.inference_step();record(step)
        env.assert_reference_unchanged()
    finally:hook.remove()
    # Teacher positions only enter comparison after all learned transitions.
    native=[drape_metrics(rest,env.arrays['particle_position'][i],faces,env.e.corner_id)
            for i in (0,a.steps)]
    np.savez_compressed(a.output/'material_trajectory.npz',particle_position=np.asarray(positions),
        physical_time=np.arange(a.steps+1)/180,faces=faces)
    result=dict(status='AUTONOMOUS_RECOVERY_SCREEN_COMPLETE',qualified=False,
        checkpoint_sha256=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
        checkpoint_step=saved.get('step'),history=history_report,steps=a.steps,
        neural_calls=calls[0],native_calls=0,teacher_state_resets_after_initialization=0,
        initial=rows[0],final=rows[-1],native_initial=native[0],native_final=native[1],
        maximum_stretch=max(r['maximum_stretch'] for r in rows),
        maximum_tool_gap_m=max(r['corner_tool_distance_m'] for r in rows),samples=rows,scope=__doc__)
    (a.output/'recovery.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','history','scope')},indent=2))


if __name__=='__main__':main()

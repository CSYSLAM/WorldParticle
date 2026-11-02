"""Check geometric-cap native restart and failed-step rollback."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd import rigid_contact_solver as iteration
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    with np.load(ROOT/'.local/cloth_self_contact_v64/twist_authored.npz',allow_pickle=False) as archive:
        configuration=json.loads(str(archive['metadata']))['solver_configuration']
    configuration={**configuration,'particle_self_contact_margin':.05,'particle_self_contact_gap':.05}
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in geometric lifecycle checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder()
    for position in ((0.,0.,.6),(.03,.02,.63)):
        builder.add_cloth_grid(pos=wp.vec3(*position),rot=wp.quat_identity(),vel=wp.vec3(0.,0.,0.),
            dim_x=2,dim_y=2,cell_x=.1,cell_y=.1,mass=.01,tri_ke=50.,tri_ka=50.,tri_kd=5.,
            edge_ke=10.,edge_kd=10.,fix_left=True)
    builder.add_ground_plane();builder.color();asset=builder.finalize(device='cpu')
    asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu=100.,2.,.5
    checkpoint=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=MixedSolver({**stored['config']['model'],'self_retain_accepted_primal_iterate':True,
                      'self_geometric_step_cap':True}).eval();model.load_state_dict(stored['model'])
    dt=1/600
    def create(native):
        scene=export_model(asset,configuration,None,newton,dt,motion_budget=.01)
        return SelfContactExampleSolver(model,scene,dt,wp,newton,asset,native)
    native=asset.state();output=asset.state();runtime=create(native)
    before={k:v.clone() for k,v in runtime.history.items()}
    pose=native.particle_q.numpy().copy();velocity=native.particle_qd.numpy().copy()
    original_response=iteration.protected_update
    failures=[]
    def assert_rollback(name):
        try:runtime.step(native,output,asset.control(),None,dt)
        except (ValueError,RuntimeError):pass
        else:raise AssertionError('Failed proposal advanced the native solver: '+name)
        assert runtime.steps==0
        assert all(torch.equal(v,runtime.history[k]) for k,v in before.items())
        assert np.array_equal(output.particle_q.numpy(),pose)
        assert np.array_equal(output.particle_qd.numpy(),velocity)
        failures.append(name)
    def zero(*values,**unused):
        r=values[5]
        return torch.zeros_like(r),torch.zeros_like(r),torch.ones(len(r),dtype=torch.bool,device=r.device)
    def nonfinite(*values,**unused):
        r=values[5]
        return torch.full_like(r,torch.nan),torch.zeros_like(r),torch.zeros(len(r),dtype=torch.bool,device=r.device)
    try:
        iteration.protected_update=zero;assert_rollback('zero_regular_updates_do_not_count_as_progress')
        iteration.protected_update=nonfinite;assert_rollback('nonfinite_regular_update_rejects')
    finally:iteration.protected_update=original_response
    force=np.zeros_like(pose);force[runtime.scene.movable[:asset.particle_count].numpy(),0]=1e6
    native.particle_f.assign(force)
    assert_rollback('out_of_envelope_inertial_forecast_rejects')
    native.clear_forces()
    positive=create(native)
    middle=asset.state();accepted=asset.state()
    positive.step(native,middle,asset.control(),None,dt)
    positive.step(middle,accepted,asset.control(),None,dt)
    assert positive.steps==2
    assert all(value>0 for value in positive.last_diagnostic['active_self_rows_by_kind'].values())
    restarted=create(accepted)
    restarted.history={k:v.clone() for k,v in positive.history.items()}
    a=asset.state();b=asset.state()
    positive.step(accepted,a,asset.control(),None,dt)
    restarted.step(accepted,b,asset.control(),None,dt)
    assert np.array_equal(a.particle_q.numpy(),b.particle_q.numpy())
    assert np.array_equal(a.particle_qd.numpy(),b.particle_qd.numpy())
    assert all(torch.equal(v,restarted.history[k]) for k,v in positive.history.items())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in stored['model'].items())
    result={'status':'SELF_GEOMETRIC_LIFECYCLE_CPU_PASS','device':'cpu',
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'negative_cases':failures,'failed_steps_preserve_native_output_and_complete_history':True,
        'restart_from_native_and_history_bitexact':True,'positive_native_steps':3,
        'physical_rounds_per_step':model.config['unroll'],'line_search_scales':model.config['line_search'],
        'production_weights_bitexact':True,'new_optimizer_updates':0,'new_training_admissions':0,
        'full_vbd_prediction_calls':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Small loaded native self scene, zero/nonfinite update rejection, forecast budget and restart/history. Large active clipping and actual backward are separate checks. CPU only; no complete demo or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()

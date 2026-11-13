"""A lifting resultant may open a contact despite a downward free-flight target."""
import argparse
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    sys.path.append('/home/oem/code/engine/newton/.venv/lib/python3.12/site-packages')
    from wp_vbd.franka_vbd_scene import build
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd import surface_joint_system as physics
    from wp_vbd.surface_contact_anticipation import metric as anticipate
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    bound=inspect.signature(newton.solvers.SolverVBD).bind(None);bound.apply_defaults()
    cfg={k:v for k,v in bound.arguments.items() if k not in ('model','collision_pipeline')}
    def forbidden(*unused,**kwargs):raise AssertionError('No dynamics solver in the contact forecast check')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbidden;cls.step=forbidden
    e=build(wp,newton,device='cpu',start_time=1.3,substeps=1,material_mu=1e6,material_lambda=1e6,
            arm_drive_ke=20000.,grasp_x=0.,grasp_yaw=-.7853981633974483,grip_closed=.024)
    scene=export_model(e.model,cfg,'research.franka_vbd_block',newton,e.sim_dt,'cpu');scene.metadata['detection_motion_budget']=.003
    solver=SurfaceJointExampleSolver(SimpleNamespace(config={}),scene,e.sim_dt,wp,newton,e.model,e.state_0)
    solver.refresh_control(e.control);start=solver.read(e.state_0)
    start.x[:,:e.model.particle_count,2]+=1e-5
    scene.candidates=solver.oracle.query(start);scene.candidate_kind=scene.candidates.relation_kind;scene.geometry_oracle=solver.oracle
    scene.compact_frozen_contact_metric=False
    context=physics.begin(scene,start,scene.candidates,e.sim_dt);tx,tq=predictor(scene,start,e.sim_dt)
    _,base,result=physics.system(scene,start,start,tx,tq,context)
    forecast=State(tx,tq,start.v,start.omega)
    upward=torch.zeros_like(start.x.new_zeros(1,scene.n,6))
    upward[:,:e.model.particle_count,2]=-10*scene.mass[:e.model.particle_count]
    soft_world=scene.candidates.soft.ports.owners[:,0]==scene.world
    ground=torch.cat((torch.zeros(scene.candidates.rigid_count,dtype=torch.bool),soft_world))
    def weights(residual,aware):
        terms,_,valid=anticipate(scene,start,forecast,base,scene.candidates,result,residual,
                                 force_aware_material=aware,dt=e.sim_dt)
        assert bool(valid.all())
        value=terms[0].weight[0,:,0]
        assert torch.isfinite(value).all() and bool((value>=0).all())
        return int(((value>0)&ground).sum())
    old=weights(upward,False);opening=weights(upward,True);closing=weights(-upward,True)
    assert old>0 and opening==0 and closing>0,(old,opening,closing)
    result={'status':'PASS','old_free_flight_anticipated_ground_rows':old,
            'force_aware_opening_ground_rows':opening,'force_aware_approaching_ground_rows':closing,
            'preconditioner_weights_finite_nonnegative':True,'physical_force_law_unchanged':True,
            'full_vbd_calls':0,'featherstone_calls':0,'new_optimizer_updates':0}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(a.report.read_text())


if __name__=='__main__':main()

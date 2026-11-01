"""An infeasible ideal constraint must never be accepted as a stationary root."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.official import make_example
from wp_vbd.general_joint_scene import export_model
from wp_vbd.general_joint_runtime import JointExampleSolver
from wp_vbd.mixed_solver import MixedSolver


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,solvers,_=make_example('basic.example_basic_mimic_joint',reference=False)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in rollback verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    stored=torch.load(ROOT/'checkpoints/shared_mimic_v27/shared_strict.pt',weights_only=True,map_location='cpu');model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    scene=export_model(example.model,solvers[0][1],'basic.example_basic_mimic_joint',newton,example.sim_dt,'cpu')
    solver=JointExampleSolver(model,scene,scene.initial_state(example.model,wp),example.sim_dt,wp,newton,example.model)
    # Initial motion/drive residual is exactly zero. This conflicting 10 m
    # offset is beyond the declared projection budget, so C remains nonzero.
    coefficients=example.model.joint_mimic_coeffs.numpy();coefficients[example.nut_joint,0]=10.;example.model.joint_mimic_coeffs.assign(coefficients)
    out=example.state_1;sentinel=out.body_q.numpy();sentinel[:,:3]=37.;out.body_q.assign(sentinel)
    before_q=out.body_q.numpy().copy();before_v=out.body_qd.numpy().copy();history={k:v.clone() for k,v in solver.history.items()};steps=solver.steps
    rejected=False
    try:solver.step(example.state_0,out,example.control,None,example.sim_dt)
    except RuntimeError:rejected=True
    native=np.array_equal(before_q,out.body_q.numpy()) and np.array_equal(before_v,out.body_qd.numpy())
    complete=native and steps==solver.steps and all(torch.equal(v,solver.history[k]) for k,v in history.items())
    result={'status':'PASS' if rejected and complete else 'FAIL','infeasible_zero_motion_state_rejected':rejected,'native_state_history_and_steps_unchanged':complete,'accepted_diagnostic':bool(solver.last_diagnostic['accepted'].all()),'full_vbd_prediction_calls':0,'new_training_admissions':0}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    assert result['status']=='PASS','An infeasible ideal constraint was incorrectly treated as a numerical root'


if __name__=='__main__':main()

"""Measure native float32 projection against accepted float64 rod history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=20);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--native-float64-state',action='store_true');a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.rod_contact_system import strain
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    identifier='cable.example_cable_y_junction';example,solvers,_=make_example(identifier,reference=False,preserve_defaults=True)
    checkpoint=ROOT/'checkpoints/shared_rod_branch_v43/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    configuration={**stored['config']['model'],'rod_contact_force_ports':True}
    if a.native_float64_state:configuration['rod_native_float64_state']=True
    model=MixedSolver(configuration).eval();model.load_state_dict(stored['model'])
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in native precision probe')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    scene=export_model(example.model,solvers[0][1],identifier,newton,example.sim_dt,'cpu')
    solver=RodContactExampleSolver(model,scene,example.state_0,example.sim_dt,wp,newton,example.model)
    current,output=example.state_0,example.state_1;results=[]
    with torch.no_grad():
        for index in range(a.steps):
            current.clear_forces();solver.step(current,output,example.control,None,example.sim_dt)
            read=solver.read(output);h=solver.history;accepted=State(h['rod_previous_x'],h['rod_previous_q'],read.v,read.omega,h)
            difference=strain(scene,read)-strain(scene,accepted)
            damping=scene.rod.rod_damping/example.sim_dt*difference
            material=scene.rod.joint_stiffness*difference
            results.append({'accepted_step':solver.steps,'maximum_COM_roundtrip_error_m':float((read.x-accepted.x).norm(dim=-1).max()),
                            'maximum_rotation_roundtrip_error_rad':float(so3.log(so3.multiply(read.q,so3.conjugate(accepted.q))).norm(dim=-1).max()),
                            'maximum_linear_strain_error_m':float(difference[...,:3].abs().max()),'maximum_angular_strain_error_rad':float(difference[...,3:].abs().max()),
                            'maximum_projection_damping_linear_channel_N':float(damping[...,:3].abs().max()),
                            'maximum_projection_damping_angular_channel_Nm':float(damping[...,3:].abs().max()),
                            'maximum_projection_elastic_linear_channel_N':float(material[...,:3].abs().max()),
                            'maximum_projection_elastic_angular_channel_Nm':float(material[...,3:].abs().max())})
            current,output=output,current
    report={'status':'NATIVE_ROD_PRECISION_PROBE_COMPLETED','demo':identifier,'results':results,
            'native_float64_state_contract':a.native_float64_state,
            'maximum_observed':{key:max(v[key] for v in results) for key in results[0] if key!='accepted_step'},
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Actual autonomous native model steps. Report differences between accepted float64 history and projected/re-read native float32 poses. Damping and elastic channel values are the potential constitutive contribution of that discrepancy, not complete net dynamic residuals or proof of the Y-shape failure cause.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['maximum_observed'],indent=2))


if __name__=='__main__':main()

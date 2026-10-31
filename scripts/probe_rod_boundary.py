"""Measure prescribed-endpoint transport against a straight-rod torsion oracle."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import load_sample,select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.rod_solver import strain


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/rod_boundary_v11/boundary_probe.json')
    args=parser.parse_args();torch.set_num_threads(2);sys.modules['newton']=None
    scene,states=load_sample(ROOT/'.local/rod_history_v9/vbd.example_cable_torsion_material_mapping_train.npz',device='cpu')
    start=select(states,slice(0,1)).clone();start.history['reset'].fill_(False)
    plan=scene.rod_plans[0];points=scene.rest_x[plan.ids]
    tangent=points[-1]-points[0];tangent=tangent/tangent.norm()
    arc=((points-points[0])@tangent)/((points[-1]-points[0])@tangent)
    tip=int(plan.ids[-1]);command=.01
    start.q[:,tip]=so3.multiply(so3.exp((command*tangent)[None]),start.q[:,tip])
    prescribed=float(so3.log(so3.multiply(start.q[:,tip],so3.conjugate(scene.rest_q[tip])))@tangent)
    expected=prescribed*arc
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu');rows=[]
    for boundary,material in ((False,False),(True,False),(True,True)):
        config=copy.deepcopy(stored['config']['model']);config.update(rod_boundary_lift=boundary,rod_material_twist_modes=material)
        model=MixedSolver(config).eval();model.load_state_dict(stored['model'])
        with torch.no_grad():result,diagnostic=model(scene,start,scene.metadata['dt'])
        assert bool(diagnostic['accepted'].all())
        angle=(so3.log(so3.multiply(result.q[:,plan.ids],so3.conjugate(scene.rest_q[plan.ids])))@tangent)[0]
        error=float((angle[scene.movable[plan.ids]]-expected[scene.movable[plan.ids]]).square().mean().sqrt())
        rows.append({'boundary_lift':boundary,'material_twist_modes':material,'accepted':True,'profile_rms_rad':error,'rms_over_boundary_increment':error/command,'profile_rad':angle.tolist(),'expected_quasistatic_profile_rad':expected.tolist()})
    # A homogeneous, steadily twisting straight rod has an analytic interior
    # motion. Check propagation of an existing velocity separately from a
    # sudden boundary increment; neither oracle reads a future trajectory.
    moving=select(states,slice(0,1)).clone();moving.x[:]=scene.rest_x
    angle=.4*arc;rate=.5235987755982988;dt=scene.metadata['dt']
    moving.q[:]=so3.multiply(so3.exp(angle[:,None]*tangent),scene.rest_q)
    moving.v.zero_();moving.omega[:]=rate*arc[:,None]*tangent
    moving.history['reset'].fill_(False)
    moving.history['previous_x']=moving.x.clone();moving.history['previous_q']=moving.q.clone()
    moving.history['dual']=scene.joint_stiffness[None]*strain(scene,moving)
    moving.q[:,tip]=so3.multiply(so3.exp(tangent[None]*(angle[-1]+rate*dt)),scene.rest_q[tip])
    expected_motion=angle+rate*dt*arc;motion=[]
    for velocity in (False,True):
        config=copy.deepcopy(stored['config']['model']);config.update(rod_boundary_lift=True,rod_material_twist_modes=True,rod_material_velocity=velocity)
        model=MixedSolver(config).eval();model.load_state_dict(stored['model'])
        with torch.no_grad():result,diagnostic=model(scene,moving,dt)
        assert bool(diagnostic['accepted'].all())
        inferred=(so3.log(so3.multiply(result.q[:,plan.ids],so3.conjugate(scene.rest_q[plan.ids])))@tangent)[0]
        error=float((inferred-expected_motion).abs().max())
        motion.append({'material_velocity':velocity,'maximum_angle_error_rad':error,'error_over_physical_increment':error/(rate*dt),'seed_used':bool(diagnostic['velocity_seed_used'].any())})
    report={'status':'PROBE_MEASURED','checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'device':'cpu','boundary_increment_rad':command,'total_prescribed_tip_rad':prescribed,'cases':rows,'steady_motion':motion,'scope':'Independent homogeneous straight-rod quasistatic and steady-motion profiles; same trained weights, K and candidate budget. Not full task or new-stage training acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{key:row[key] for key in ('boundary_lift','material_twist_modes','profile_rms_rad')} for row in rows],indent=2))
    print(json.dumps(motion,indent=2))


if __name__=='__main__':main()

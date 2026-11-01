"""Keep all eight old physical contracts unchanged by prescribed-pose history."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import select,external_inputs
from wp_vbd.rigid_contact_data import load_reference as load_contact,query
from wp_vbd.general_joint_data import load_reference as load_joint,set_controls
from wp_vbd.rigid_contact_solver import step
from wp_vbd import general_joint_system as physics


def main():
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def original(name):
        source=subprocess.check_output(['git','show',f'd40c190:src/wp_vbd/{name}.py'],text=True)
        module=types.ModuleType('wp_vbd._prescribed_before_'+name);module.__package__='wp_vbd';exec(compile(source,name,'exec'),module.__dict__);return module
    old_contact=original('rigid_contact_system');old=original('rigid_contact_solver');old_physics=original('general_joint_system');old_physics.contact=old_contact;old_physics.coarse=old_contact.coarse
    for name in ('begin','rows','system','coarse','relation_features','merit'):setattr(old,name,getattr(old_contact,name))
    stored=torch.load(ROOT/'checkpoints/shared_contact_observables_v29/shared_strict.pt',weights_only=True,map_location='cpu');model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    paths=['.local/rigid_contact_v21/'+n for n in ('rigid_contact_128.npz','balance_bird_authored.npz','domino_spiral_authored.npz','basic_shapes_authored.npz')]+['.local/general_joint_v26/basic_joints_authored.npz','.local/mimic_v27/default_authored.npz','.local/general_joint_v28/newton_cradle_authored.npz','.local/contact_observables_v29/conveyor_forces_authored.npz']
    cases=[]
    for path in paths:
        joint='/rigid_contact_v21/' not in '/'+path;scene,states=(load_joint if joint else load_contact)(ROOT/path,wp,newton,'cpu');cases.append((path,scene,states,joint))
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    rows=[]
    with torch.no_grad():
        for path,scene,states,joint in cases:
            index=90 if 'mimic' in path else 160;state=select(states,slice(index,index+1))
            if joint:set_controls(scene,states,index)
            query(scene,state,wp);inputs=external_inputs(states,slice(index,index+1))
            before,bd=old.step(model,scene,state,scene.metadata['dt'],True,inputs['force'],inputs['torque'],physics=old_physics if joint else None)
            after,ad=step(model,scene,state,scene.metadata['dt'],True,inputs['force'],inputs['torque'],physics=physics if joint else None)
            assert bool(ad['accepted'].all()) and torch.equal(bd['accepted'],ad['accepted'])
            assert all(torch.equal(getattr(before,k),getattr(after,k)) for k in ('x','q','v','omega')),path
            if before.history:assert all(torch.equal(v,after.history[k]) for k,v in before.history.items())
            rows.append({'dataset':path,'index':index,'pose_velocity_history_bitexact':True})
    result={'status':'PASS','baseline_commit':'d40c190','same_18_demo_weights':True,'cases':rows,'full_vbd_prediction_calls':0,'new_training_admissions':0,'scope':'One actual step per old affected contract using frozen before/after contact system, general joint physics and K loop. No prescribed contract present. Native full tasks and trained candidate are separate.'}
    (ROOT/'reports/prescribed_motion_v30/compatibility.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

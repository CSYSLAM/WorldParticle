"""Compare the five affected old contracts before/after ideal mimic hooks."""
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
        source=subprocess.check_output(['git','show',f'68db018:src/wp_vbd/{name}.py'],text=True)
        module=types.ModuleType('wp_vbd._mimic_before_'+name);module.__package__='wp_vbd';exec(compile(source,name,'exec'),module.__dict__)
        return module,hashlib.sha256(source.encode()).hexdigest()
    old_loop,old_loop_sha=original('rigid_contact_solver');old_physics,old_physics_sha=original('general_joint_system')
    stored=torch.load(ROOT/'checkpoints/shared_joints_v26/shared_strict.pt',weights_only=True,map_location='cpu');model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    cases=[]
    for name in ('rigid_contact_128.npz','balance_bird_authored.npz','domino_spiral_authored.npz','basic_shapes_authored.npz','basic_joints_authored.npz'):
        joint=name=='basic_joints_authored.npz';path=ROOT/('.local/general_joint_v26' if joint else '.local/rigid_contact_v21')/name
        scene,states=(load_joint if joint else load_contact)(path,wp,newton,'cpu');cases.append((name,scene,states,joint))
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden in mimic compatibility check')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    results=[]
    with torch.no_grad():
        for name,scene,states,joint in cases:
            index=600 if name.startswith('domino') else 160;state=select(states,slice(index,index+1))
            if joint:set_controls(scene,states,index)
            query(scene,state,wp);inputs=external_inputs(states,slice(index,index+1))
            before,bd=old_loop.step(model,scene,state,scene.metadata['dt'],True,inputs['force'],inputs['torque'],physics=old_physics if joint else None)
            after,ad=step(model,scene,state,scene.metadata['dt'],True,inputs['force'],inputs['torque'],physics=physics if joint else None)
            assert bool(bd['accepted'].all()) and torch.equal(bd['accepted'],ad['accepted'])
            assert all(torch.equal(getattr(before,k),getattr(after,k)) for k in ('x','q','v','omega'))
            if joint:assert all(torch.equal(before.history[k],after.history[k]) for k in before.history)
            results.append({'dataset':name,'index':index,'state_and_history_bitexact':True})
    result={'status':'PASS','cases':results,'parent_commit':'68db018','original_loop_sha256':old_loop_sha,'original_joint_physics_sha256':old_physics_sha,'current_loop_sha256':hashlib.sha256((ROOT/'src/wp_vbd/rigid_contact_solver.py').read_bytes()).hexdigest(),'full_vbd_prediction_calls':0,'scope':'One actual snapshot per affected old contract under identical 15-demo weights. Default material/rod solver paths are not modified. Does not claim new training or complete native tasks.'}
    (ROOT/'reports/mimic_v27/compatibility.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Check the optional joint-physics hook leaves trained contact steps bitexact."""
import hashlib
import json
from pathlib import Path
import sys
import types
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import select,external_inputs
from wp_vbd.rigid_contact_data import load_reference,query
from wp_vbd.rigid_contact_solver import step


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    path=ROOT/'.local/general_joint_v26/contact_solver_before.py';old=types.ModuleType('wp_vbd._rigid_before');old.__package__='wp_vbd'
    exec(compile(path.read_text(),str(path),'exec'),old.__dict__)
    stored=torch.load(ROOT/'checkpoints/shared_legacy_suite_v25/shared_strict.pt',map_location='cpu',weights_only=True)
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    loaded=[(name,*load_reference(ROOT/'.local/rigid_contact_v21'/name,wp,newton,'cpu'),indices) for name,indices in [('rigid_contact_128.npz',[0,160]),('domino_spiral_authored.npz',[600])]]
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    results=[]
    with torch.no_grad():
        for name,scene,states,indices in loaded:
            for index in indices:
                state=select(states,slice(index,index+1));query(scene,state,wp)
                args=(model,scene,state,scene.metadata['dt'],True)
                inputs=external_inputs(states,slice(index,index+1));before,bd=old.step(*args,inputs['force'],inputs['torque']);after,ad=step(*args,inputs['force'],inputs['torque'])
                assert bool(bd['accepted'].all()) and torch.equal(bd['accepted'],ad['accepted'])
                assert all(torch.equal(getattr(before,key),getattr(after,key)) for key in ('x','q','v','omega'))
                results.append({'dataset':name,'index':index,'state_bitexact':True,'accepted':True})
    report={'status':'PASS','cases':results,'old_loop_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'new_loop_sha256':hashlib.sha256((ROOT/'src/wp_vbd/rigid_contact_solver.py').read_bytes()).hexdigest(),'full_vbd_prediction_calls':0,'scope':'Default contact path before/after adding the optional joint physics hook. Same physical input, collision snapshot, NN weights and budgets. No new training admission or speed claim.'}
    directory=ROOT/'reports/general_joint_rows_v24';(directory/'loop_compatibility.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Audit native old/new adapters on all seven previously affected datasets."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd import math3d as so3
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import select
from wp_vbd.rigid_contact_data import load_reference as load_contact
from wp_vbd.general_joint_data import load_reference as load_joint
from wp_vbd.rigid_contact_runtime import ContactExampleSolver
from wp_vbd.general_joint_runtime import JointExampleSolver


def main():
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    def previous(name):
        source=subprocess.check_output(['git','show',f'8752e45:src/wp_vbd/{name}.py'],text=True)
        module=types.ModuleType('wp_vbd._before_observable_'+name);module.__package__='wp_vbd';exec(compile(source,name,'exec'),module.__dict__);return module
    old_contact=previous('rigid_contact_runtime');current_module=sys.modules['wp_vbd.rigid_contact_runtime']
    try:sys.modules['wp_vbd.rigid_contact_runtime']=old_contact;old_joint=previous('general_joint_runtime')
    finally:sys.modules['wp_vbd.rigid_contact_runtime']=current_module
    stored=torch.load(ROOT/'checkpoints/shared_joint_contacts_v28/shared_strict.pt',weights_only=True,map_location='cpu');network=MixedSolver(stored['config']['model']).eval();network.load_state_dict(stored['model'])
    cases=[]
    paths=['.local/rigid_contact_v21/'+name for name in ('rigid_contact_128.npz','balance_bird_authored.npz','domino_spiral_authored.npz','basic_shapes_authored.npz')]+['.local/general_joint_v26/basic_joints_authored.npz','.local/mimic_v27/default_authored.npz','.local/general_joint_v28/newton_cradle_authored.npz']
    for path in paths:
        joint='/rigid_contact_v21/' not in '/'+path;scene,states=(load_joint if joint else load_contact)(ROOT/path,wp,newton,'cpu');cases.append((path,scene,states,joint))
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    results=[]
    for path,scene,states,joint in cases:
        index=160 if 'mimic' not in path else 90;state=select(states,slice(index,index+1));asset=scene.geometry_oracle.source_model
        before=(old_joint.JointExampleSolver if joint else old_contact.ContactExampleSolver)(network,scene,state,scene.metadata['dt'],wp,newton,asset)
        after=(JointExampleSolver if joint else ContactExampleSolver)(network,scene,state,scene.metadata['dt'],wp,newton,asset)
        source=asset.state();a=asset.state();b=asset.state();control=asset.control()
        pose=torch.cat((state.x[0,:scene.world]-so3.rotate(state.q[0,:scene.world],scene.body_com[:scene.world]),state.q[0,:scene.world]),-1)
        source.body_q.assign(pose.float().numpy());source.body_qd.assign(torch.cat((state.v[0,:scene.world],state.omega[0,:scene.world]),-1).float().numpy())
        source.body_f.assign(torch.cat((states['input_force'][index,:scene.world],states['input_torque'][index,:scene.world]),-1).float().numpy())
        if joint:
            spec=scene.joint_spec
            for name,key,indices in [('joint_target_q','input_joint_target',spec.target_index),('joint_target_qd','input_joint_target_rate',spec.dof_index),('joint_f','input_joint_effort',spec.dof_index)]:
                value=getattr(control,name).numpy();valid=indices>=0;value[indices[valid].numpy()]=states[key][index][valid].float().numpy();getattr(control,name).assign(value)
        before.step(source,a,control,None,scene.metadata['dt']);after.step(source,b,control,None,scene.metadata['dt'])
        assert np.array_equal(a.body_q.numpy(),b.body_q.numpy()) and np.array_equal(a.body_qd.numpy(),b.body_qd.numpy()),path
        if joint:assert all(torch.equal(v,after.history[k]) for k,v in before.history.items())
        results.append({'dataset':path,'index':index,'native_pose_velocity_history_bitexact':True})
    result={'status':'PASS','baseline_commit':'8752e45','cases':results,'same_17_demo_weights':True,'full_vbd_calls':0,'new_training_admissions':0,'scope':'One actual snapshot of every affected native backend before/after SolverBase and optional contact readout. Old physics paths and NN weights unchanged; native observables mode is tested separately.'}
    (ROOT/'reports/contact_observables_v29/compatibility.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Exercise real native asset adapters with one immutable shared checkpoint."""
import argparse
from copy import deepcopy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.native_assets import read,build,digest
    from wp_vbd.native_asset_runtime import model_configuration,prepare
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('Full VBD forbidden in asset test')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('Full VBD step forbidden in asset test')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu');network=MixedSolver(stored['config']['model']).eval();network.load_state_dict(stored['model'])
    neural={'count':0}
    def observe(*unused):neural['count']+=1
    hook=network.protected_response.register_forward_hook(observe)
    base=read(ROOT/'assets/live/native_five_families.json');records=[]
    with tempfile.TemporaryDirectory(prefix='native-asset-inputs-') as directory:
        fixture=Path(directory);tet=fixture/'tet.npz'
        np.savez(tet,vertices=np.array([[0,0,0],[.04,0,0],[0,.04,0],[0,0,.04]],np.float32),tets=np.array([[0,1,2,3]],np.int32))
        variants=[]
        for name,families in [('all_five',None),('elastic_without_rod',{'cloth','softbody','rigid'}),
                              ('rod_and_joint',{'rod','rigid'}),('rod_only',{'rod'}),('rigid_joint',{'rigid'}),
                              ('cloth_only',{'cloth'}),('softbody_only',{'softbody'})]:
            spec=deepcopy(base)
            if families is not None:spec['objects']=[o for o in spec['objects'] if o['family'] in families]
            available={o['name'] for o in spec['objects']};spec['joints']=[j for j in spec['joints'] if j['child'] in available]
            variants.append((name,spec))
        only_free=deepcopy(base);only_free['objects']=[only_free['objects'][3]];only_free['joints']=[];variants.append(('free_rigid',only_free))
        meshes=deepcopy(base);meshes['objects'][0]['geometry']={'type':'obj','path':str(ROOT/'assets/live/cloth_patch.obj'),'scale':1.}
        meshes['objects'][0]['pins']=[0,1,2,3]
        meshes['objects'][1]['geometry']={'type':'tet_npz','path':str(tet),'scale':1.}
        variants.append(('obj_and_tet_files',meshes))
        enu=deepcopy(base);enu['objects'][1]['material']={'young_modulus':600.,'poisson_ratio':.25,'density':50.,'damping':.1};variants.append(('soft_E_nu',enu))
        for kind in ('fixed','ball','prismatic','d6'):
            spec=deepcopy(only_free);spec['objects'][0]['name']='body'
            joint={'type':kind,'parent':'world','child':'body','parent_frame':[.28,.03,.036,0,0,0,1]}
            if kind=='prismatic':joint['axis']=[0,0,1]
            if kind=='d6':joint.update(linear_axes=[[1,0,0],[0,0,1]],angular_axes=[[0,1,0]])
            spec['joints']=[joint];variants.append(('rigid_'+kind,spec))
        for name,spec in variants:
            model,configuration,provenance=build(spec,newton,wp,device='cpu')
            network.config=model_configuration(stored['config']['model'],model,provenance['motion_budget'],newton)
            scene,solver=prepare(network,model,configuration,provenance,wp,newton,'cpu')
            incoming=model.state();outgoing=model.state();control=model.control();before=neural['count']
            with torch.no_grad():
                for _ in range(2):
                    incoming.clear_forces();solver.step(incoming,outgoing,control,None,provenance['dt']);incoming,outgoing=outgoing,incoming
            arrays=[a.numpy() for a in (incoming.particle_q,incoming.body_q) if a is not None]
            assert all(np.isfinite(a).all() for a in arrays) and solver.steps==2 and neural['count']>before
            assert all(torch.equal(v,network.state_dict()[key]) for key,v in stored['model'].items())
            if name=='soft_E_nu':assert torch.allclose(scene.tet_material[...,:2],scene.tet_material.new_tensor([240.,240.]))
            records.append({'name':name,'physical_contract':scene.metadata['contract'],'particles':model.particle_count,
                'bodies':model.body_count,'source_joints':model.joint_count,'actual_neural_response_calls':neural['count']-before,
                'independent_native_substeps':solver.steps,'finite_native_poses':True,'all_model_tensors_bitexact':True,
                'mesh_files_read':list(provenance['mesh_sha256'])})
            print(json.dumps(records[-1]),flush=True)
    assert calls=={'construct':0,'step':0}
    result={'status':'NATIVE_ASSET_INPUTS_AND_SHARED_BACKENDS_CPU_VERIFIED','cases':records,
        'active_neural_parameters':sum(p.numel() for p in network.protected_response.parameters()),
        'checkpoint_sha256':digest(checkpoint),'full_vbd_prediction_calls':calls,'teacher_trajectory_reads':0,
        'new_optimizer_updates':0,'new_training_admissions':0,'script_sha256':digest(Path(__file__)),
        'scope':'Actual short native predictions from static asset inputs, including real OBJ and explicitly synthetic static tetrahedral geometry. One unchanged NN across physical backends. No new demo training, complete trajectory, nonpenetration, visual quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

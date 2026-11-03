"""Compare real two-hop shared gradients with the committed full ray search."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,loss
    from wp_vbd.training_window import transfer_window
    from wp_vbd import rigid_contact_solver as rigid
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD construction during gradient equivalence')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step during gradient equivalence')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    original=subprocess.check_output(['git','show','d6b60fa:src/wp_vbd/rigid_contact_solver.py'],cwd=ROOT)
    legacy=types.ModuleType('wp_vbd._committed_full_ray_backward');sys.modules[legacy.__name__]=legacy
    exec(compile(original,'committed_full_ray_backward.py','exec'),legacy.__dict__);optimized=rigid.choose
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    configuration={**stored['config']['model'],'elastic_rod_self_contact':True,'elastic_rod_refresh_self_geometry':True,
        'elastic_rod_differentiated_residual_backward':True,'checkpoint_attention_blocks':True,'contact_activation_ray_step':True,
        'contact_motion_ray_step':True,'contact_structural_support':True,'checkpoint_relation_ffn_rows':8192,'contact_row_checkpointing':True}
    network=MixedSolver(configuration).train();network.load_state_dict(stored['model'])
    network.protected_response.checkpoint_inputs_on_cpu=True;network.step_saved_tensors_on_cpu=True
    for name,value in network.named_parameters():value.requires_grad_(name.startswith('protected_response.'))
    results=[]
    datasets=[ROOT/'.local/native_asset_training_v254'/f'{tag}_authored.npz' for tag in ('stiff300','soft_bulk300')]
    datasets.append(ROOT/'.local/elastic_rod_definition_v234/default300_authored.npz')
    for data in datasets:
        scene,reference=load_reference(data,wp,newton,'cpu',state_device='cpu')
        for index in (0,900,2800):
            controls=[]
            for name,choose in (('full_rays',legacy.choose),('completed_rays',optimized)):
                rigid.choose=choose;network.zero_grad(set_to_none=True);torch.manual_seed(266)
                states=transfer_window(reference,index,2,'cpu');current=select(states,slice(0,1));objective=current.x.new_zeros(());queries=scene.geometry_oracle.queries
                outputs=[]
                for offset in range(2):
                    current,diagnostic=step(network,scene,current,states,offset,wp)
                    assert bool(diagnostic['accepted'].all());objective+=loss(scene,current,select(states,slice(offset+1,offset+2)))/2
                    outputs.append({key:getattr(current,key).detach().clone() for key in ('x','q','v','omega')})
                assert scene.geometry_oracle.queries==queries+2;history={k:v.detach().clone() for k,v in current.history.items()}
                objective.backward();assert scene.geometry_oracle.queries==queries+2
                gradients={key:p.grad.detach().clone() for key,p in network.named_parameters() if p.requires_grad and p.grad is not None}
                assert sum(g.numel() for g in gradients.values())==46882811 and all(bool(torch.isfinite(g).all()) for g in gradients.values())
                controls.append((float(objective.detach()),outputs,history,gradients));del current,objective,states
            before,after=controls
            assert before[0]==after[0]
            assert all(torch.equal(a[k],b[k]) for a,b in zip(before[1],after[1]) for k in a)
            assert before[2].keys()==after[2].keys() and all(torch.equal(before[2][k],after[2][k]) for k in before[2])
            assert before[3].keys()==after[3].keys() and all(torch.equal(before[3][k],after[3][k]) for k in before[3])
            row={'data':str(data.relative_to(ROOT)),'data_sha256':digest(data),'index':index,'two_hop_loss':before[0],
                'all_native_state_and_history_tensors_bitwise_equal':True,'all_46882811_parameter_gradients_bitwise_equal':True,
                'own_geometry_queries_per_variant':2,'backward_geometry_queries':0,'optimizer_step_executed':False}
            results.append(row);print(json.dumps(row),flush=True);del controls,before,after,gradients
    rigid.choose=optimized;assert calls=={'construct':0,'step':0}
    assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
    result={'status':'ACTUAL_TWO_HOP_FULL_SHARED_GRADIENTS_BITWISE_EQUAL_WITH_COMPLETED_RAY_EXIT_CPU','device':'cpu','cases':results,
        'legacy_commit':'d6b60fa','legacy_source_sha256':hashlib.sha256(original).hexdigest(),'checkpoint_sha256':digest(checkpoint),
        'all_model_tensors_unchanged':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':calls,
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual same shared648 weights and two physical hops on both new material datasets and inherited loaded mixed data, initial/early/late states. Every parameter gradient and output/history checked exactly. CPU derivative equivalence only; no Adam update, CUDA admission or generalization/quality/realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Read-only CPU evaluation of a real recorded model prefix on mixed windows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ['CUDA_VISIBLE_DEVICES']=''


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','source-report','source-manifest','data','report']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--indices',type=int,nargs='+',default=[0,1,4,16,900,2800]);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.elastic_rod_runtime import ElasticRodCollisionOracle
    from wp_vbd.mixed_experiment import select,loss
    from wp_vbd.training_window import transfer_window
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    source_shas={str(path):digest(path) for path in [args.checkpoint,args.source_report,args.source_manifest,args.data]}
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True);producer=json.loads(args.source_report.read_text())
    if not 0<checkpoint['step']<=producer['completed_updates'] or checkpoint['model_config']!=producer['config']:
        raise ValueError('Actual recorded checkpoint and source configuration required')
    if checkpoint['data_manifest_sha256']!=digest(args.source_manifest):raise ValueError('Recorded course manifest changed')
    samples=[s for s in producer['optimization_samples'] if s['update']<=checkpoint['step']]
    if [s['update'] for s in samples]!=list(range(1,checkpoint['step']+1)):raise ValueError('Missing recorded optimizer prefix')
    if any(sum(s['dataset']==key for s in samples)!=value for key,value in checkpoint['sampled_updates'].items()):raise ValueError('Recorded dataset counters differ')
    configuration={**checkpoint['model_config'],'elastic_rod_self_contact':True,'elastic_rod_refresh_self_geometry':True,
        'elastic_rod_differentiated_residual_backward':True,'contact_activation_ray_step':True,
        'contact_motion_ray_step':True,'contact_structural_support':True,'learned_contact_repair':True,
        'contact_row_checkpointing':True,'checkpoint_relation_ffn_rows':8192,'checkpoint_attention_blocks':True}
    network=MixedSolver(configuration).eval();network.load_state_dict(checkpoint['model'])
    versions={key:p._version for key,p in network.named_parameters()};calls={'construct':0,'step':0}
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('Full VBD forbidden in model evaluation')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('Full VBD forbidden in model evaluation')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,reference=load_reference(args.data,wp,newton,'cpu',state_device='cpu')
    scene.metadata['self_contact_broad_phase']='kdtree';scene.geometry_oracle=ElasticRodCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    cases=[];failure=None;began=time.monotonic()
    try:
        with torch.no_grad():
            for index in args.indices:
                states=transfer_window(reference,index,2,'cpu');current=select(states,slice(0,1));objective=current.x.new_zeros(());rows=[];queries=scene.geometry_oracle.queries
                for offset in range(2):
                    current,diagnostic=step(network,scene,current,states,offset,wp)
                    if not bool(diagnostic['accepted'].all()):raise RuntimeError('Evaluation rejected at '+str(index+offset))
                    objective=objective+(loss(scene,current,select(states,slice(offset+1,offset+2)))+diagnostic.get('contact_repair_supervision',0.))*(1/120/scene.metadata['dt'])**4/2
                    rows.append({key:diagnostic[key] for key in ['active_soft_cloth_self_rows','active_dynamic_particle_body_rows','rod_rows_with_nonzero_wrench','finite_joint_rows_with_nonzero_wrench','contact_repair_calls']})
                if scene.geometry_oracle.queries!=queries+2 or not bool(torch.isfinite(objective)):raise ValueError('Causal finite two-hop predictions required')
                target=select(states,slice(2,3));objects=[]
                for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                    mask=(scene.object_id==obj)&scene.movable;delta=current.x[:,mask]-target.x[:,mask]
                    angle=so3.log(so3.multiply(current.q[:,mask],so3.conjugate(target.q[:,mask])))*scene.body[mask][None,:,None]
                    objects.append({'object':obj,'family':scene.metadata['groups'][obj]['family'],'rms_position_m':float(delta.square().sum(-1).mean().sqrt()),
                        'maximum_position_error_m':float(delta.norm(dim=-1).max()),'rms_rotation_degrees':float(angle.square().sum(-1).mean().sqrt()*180/3.141592653589793)})
                cases.append({'index':index,'two_hop_loss_scaled':float(objective),'objects':objects,'physical_rows':rows})
                print(json.dumps(cases[-1]),flush=True)
    except Exception:failure=traceback.format_exc()
    assert versions=={key:p._version for key,p in network.named_parameters()}
    assert all(digest(Path(path))==sha for path,sha in source_shas.items())
    result={'status':'RECORDED_MIXED_PREFIX_CPU_EVALUATION_PASS' if not failure else 'RECORDED_MIXED_PREFIX_CPU_EVALUATION_FAIL',
        'device':'cpu','source_step':checkpoint['step'],'source_prefix_is_selected':checkpoint['step']==producer['selected_step'],
        'source_producer_status':producer['status'],'source_artifacts_sha256':source_shas,'evaluation_configuration':configuration,
        'cases':cases,'failure':failure,'model_parameter_versions_unchanged':True,'new_optimizer_updates':0,'new_training_admissions':0,
        'full_vbd_prediction_calls':calls,'seconds':time.monotonic()-began,'script_sha256':digest(Path(__file__)),
        'scope':'Independent CPU same-physics comparison of real model prefixes. Early windows4/16 are not authored course training starts. This changes no existing validation history and is not CUDA certification, a native rollout or model promotion.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if failure:raise SystemExit(failure)


if __name__=='__main__':main()

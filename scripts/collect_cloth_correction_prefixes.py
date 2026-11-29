"""Observe an autonomous cloth rollout for offline same-start VBD labels.

Instrumentation records A1 inputs and past history only. It never changes
the proposed or accepted state. Assembly execution avoids tracing the
observer into a compiled inference graph. Native labeling is a separate job.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',type=Path,required=True)
    p.add_argument('--case',choices=('cloth','w1'),default='cloth')
    p.add_argument('--execution-policy',default='assembly',choices=('assembly','fused_graph'))
    p.add_argument('--output',type=Path,required=True,help='New autonomous recording directory')
    p.add_argument('--prefixes',type=Path,required=True,help='New raw prefix cache; not training labels')
    p.add_argument('--query-starts',nargs='+',type=float,default=[0.,.25,.40,.55,1.10,2.60])
    p.add_argument('--initial-steps',type=int,default=0,help='Also record the first N actual queries, with explicitly short or empty causal histories')
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    p.add_argument('--evaluation-only',action='store_true',help='Permanently prohibit these diagnostic inputs from training and label promotion')
    p.add_argument('--retain-accepted-history',action='store_true',
                   help='Also snapshot committed causal/physical history for offline Native recovery initialization')
    a=p.parse_args()
    if a.output.exists() or a.prefixes.exists():p.error('Recording and prefix destinations must be new')
    recipe=json.loads(a.recipe.read_text());spec=recipe['scenes'][a.case]
    required={'cloth':'run_franka_cloth_corner.py','w1':'run_w1_bag.py'}
    if Path(spec['runner']).name!=required[a.case]:p.error('The matching authored surface runner is required')
    arguments=spec['arguments']
    if '--substeps' not in arguments or int(arguments[arguments.index('--substeps')+1])!=3:
        p.error('This prefix clock requires exactly three nominal substeps per video frame')
    frames=int(arguments[arguments.index('--frames')+1])
    if a.initial_steps<0 or a.initial_steps>3*frames:p.error('Initial queries must fit in the recording')
    if not a.query_starts or min(a.query_starts)<0 or max(a.query_starts)+32/180>frames/60:
        p.error('Query contexts and endpoints must fit in the authored recording')
    checkpoint=(ROOT/recipe['checkpoint']).resolve()
    sha=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()
    if sha!=recipe['checkpoint_sha256']:p.error('Checkpoint does not match recipe')
    sys.path.insert(0,str(ROOT/'src'))
    os.environ['WP_VBD_NEWTON_ROOT']=str((ROOT/recipe['newton_root']).resolve())
    residency=recipe.get('state_residency','native')
    os.environ['WP_VBD_STATE_RESIDENCY']={'native':'native','compatible':'native_compatible_quantization',
        'fp64':'resident_fp64'}[residency]
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'.local/p0/torchinductor'))
    import torch
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    if newton_revision()!=recipe['newton_sha']:raise ValueError('Recipe requires its exact Newton revision')
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.direct_response import DirectResponse
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.contact_correction_cache import snapshot
    from wp_vbd.cached_dynamics import cache_frame,cpu,pack_state
    from wp_vbd import contact_response_trust
    windows=[(t+16/180,t+32/180) for t in a.query_starts]
    visited=set();accepted_steps=0
    clock=0.;pending=None;context=[];collected=[];native_control=None;config=None
    old_refresh=SurfaceJointExampleSolver.refresh_control
    old_response=DirectResponse.forward;old_encode=DirectResponse.encode_features
    old_filter=contact_response_trust.filter_fields;old_forward=MixedSolver.forward

    def refresh(self,control):
        nonlocal native_control
        result=old_refresh(self,control)
        control=control or self.source_model.control(clone_variables=False)
        native_control=self.wp.to_torch(control.joint_target_q).detach().cpu().clone()
        return result

    def response(self,backbone,scene,seed,start,dt,**kwargs):
        nonlocal pending
        key=accepted_steps+1
        # Both surfaces can proactively split a nominal interval. Index
        # causal histories by real accepted intervals, and select windows
        # by physical time; a rounded nominal clock loses split queries.
        if clock<=max(end for _,end in windows)+1/180 or accepted_steps<a.initial_steps:
            frame=cache_frame(backbone,scene,seed,start,dt,seed,
                dict(case=a.case,time=clock,time_start=clock,time_end=clock+dt,
                     label_kind='PENDING_NATIVE_VBD_SAME_OWN_START'),kwargs,config)
            pending=dict(key=key,frame=frame,history=cpu(self.temporal_input),
                native_joint_target=native_control,context_frames=list(context[-16:]))
        return old_response(self,backbone,scene,seed,start,dt,**kwargs)

    def encode(self,backbone,scene,features):
        value=old_encode(self,backbone,scene,features)
        if pending is not None:pending['spatial_latent']=cpu(value)
        return value

    def filter_fields(scene,state,start,fields,dt,contact,inverse,**kwargs):
        if pending is not None:pending['contact_packet']=snapshot(scene,contact,inverse,kwargs['seed_velocity'])
        return old_filter(scene,state,start,fields,dt,contact,inverse,**kwargs)

    def forward(self,scene,start,dt,**kwargs):
        nonlocal config,pending,clock,accepted_steps
        config=self.config;pending=None
        result,info=old_forward(self,scene,start,dt,**kwargs)
        if bool(info['accepted'].all()):
            if pending is not None:
                matched=[i for i,(first,last) in enumerate(windows) if first-1e-10<=clock<last-1e-10]
                wanted=accepted_steps<a.initial_steps or bool(matched)
                if wanted:
                    expected=min(16,accepted_steps)
                    if len(pending['context_frames'])!=expected:raise ValueError('Missing own causal context')
                    pending['accepted_network_scale']=cpu(info.get('direct_response_work',{}).get('correction_scale'))
                    pending['observed_model_accepted_state']=pack_state(result)
                    if a.retain_accepted_history:
                        if not result.history:raise ValueError('Accepted history snapshot is empty')
                        pending['observed_model_accepted_history']=cpu(result.history)
                    collected.append(pending)
                    visited.update(matched)
                context.append(pending['frame'])
                context[:]=context[-16:]
            else:context.clear()
            clock+=dt
            accepted_steps+=1
        pending=None
        return result,info

    SurfaceJointExampleSolver.refresh_control=refresh
    DirectResponse.forward=response;DirectResponse.encode_features=encode
    contact_response_trust.filter_fields=filter_fields;MixedSolver.forward=forward
    old_argv=sys.argv
    sys.argv=[str(ROOT/spec['runner']),'--checkpoint',str(checkpoint),'--output',str(a.output.resolve()),
              '--device',a.device,*arguments,'--execution-policy',a.execution_policy]
    try:
        runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        sys.argv=old_argv
        SurfaceJointExampleSolver.refresh_control=old_refresh
        DirectResponse.forward=old_response;DirectResponse.encode_features=old_encode
        contact_response_trust.filter_fields=old_filter;MixedSolver.forward=old_forward
        a.prefixes.parent.mkdir(parents=True,exist_ok=True)
        pending_windows=sorted(set(range(len(windows)))-visited)
        torch.save(dict(schema='own_input_native_label_prefix_v43',case=a.case,parent_checkpoint=str(checkpoint),
            parent_checkpoint_sha256=sha,run=str(a.output.resolve()/'run.json'),pending_steps=pending_windows,
            samples=collected,query_starts=a.query_starts,
            initial_steps=a.initial_steps,
            training_prohibited=a.evaluation_only,
            accepted_history_retained=a.retain_accepted_history,
            device=a.device,
            scope='Unchanged autonomous inputs; up to 16 real past accepted intervals per query, explicitly empty/short at startup; no future reference states or inference override.'),a.prefixes)
    run=json.loads((a.output/'run.json').read_text())
    if pending_windows or run['status']!='COMPLETE' or run['adaptive_retries']:
        raise ValueError('Incomplete prefix collection is not usable for native labeling')
    print('Own prefixes',len(collected),'pending',len(pending_windows),flush=True)


if __name__=='__main__':main()

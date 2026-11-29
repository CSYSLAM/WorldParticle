"""Record/audit a completed stage's explicit checkpoint without promoting it."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
AUDITS={'cloth':'audit_franka_cloth_corner.py','piper':'audit_piper_soft_place.py','w1':'verify_w1_bag_recording.py'}


def saved_metrics(recordings,output,cases):
    """Post-hoc CPU diagnostics; never supply reference states to inference."""
    folder=output/'motion_comparison';folder.mkdir(parents=True,exist_ok=True)
    baseline=ROOT/'outputs/direct_v40/frozen_eval/recordings';commands=[]
    if 'cloth' in cases:
        native=ROOT/'.local/cloth_finetune/data/robot_cloth_00_edge.npz'
        if native.exists() and (baseline/'cloth/trajectory.npz').exists():
            for label,lo,hi in (('cloth_lift',.8,2.4),('cloth_hold',2.4,2.8)):
                commands.append((label,[sys.executable,str(ROOT/'scripts/compare_cloth_temporal.py'),
                    '--native',str(native),'--native-frame-stride','12','--hand-body-id','6',
                    '--recording','v40='+str(baseline/'cloth/trajectory.npz'),
                    '--recording','candidate='+str(recordings/'cloth/trajectory.npz'),
                    '--interval',str(lo),str(hi),'--output',str(folder/(label+'.json'))]))
    if 'piper' in cases and (baseline/'piper/trajectory.npz').exists():
        for label,body,lo,hi in (('piper_hold',5,1.8,2.9),('piper_settle',8,4.7,5.2)):
            commands.append((label,[sys.executable,str(ROOT/'scripts/compare_material_motion.py'),
                '--frame-body-id',str(body),'--interval',str(lo),str(hi),
                '--recording','v40='+str(baseline/'piper'),'--recording','candidate='+str(recordings/'piper'),
                '--output',str(folder/(label+'.json'))]))
    results=[];env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    for name,command in commands:
        with (folder/(name+'.log')).open('w') as log:
            code=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(name=name,status='COMPUTED' if code==0 else 'FAILED_METRIC',exit_code=code,
            output=str(folder/(name+'.json')),log=str(folder/(name+'.log'))))
    rows=[]
    for name in cases:
        run=json.loads((recordings/name/'run.json').read_text());frames=run.get('frames')
        if not isinstance(frames,int):
            import numpy as np
            with np.load(recordings/name/'trajectory.npz') as data:frames=len(data['physical_time'])-1
        wall=run.get('wall_seconds')
        rows.append(dict(scene=name,frames=frames,reported_wall_seconds=wall,
            reported_loop_fps=frames/wall if wall else None,device=run.get('device'),
            physical_substeps=run.get('physical_substeps'),neural_calls=run.get('nn_backbone_calls')))
    report=dict(motion_metrics=results,runtime=rows,
        scope='Saved-state CPU comparison against v40, with native cloth where available. Motion differences include real dynamics; smaller second differences alone do not prove naturalness. Runtime uses the reported recording loop and is not an isolated speedup benchmark.')
    (output/'motion_and_runtime.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--base-recipe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu-memory-gib',type=float,default=12.)
    p.add_argument('--checkpoint-stage',choices=('native_calibration','cached_training'),default='native_calibration',
                   help='Record whether the supplied checkpoint has undergone native own-state calibration')
    p.add_argument('--cases',nargs='+',choices=tuple(AUDITS),default=list(AUDITS));a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    with a.checkpoint.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    recipe=json.loads(a.base_recipe.read_text())
    recipe.update(checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=digest,
        architecture='shared_direct_response_v41_causal_dynamics',
        validation_status='CACHED_NATIVE_CANDIDATE_PENDING_FULL_TASKS',
        checkpoint_stage=a.checkpoint_stage,
        selection_policy=('Native-cache development-selected checkpoint, evaluated directly without further training or native own-state calibration. Not promoted.'
                          if a.checkpoint_stage=='cached_training' else
                          'Explicit completed-stage checkpoint; native-cache development selection followed by native own-state calibration. Not promoted.'))
    for row in recipe['scenes'].values():
        flags=row['arguments']
        if '--gpu-memory-gib' in flags:flags[flags.index('--gpu-memory-gib')+1]=str(a.gpu_memory_gib)
    target=a.output.parent/(a.output.name+'_recipe.json');target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(recipe,indent=2)+'\n')
    command=[sys.executable,str(ROOT/'scripts/run_robot_demo_suite.py'),'--recipe',str(target.resolve()),
        '--cases',*a.cases,'--execution-policy','fused_graph','--parallel-render','--output',str(a.output.resolve())]
    env=dict(os.environ,WP_VBD_NEWTON_ROOT=str(ROOT/recipe['newton_root']))
    subprocess.run(command,cwd=ROOT,env=env,check=True)
    review=dict(status='RUNNING',checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=digest,
                checkpoint_stage=a.checkpoint_stage,cases={})
    for name in a.cases:
        output=a.output/'audits'/(name+'.json');output.parent.mkdir(exist_ok=True)
        with output.with_suffix('.log').open('w') as log:
            code=subprocess.call([sys.executable,str(ROOT/'scripts'/AUDITS[name]),'--recording',str(a.output/'recordings'/name),
                '--report',str(output)],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
        audit=json.loads(output.read_text())
        if audit.get('status') not in ('PASS','FAIL') or (code and not(code==1 and audit['status']=='FAIL')):raise RuntimeError('Audit did not complete: '+name)
        review['cases'][name]=audit
        (a.output/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    review['motion_and_runtime']=saved_metrics(a.output/'recordings',a.output,a.cases)
    metrics_ok=all(r['status']=='COMPUTED' for r in review['motion_and_runtime']['motion_metrics'])
    review['status']='AUTOMATED_TASKS_PASS_REQUIRES_VISUAL_REVIEW' if metrics_ok and all(r['status']=='PASS' for r in review['cases'].values()) else 'COMPLETE_WITH_FAILURES'
    (a.output/'review.json').write_text(json.dumps(review,indent=2)+'\n');print(review['status'],flush=True)


if __name__=='__main__':main()

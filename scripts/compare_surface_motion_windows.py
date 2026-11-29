"""Compare fixed-weight autonomous cold/lift/drape windows before full tasks.

Each window resets once to an explicitly identified VBD start. All later
states are model states; reference reads supply authored controls and
offline measurements only. This is not a full cold-start task certificate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','baseline','reference','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--split',choices=('training','development'),default='training')
    a=p.parse_args()
    allowed=range(6) if a.split=='training' else (6,7)
    if a.reference.name not in {f'grasp_{i:02d}' for i in allowed}:
        p.error('Reference material must belong to the declared split')
    os.environ.update(WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'),WP_VBD_STATE_RESIDENCY='native')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda('cuda:0',ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,IntrinsicClothShape
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args,**kwargs):raise AssertionError('Native dynamics forbidden in autonomous comparison')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=cls.step=forbid
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='RUNNING',reference=str(a.reference.resolve()),split=a.split,
        checkpoints=[],optimizer_updates=0,native_solver_calls=0,within_window_teacher_resets=0,scope=__doc__)
    def save():
        temporary=a.output/'comparison.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(a.output/'comparison.json')
    for label,path in (('baseline',a.baseline),('candidate',a.checkpoint)):
        sha=digest(path)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=MixedSolver(configure(dict(saved['model_config']),'assembly')).to('cuda:0').eval().requires_grad_(False)
        model.load_state_dict(saved['model'],strict=True)
        env=ClothReferenceWindow(a.reference,model,wp,newton,'cuda:0')
        shape=IntrinsicClothShape(env);calls=[0]
        hook=model.protected_response.hierarchy.register_forward_hook(lambda *args:calls.__setitem__(0,calls[0]+1))
        row=dict(label=label,path=str(path),sha256=sha,windows=[]);report['checkpoints'].append(row);save()
        try:
            for name,start,warmup,steps in (('cold',0,0,90),('lift',180,16,60),('drape',420,16,60)):
                print(label,name,'START',flush=True)
                env.reset(start);before=calls[0];samples=[];failed=None
                ids=torch.where((env.scene.kind==1)&env.scene.movable)[0]
                mass=env.scene.mass[ids];mass=mass/mass.sum()
                def local(value):return value-(value*mass[None,:,None]).sum(1,keepdim=True)
                try:
                    with torch.no_grad():
                        for step in range(warmup+steps):
                            state,_=env.inference_step()
                            if step<warmup:continue
                            target=env.target(env.index)
                            stretch,area=shape.values(state)
                            samples.append(dict(index=env.index,
                                position_mse=float((local(state.x[:,ids])-local(target.x[:,ids])).square().mean()),
                                velocity_mse=float((local(state.v[:,ids])-local(target.v[:,ids])).square().mean()),
                                maximum_stretch=float(stretch.max()),minimum_area=float(area.min()),
                                tool_distance_m=float(env.corner_tool_distance(state)[0]),
                                reference_tool_distance_m=float(env.corner_tool_distance(target)[0])))
                            if float(stretch.max())>1.6 or float(area.min())<.25:
                                failed='FIXED_SHAPE_LIMIT';break
                            if samples[-1]['reference_tool_distance_m']<=.05 and name!='cold' and samples[-1]['tool_distance_m']>.05:
                                failed='LOST_TRACKING';break
                except (RuntimeError,ValueError) as exc:
                    failed=type(exc).__name__+': '+str(exc)
                env.assert_reference_unchanged()
                actual=env.runtime.steps
                budget=calls[0]-before==actual and actual<=warmup+steps
                score=(sum(s['position_mse']/.005**2+s['velocity_mse']/.05**2 for s in samples)/len(samples)
                       if samples else None)
                result=dict(name=name,reference_start_index=start,warmup_steps=warmup,requested_steps=steps,
                    completed_measurements=len(samples),actual_substeps=actual,encoder_calls=calls[0]-before,
                    budget_respected=budget,status='PASS' if failed is None and budget and len(samples)==steps else 'FAIL',
                    failure=failed,score=score,samples=samples)
                row['windows'].append(result);save()
                print(label,name,result['status'],'score',score,flush=True)
        finally:hook.remove()
        assert digest(path)==sha,'Checkpoint changed during comparison'
        del env,model,saved
        torch.cuda.empty_cache()
    baseline,candidate=report['checkpoints']
    eligible=all(w['status']=='PASS' for row in report['checkpoints'] for w in row['windows'])
    report['window_score_ratios']={c['name']:c['score']/max(b['score'],1e-12)
        for b,c in zip(baseline['windows'],candidate['windows']) if b['score'] is not None and c['score'] is not None}
    report['status']='WINDOWS_COMPLETE_PENDING_FULL_TASKS' if eligible else 'FAILED_WINDOW_GUARD'
    report['candidate_improves_all_windows']=eligible and all(v<=1 for v in report['window_score_ratios'].values())
    save();print(report['status'],flush=True)
    return 0 if eligible else 1


if __name__=='__main__':raise SystemExit(main())

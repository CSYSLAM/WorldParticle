"""Offline CPU iteration refinement from identical state and solver history.

The original 128-iteration authored rollout is preserved. At declared times,
repeat that same call at 128/256/512 iterations, restoring both State arrays
and persistent numerical/material history. The 128 repeat must be bitexact;
the entire restored rollout must also match the independently recorded one.
No labels are admitted or used by the neural candidate in this audit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np

def restore(owner,snapshot):
    import warp as wp
    for key,value in snapshot.items():
        assert '__' not in key,'This no-contact audit requires a flat state snapshot'
        current=getattr(owner,key)
        if isinstance(current,wp.array):current.assign(value)
        elif isinstance(current,np.ndarray):current[...] = value
        elif isinstance(current,(bool,int,float)):setattr(owner,key,value.item())
        else:raise TypeError((key,type(current)))

def difference(a,b,mobile,length):
    x=a['body_q'][mobile,:3].astype(float)-b['body_q'][mobile,:3]
    q1=a['body_q'][mobile,3:].astype(float);q2=b['body_q'][mobile,3:].astype(float)
    dot=np.abs((q1*q2).sum(-1)/(np.linalg.norm(q1,axis=-1)*np.linalg.norm(q2,axis=-1)))
    angle=2*np.arccos(dot.clip(0,1))
    velocity=a['body_qd'][mobile].astype(float)-b['body_qd'][mobile]
    return {'max_position_m':float(np.linalg.norm(x,axis=-1).max()),'max_position_over_L':float(np.linalg.norm(x,axis=-1).max()/length),
        'max_orientation_rad':float(angle.max()),'velocity_component_max':float(np.abs(velocity).max())}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budgets',type=int,nargs='+',default=[128,256,512])
    parser.add_argument('--probe-indices',type=int,nargs='+',default=[0,240,480,960,1440,1920,2400,2879])
    parser.add_argument('--report',type=Path,default=ROOT/'reports/refined_michell_v18/same_input_refinement.json')
    args=parser.parse_args()
    if args.budgets[0]!=128 or len(args.budgets)<3 or args.budgets!=sorted(set(args.budgets)):parser.error('Include base 128 then at least two increasing refinement budgets')
    if len(set(args.probe_indices))!=len(args.probe_indices) or not args.probe_indices or min(args.probe_indices)<0 or max(args.probe_indices)>=2880:parser.error('Unique physical substeps must lie in [0,2880)')
    import warp as wp
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import arrays,auxiliary
    cfg=json.loads((ROOT/'configs/refined_michell_data_v18.json').read_text())
    sha=subprocess.check_output(['git','-C','/home/oem/code/engine/newton','rev-parse','HEAD'],text=True).strip();assert sha==cfg['newton_sha']
    report_path=args.report
    if report_path.exists():raise FileExistsError('Keep first audit evidence')
    reference=ROOT/cfg['data_dir']/'original_audit_cpu128.npz'
    with np.load(reference,allow_pickle=False) as archive:
        saved={k:archive[k].copy() for k in ('x','q','v','omega','movable','reference_length')}
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,solvers,_=make_example(cfg['demo'],reference=True,preserve_defaults=True,iterations=128)
    assert len(solvers)==1;solver,_=solvers[0];original=solver.step
    indices=set(args.probe_indices);budgets=tuple(args.budgets);counter=0;rows=[];max_replay=0.
    report={'status':'RUNNING','newton_sha':sha,'probe_indices':sorted(indices),'budgets':list(budgets),'base_rollout_iterations':128,
        'reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),'rows':rows,'training_admission_granted':False,
        'scope':'Identical-input CPU source refinement at declared states, not full dataset, time-step convergence, physical correctness or inference acceptance.'}
    def persist():report_path.write_text(json.dumps(report,indent=2)+'\n')
    def step(state_in,state_out,control,contacts,dt,**kwargs):
        nonlocal counter,max_replay
        assert contacts is None and dt==example.sim_dt
        selected=counter in indices
        if selected:before=(arrays(state_in),arrays(state_out),auxiliary(solver))
        original(state_in,state_out,control,contacts,dt,**kwargs)
        after=(arrays(state_in),arrays(state_out),auxiliary(solver)) if selected else None
        pose=state_out.body_q.numpy();velocity=state_out.body_qd.numpy()
        expected=np.concatenate((saved['x'][counter+1],saved['q'][counter+1]),-1)
        expected_v=np.concatenate((saved['v'][counter+1],saved['omega'][counter+1]),-1)
        error=max(float(np.abs(pose-expected).max()),float(np.abs(velocity-expected_v).max()))
        max_replay=max(max_replay,error);assert error==0,('audit perturbed the original rollout',counter,error)
        if selected:
            outputs={};histories={}
            try:
                for budget in budgets:
                    restore(state_in,before[0]);restore(state_out,before[1]);restore(solver,before[2]);solver.iterations=budget
                    original(state_in,state_out,control,contacts,dt,**kwargs)
                    outputs[budget]=arrays(state_out);histories[budget]=auxiliary(solver)
                    if budget==128:
                        for actual,expected_snapshot in ((arrays(state_in),after[0]),(outputs[budget],after[1]),(histories[budget],after[2])):
                            assert actual.keys()==expected_snapshot.keys()
                            assert all(np.array_equal(value,expected_snapshot[key]) for key,value in actual.items()),('incomplete state/history restoration',counter)
            finally:
                restore(state_in,after[0]);restore(state_out,after[1]);restore(solver,after[2]);solver.iterations=128
            changes={f'{a}_vs_{b}':difference(outputs[a],outputs[b],saved['movable'],float(saved['reference_length'])) for a,b in zip(budgets,budgets[1:])}
            a,b=budgets[-2:]
            history_errors={key:float(np.abs(histories[a][key].astype(float)-histories[b][key]).max()) for key in ('joint_lambda_lin','joint_lambda_ang','body_q_prev')}
            row={'step':counter,'physical_time':counter*dt,'same_budget_repeat_state_and_history_bitexact':True,'differences':changes,'history_refinement_budgets':[a,b],'history_max_differences':history_errors}
            rows.append(row);persist();print(json.dumps(row),flush=True)
        counter+=1
    solver.step=step;persist()
    try:
        for _ in range(cfg['frames']):example.step()
        assert counter==2880 and len(rows)==len(indices)
        original_check='PASS'
        try:example.test_final()
        except Exception as error:original_check='FAIL: '+str(error)
        report.update(status='SAME_INPUT_REFINEMENT_MEASURED',physical_substeps=counter,source_original_check=original_check,
            complete_base_rollout_max_difference_from_independent_cpu128=max_replay,
            highest_refinement_pair=f'{budgets[-2]}_vs_{budgets[-1]}',
            all_probes_pose_refined_below_declared_limits=all(row['differences'][f'{budgets[-2]}_vs_{budgets[-1]}']['max_position_over_L']<cfg['position_refinement_limit_over_L'] and row['differences'][f'{budgets[-2]}_vs_{budgets[-1]}']['max_orientation_rad']<cfg['orientation_refinement_limit_rad'] for row in rows))
        persist()
    except Exception as error:
        report.update(status='AUDIT_FAILED',error=repr(error),completed_substeps=counter);persist();raise

if __name__=='__main__':main()

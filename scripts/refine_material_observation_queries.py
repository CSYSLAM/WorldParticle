"""Increase only hard VBD label precisions, without dropping any requested input."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prefixes','lower','higher','failure-audit','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--iterations',type=int,nargs='+',default=[360,480])
    p.add_argument('--micro-refinements',type=int,nargs='+',default=[],
        help='Only unresolved inputs: independently converge iterations at finer offline time steps')
    p.add_argument('--no-time-refinement',action='store_true',
        help='Bound the offline label budget to the declared iteration stages; retain unresolved inputs')
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    import torch
    from wp_vbd.free_material_observations import convergence
    from audit_surface_teacher_convergence import query_key,same_input
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=True)
    lower=torch.load(a.lower,map_location='cpu',weights_only=True,mmap=True)
    higher=torch.load(a.higher,map_location='cpu',weights_only=True,mmap=True)
    raw=torch.load(a.prefixes,map_location='cpu',weights_only=True,mmap=True)
    audit=json.loads(a.failure_audit.read_text())
    if (Path(audit['lower']).resolve()!=a.lower.resolve()
            or Path(audit['higher']).resolve()!=a.higher.resolve()):
        raise ValueError('The refinement request must describe these exact original label files')
    if (audit['status']!='FAIL_MATERIAL_OBSERVATIONS_NO_DATA_EXPORTED'
            or audit['tolerance']!={'absolute_speed_m_s':.001,'relative':.05}
            or audit['contact_exclusion_rings']!=3 or audit['candidate_margin_m']!=.004):
        raise ValueError('Only the unchanged full-set observation audit may request refinements')
    if higher['reference_numerical_adaptation']!='explicit_native_mimic_final_iteration':
        raise ValueError('This offline refinement driver preserves the explicit final-only Native mimic policy')
    for name in ('parent_checkpoint_sha256','run'):same_input(raw[name],higher[name],name)
    for name in ('parent_checkpoint_sha256','run','reference_pose_contract','reference_numerical_adaptation','reference_refinement'):
        same_input(lower[name],higher[name],name)
    indices={query_key(sample):i for i,sample in enumerate(raw['samples'])}
    by_key={query_key(sample):sample for sample in higher['samples']}
    active={tuple(row['query_key']) for row in audit['failures']}
    if not active or not active.issubset(indices) or not active.issubset(by_key):raise ValueError('Hard inputs must belong to the original source')
    if sorted(set(a.iterations))!=a.iterations or a.iterations[0]<=higher['native_iterations']:
        raise ValueError('Use strictly increasing independent higher iteration budgets')
    if (sorted(set(a.micro_refinements))!=a.micro_refinements
            or a.micro_refinements and a.micro_refinements[0]<=higher['reference_refinement']):
        raise ValueError('Additional offline time resolutions must be strictly finer')
    current={key:(higher,by_key[key],a.higher.resolve()) for key in active}
    pairs=[];report=dict(status='PLANNED',requested_queries=audit['requested_queries'],hard_queries=len(active),
        original_failed_inputs=sorted(indices[key] for key in active),stages=[],remaining_queries=len(active),
        tolerance=audit['tolerance'],mask_unchanged=True,inputs_dropped=0)
    def save():
        (a.output/'refinement.json').write_text(json.dumps(report,indent=2)+'\n')
        (a.output/'refinement_pairs.json').write_text(json.dumps(dict(schema='adaptive_native_material_pairs_v1',pairs=pairs),indent=2)+'\n')
    save();print('Hard queries',len(active),'of',audit['requested_queries'],flush=True)
    if a.plan_only:return
    for iterations in a.iterations:
        if not active:break
        destination=a.output/f'labels_i{iterations}.pt'
        command=[sys.executable,'-u','scripts/label_grasp_prefixes.py','--prefixes',str(a.prefixes),
            '--output',str(destination),'--iterations',str(iterations),'--refinement',str(higher['reference_refinement']),
            '--mimic-final-only','--device',a.device,'--query-indices',*[str(i) for i in sorted(indices[key] for key in active)]]
        report['status']='NATIVE_REFINEMENT_RUNNING';save()
        if not destination.exists():
            with (a.output/f'labels_i{iterations}.log').open('w') as log:
                code=subprocess.call(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if code:
                report.update(status='NATIVE_REFINEMENT_FAILED',failed_exit_code=code);save();raise SystemExit(code)
        result=torch.load(destination,map_location='cpu',weights_only=True,mmap=True)
        if (result['native_iterations']!=iterations or not result['valid_for_training']
                or any(not row['valid'] for row in result['endpoint_audits'])):
            raise ValueError('Higher accuracy endpoints failed the unchanged physical validity audit')
        for name in ('parent_checkpoint_sha256','run','reference_pose_contract','reference_numerical_adaptation','reference_refinement'):
            same_input(result[name],higher[name],name)
        candidates={query_key(sample):sample for sample in result['samples']}
        if not active.issubset(candidates):raise ValueError('The Native stage omitted a hard input')
        rows=[];remaining=set()
        for key in sorted(active):
            previous,left,path=current[key];right=candidates[key]
            for name in ('dt','start','seed','scene'):same_input(left['frame'][name],right['frame'][name],name)
            for name in ('native_joint_target','contact_packet','history','spatial_latent'):same_input(left[name],right[name],name)
            _,_,row=convergence(left,right)
            row.update(query_key=list(key),lower_iterations=previous['native_iterations'],higher_iterations=iterations)
            rows.append(row)
            if max(row['velocity_ratio'],row['motion_ratio'])<=1:
                pairs.append(dict(query_key=list(key),lower=str(path),higher=str(destination.resolve())))
            else:
                remaining.add(key);current[key]=(result,right,destination.resolve())
        active=remaining
        report['stages'].append(dict(iterations=iterations,queries=len(rows),remaining=len(active),rows=rows,command=command))
        report['remaining_queries']=len(active);save();print('Iterations',iterations,'remaining',len(active),flush=True)
    # Some densely folded states retain iteration noise at the original
    # microstep. Refine offline time integration, never the NN runtime.
    for refinement in ([] if a.no_time_refinement else a.micro_refinements):
        if not active:break
        previous=None
        for iterations in (180,240,360,480):
            if not active:break
            destination=a.output/f'labels_r{refinement}_i{iterations}.pt'
            command=[sys.executable,'-u','scripts/label_grasp_prefixes.py','--prefixes',str(a.prefixes),
                '--output',str(destination),'--iterations',str(iterations),'--refinement',str(refinement),
                '--mimic-final-only','--device',a.device,'--query-indices',
                *[str(i) for i in sorted(indices[key] for key in active)]]
            report['status']='NATIVE_TIME_REFINEMENT_RUNNING';save()
            if not destination.exists():
                with destination.with_suffix('.log').open('w') as log:
                    code=subprocess.call(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if code:
                    report.update(status='NATIVE_TIME_REFINEMENT_FAILED',failed_exit_code=code);save();raise SystemExit(code)
            result=torch.load(destination,map_location='cpu',weights_only=True,mmap=True)
            if (result['native_iterations']!=iterations or result['reference_refinement']!=refinement
                    or not result['valid_for_training'] or any(not row['valid'] for row in result['endpoint_audits'])):
                raise ValueError('Finer offline reference failed physical validity or resolution checks')
            for name in ('parent_checkpoint_sha256','run','reference_pose_contract','reference_numerical_adaptation'):
                same_input(result[name],higher[name],name)
            candidates={query_key(sample):sample for sample in result['samples']}
            if not active.issubset(candidates):raise ValueError('Time refinement omitted an original input')
            if previous is not None:
                old_data,old_samples,old_path=previous;rows=[];remaining=set()
                for key in sorted(active):
                    left,right=old_samples[key],candidates[key]
                    for name in ('dt','start','seed','scene'):same_input(left['frame'][name],right['frame'][name],name)
                    for name in ('native_joint_target','contact_packet','history','spatial_latent'):same_input(left[name],right[name],name)
                    _,_,row=convergence(left,right)
                    row.update(query_key=list(key),lower_iterations=old_data['native_iterations'],
                               higher_iterations=iterations,offline_microsteps=refinement)
                    rows.append(row)
                    if max(row['velocity_ratio'],row['motion_ratio'])<=1:
                        pairs.append(dict(query_key=list(key),lower=str(old_path),higher=str(destination.resolve())))
                    else:remaining.add(key)
                active=remaining;report['remaining_queries']=len(active)
                report['stages'].append(dict(iterations=iterations,offline_microsteps=refinement,
                    queries=len(rows),remaining=len(active),rows=rows,command=command))
                save();print('Microsteps',refinement,'iterations',iterations,'remaining',len(active),flush=True)
            previous=(result,candidates,destination.resolve())
    report['status']='COMPLETE_ALL_HARD_INPUTS_CONVERGED' if not active else 'INCOMPLETE_NO_FULL_COURSE_ADMISSION'
    save()
    if active:raise SystemExit(1)


if __name__=='__main__':main()

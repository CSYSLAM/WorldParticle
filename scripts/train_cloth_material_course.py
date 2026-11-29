"""Fine-tune shared cloth readouts using a fully audited native course."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=200)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--own-data',type=Path,nargs='*',default=[])
    p.add_argument('--own-validation-data',type=Path,nargs='*',default=[])
    p.add_argument('--learning-rate',type=float,default=.00005)
    p.add_argument('--resume',type=Path)
    p.add_argument('--surface-direction-readout',action='store_true')
    p.add_argument('--surface-velocity-budget-factor',type=float)
    p.add_argument('--surface-direction-boundary',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--surface-learned-slip-correction',action='store_true')
    p.add_argument('--surface-normal-correction',action='store_true')
    p.add_argument('--surface-causal-warmup',action='store_true')
    p.add_argument('--surface-direction-only',action='store_true')
    p.add_argument('--surface-increment-weight',type=float,default=0.)
    p.add_argument('--surface-direction-version',type=int,choices=(1,2,3,4,5,6),default=1)
    p.add_argument('--surface-relative-membrane-rate',action='store_true')
    p.add_argument('--surface-defect-factor',type=float);a=p.parse_args()
    course=json.loads(a.manifest.read_text())
    if not all(r.get('cache_status')=='COMPLETE' for r in course['items']):raise ValueError('Audited complete course caches required')
    train=[r['cache'] for r in course['items'] if r['split']=='training']+[str(p) for p in a.own_data]
    val=[r['cache'] for r in course['items'] if r['split']=='validation']+[str(p) for p in a.own_validation_data]
    if set(train)&set(val):raise ValueError('Whole-source validation must be disjoint')
    command=[sys.executable,'-u','scripts/train_grasp_correction.py','--checkpoint',str(a.checkpoint or course['checkpoint']),
        '--data',*train,'--validation-data',*val,'--output',str(a.output),
        '--surface-only','--surface-expert','--surface-all-readouts','--surface-material-conditioning',
        '--surface-dynamics-weight','.25','--surface-raw-position-weight','.1','--surface-self-contact-weight','.25',
        '--learning-rate',str(a.learning_rate),'--contact-batch-size','24','--updates',str(a.updates),
        '--validation-interval','10','--patience','3',
        '--replay-manifest','outputs/direct_v42/native_cache/manifest.json']
    if a.checkpoint:command.append('--allow-frozen-encoder-sources')
    if a.surface_direction_readout:command+=['--surface-direction-readout','--surface-direction-version',str(a.surface_direction_version)]
    if a.surface_velocity_budget_factor is not None:command+=['--surface-velocity-budget-factor',str(a.surface_velocity_budget_factor)]
    if a.surface_defect_factor is not None:command+=['--surface-defect-factor',str(a.surface_defect_factor)]
    if a.resume:command+=['--resume',str(a.resume)]
    if a.surface_direction_boundary is not None:command.append('--surface-direction-boundary' if a.surface_direction_boundary else '--no-surface-direction-boundary')
    if a.surface_learned_slip_correction:command.append('--surface-learned-slip-correction')
    if a.surface_normal_correction:command.append('--surface-normal-correction')
    if a.surface_causal_warmup:command.append('--surface-causal-warmup')
    if a.surface_direction_only:command.append('--surface-direction-only')
    if a.surface_increment_weight:command+=['--surface-increment-weight',str(a.surface_increment_weight)]
    if a.surface_relative_membrane_rate:command.append('--surface-relative-membrane-rate')
    subprocess.run(command,cwd=ROOT,check=True)
    report=json.loads((a.output/'training.json').read_text())
    course.update(training_output=str(a.output),training_status=report['status'],selected_update=report['selected_update'],
        status='CONDITIONALLY_TRAINED_AUTONOMOUS_TASKS_REQUIRED')
    a.manifest.write_text(json.dumps(course,indent=2)+'\n')


if __name__=='__main__':main()

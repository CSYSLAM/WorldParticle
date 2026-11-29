"""Summarize direct-response coverage and measured fixed-window losses."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plot',action='store_true')
    args=p.parse_args()
    report=json.loads((args.run/'training.json').read_text())
    seen=Counter();positive=Counter();burnin=0;recorded_calls=0;rejected_physical=0
    for update in report['training_samples']:
        for row in update['microbatches']:
            seen[row['dataset']]+=1
            if row.get('positive_measured_gradient'):positive[row['dataset']]+=1
            burnin+=row.get('causal_history_burnin_calls',0)
            recorded_calls+=row.get('neural_rounds',0)
            rejected_physical+=sum(not attempt['accepted'] for repair in row.get('adaptive_repairs',[])
                                   for attempt in repair.get('owned_physical_attempts',repair['attempts']))
    validation=[];robot_validation=[]
    for row in report['validation']:
        values=[r['loss'] for r in row['windows'] if 'loss' in r]
        validation.append(dict(update=row['update'],suite=row['suite'],accepted_windows=len(values),
            rejected_windows=len(row['windows'])-len(values),
            mean_loss=sum(values)/len(values) if values else None))
        if row['suite']=='fixed_10_development':
            for window in row['windows']:
                name=window['dataset']
                if 'loss' in window and (name.startswith('robot_cloth_') or name.endswith('_temporal_guard')):
                    robot_validation.append(dict(update=row['update'],dataset=name,loss=window['loss']))
    result=dict(status=report['status'],architecture=report['architecture'],
        completed_updates=report['completed_updates'],
        epochs_target=report.get('epochs_target'),completed_epochs=report.get('completed_epochs'),
        epoch_unit=report.get('epoch_unit'),epoch_coverage=report.get('epoch_coverage'),
        stop_reason=report.get('stop_reason','Update budget reached' if report['status']=='COMPLETED' else None),
        trainable_parameters=report.get('trainable_parameters'),
        material_readouts_only=report.get('material_readouts_only',False),
        surface_temporal_only=report.get('surface_temporal_only',False),
        surface_curvature_weight=report.get('surface_curvature_weight',0.),
        selected_update=report.get('selected_update'),
        initial_development_loss=report.get('initial_development_loss'),
        best_development_loss=report.get('best_development_loss'),
        unique_augmentation_trajectories_seen=sum(k.startswith('aug_') for k in seen),
        unique_augmentation_trajectories_positive_gradient=sum(k.startswith('aug_') for k in positive),
        official_demos_seen=len(report.get('official_demo_microbatches',{})),
        official_demos_positive_gradient=sum(v>0 for v in report.get('official_positive_gradient_microbatches',{}).values()),
        official_phase_bins=report.get('official_timeline_bins',{}),
        neural_calls_in_recorded_training_microbatches=recorded_calls,
        additional_causal_history_burnin_calls=burnin,
        failed_training_attempts=len(report['rejections']),
        bounded_rejected_physical_attempts=rejected_physical,
        native_solver_calls_in_training=report.get('native_solver_calls_in_learning'),
        validation=validation,fixed_robot_development=robot_validation,gpu=report.get('gpu'),
        scope='One or more windows per source trajectory, not every saved state or full-episode BPTT; seen-asset temporal demo validation does not prove unseen-asset generalization')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        panels=3 if robot_validation else 2
        fig,ax=plt.subplots(1,panels,figsize=(5.5*panels,4),layout='constrained')
        rows=report['training_samples']
        ax[0].plot([r['update'] for r in rows],[r['loss'] for r in rows],color='#488cc7',alpha=.55,lw=1)
        ax[0].set(xlabel='Completed optimizer updates',ylabel='Mixed microbatch loss (log scale)',yscale='log',title='Different scenes and time steps each update')
        for suite in sorted({r['suite'] for r in validation}):
            data=[r for r in validation if r['suite']==suite and not r['rejected_windows']]
            if not data:continue
            initial=data[0]['mean_loss']
            if initial is None or initial<=0:continue
            ax[1].plot([r['update'] for r in data],[r['mean_loss']/initial for r in data],marker='o',
                       label=suite.replace('_',' ')+f" (first @ {data[0]['update']})")
        ax[1].set(xlabel='Completed optimizer updates',ylabel='Loss / first measured suite loss',title='Fixed development windows')
        ax[1].legend(fontsize=7)
        if robot_validation:
            for name in sorted({row['dataset'] for row in robot_validation}):
                data=[row for row in robot_validation if row['dataset']==name]
                initial=data[0]['loss']
                if initial<=0:continue
                ax[2].plot([row['update'] for row in data],[row['loss']/initial for row in data],marker='o',label=name)
            ax[2].set(xlabel='Completed optimizer updates',ylabel='Loss / first measured window loss',
                      title='Individual fixed robot windows',yscale='log')
            ax[2].legend(fontsize=7)
        for axis in ax:axis.grid(alpha=.2)
        fig.savefig(args.output.with_suffix('.png'),dpi=170)
        plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ('official_phase_bins','gpu')}))


if __name__=='__main__':main()

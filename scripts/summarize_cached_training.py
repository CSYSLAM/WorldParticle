"""Plot the audited cached course without confusing it with rollout quality."""
import argparse,json,statistics
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-running',action='store_true',help='Explicit progress plot; does not mark the course complete')
    p.add_argument('--allow-stopped',action='store_true',help='Summarize an explicitly stopped course without marking its requested epoch budget complete')
    a=p.parse_args()
    data=json.loads((a.training/'training.json').read_text())
    complete=data['status']=='COMPLETED' and data['completed_epochs']==data['requested_epochs']
    if not complete and not ((a.allow_running and data['status']=='RUNNING') or
                             (a.allow_stopped and data['status']=='STOPPED_AT_COMPLETED_UPDATE')):
        raise ValueError('The complete declared epoch course has not finished')
    epochs=data['epoch_audits'];validation=data['validation']
    if any(r['status']!='PASS' for r in epochs):raise ValueError('Epoch coverage did not pass')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.output.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    axes[0].plot([r['epoch'] for r in epochs],[r['mean_loss'] for r in epochs],label='Training: epoch mean, noise enabled',color='#377eb8')
    if validation:
        axes[0].plot([r['completed_epochs'] for r in validation],[r['loss'] for r in validation],marker='o',label='Development: fixed windows, no noise',color='#e07a3f')
    if all(r['mean_loss']>0 for r in epochs) and all(r['loss']>0 for r in validation):axes[0].set_yscale('log')
    axes[0].set(xlabel='Complete trajectory epoch',ylabel='Raw object-balanced objective',title='Native cached pre-contact proposals; autonomous quality evaluated separately')
    axes[0].legend();axes[0].grid(alpha=.2)
    for family in sorted({k for r in validation for k in r['family_losses']}):
        rows=[r for r in validation if family in r['family_losses']]
        axes[1].plot([r['completed_epochs'] for r in rows],[r['family_losses'][family] for r in rows],label=family)
    if validation and all(v>0 for r in validation for v in r['family_losses'].values()):axes[1].set_yscale('log')
    axes[1].set(xlabel='Complete trajectory epoch',ylabel='Fixed-development family objective');axes[1].grid(alpha=.2)
    if validation:axes[1].legend(fontsize=7,ncol=4)
    fig.savefig(a.output/'loss_curve.png',dpi=160);plt.close(fig)
    lines=(a.training/'updates.jsonl').read_text().splitlines();updates=[]
    for index,line in enumerate(lines):
        if not line.strip():continue
        try:updates.append(json.loads(line))
        except json.JSONDecodeError:
            if complete or index!=len(lines)-1:raise
            # A live writer may be between writing and flushing its last row.
    result=dict(status='COMPLETED' if complete else data['status'],completed_epochs=data['completed_epochs'],
        requested_epochs=data['requested_epochs'],updates=data['completed_updates'],
        selected_update=data['selected_update'],best_development_loss=data['best_development_loss'],
        initial_development_loss=validation[0]['loss'] if validation else None,
        median_optimizer_seconds=statistics.median(r['seconds'] for r in updates),
        all_epoch_coverage_pass=True,gpu=data['gpu'],
        scope='Cached teacher-conditioned objectives only; training windows/noise differ from fixed development. No autonomous convergence or natural-motion claim.')
    if validation:
        initial=validation[0]
        selected=next((r for r in validation if r['update']==data['selected_update']),None)
        if selected is None or selected['loss']!=data['best_development_loss']:
            raise ValueError('Selected checkpoint has no matching fixed-development measurement')
        result['selected_epoch']=selected['completed_epochs']
        result['latest_development_epoch']=validation[-1]['completed_epochs']
        result['latest_development_loss']=validation[-1]['loss']
        def comparison(before,after):
            return dict(initial=before,selected=after,
                        relative_change=(after-before)/abs(before) if before else None)
        result['selected_family_objectives']={
            name:comparison(value,selected['family_losses'][name])
            for name,value in initial['family_losses'].items() if name in selected['family_losses']}
        result['regressed_families']=sorted(name for name,row in result['selected_family_objectives'].items()
                                            if row['selected']>row['initial'])
        result['selected_raw_loss_terms']={
            name:comparison(value,selected['raw_loss_terms_trajectory_mean'][name])
            for name,value in initial.get('raw_loss_terms_trajectory_mean',{}).items()
            if name in selected.get('raw_loss_terms_trajectory_mean',{})}
    if len(validation)>=4:
        last=validation[-3:];base=max(abs(last[0]['loss']),1e-12)
        result['last_three_development_relative_change']=(last[-1]['loss']-last[0]['loss'])/base
    (a.output/'convergence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

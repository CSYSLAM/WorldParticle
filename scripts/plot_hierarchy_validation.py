"""Plot observed curriculum tradeoffs, separate from dynamics test accuracy."""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'reports/shared_hierarchy_v20'


def main():
    current=json.loads((DIRECTORY/'training.json').read_text())
    previous=json.loads((DIRECTORY/'attempts/full_response_128/training.json').read_text())
    runs=[]
    for label,report in [('Full response',previous),('New modules',current)]:
        for row in report['history']:
            if row['step']:
                selection=row['validation']['selection'];groups=defaultdict(list)
                for obj in selection['objects']:groups[obj['dataset']].append(obj['normalized_change_ratio'])
                runs.append({'label':label+' @'+str(row['step']),'groups':dict(groups),'eligible':selection['eligible']})
    assert len(runs)==4,'Complete both declared 128-update runs before plotting'
    names=list(runs[0]['groups']);assert all(set(run['groups'])==set(names) for run in runs)
    labels=['Coupled mixed','Separate mixed','Curved rod','Softbody','Stiff cloth','Free rigid','Analytic rod']
    assert len(names)==len(labels)
    fig,axes=plt.subplots(1,2,figsize=(14,5),gridspec_kw={'width_ratios':[2.2,1]})
    colors=['#a8b7cf','#526e98','#eeb473','#bd6c25'];x=np.arange(len(names));width=.19
    for index,run in enumerate(runs):
        axes[0].bar(x+(index-1.5)*width,[np.mean(run['groups'][name]) for name in names],width,label=run['label'],color=colors[index])
    axes[0].axhline(1,color='#555555',linewidth=1,linestyle='--')
    axes[0].set_xticks(x,labels,rotation=25,ha='right');axes[0].set_ylabel('Mean normalized object score (initial = 1)')
    axes[0].set_title('Development validation, balanced within each scene');axes[0].legend(fontsize=9)
    worst=[max(value for values in run['groups'].values() for value in values) for run in runs]
    axes[1].bar(np.arange(4),worst,color=colors)
    axes[1].axhline(1.05,color='#bd3333',linestyle='--',label='Per-object cap = 1.05')
    axes[1].set_xticks(np.arange(4),[run['label'].replace(' @','\n@') for run in runs],rotation=10)
    axes[1].set_title('Worst object, across every validation scene');axes[1].set_ylabel('Normalized object score');axes[1].legend(fontsize=9)
    for i,(value,run) in enumerate(zip(worst,runs)):
        axes[1].text(i,value+.035,('eligible' if run['eligible'] else 'rejected')+f'\n{value:.4f}',ha='center',fontsize=9)
    axes[1].set_ylim(0,max(worst)*1.16)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('v20 curriculum experiment: same data and frozen caps; two successive 128-update runs',fontsize=12)
    fig.text(.01,.01,'Source: archived full-response and current training.json. Warm start; observed development validation, not a matched-total-budget architecture test.',fontsize=8)
    fig.tight_layout(rect=[0,.035,1,.94]);fig.savefig(DIRECTORY/'validation_curricula.png',dpi=160);plt.close(fig)
    print(DIRECTORY/'validation_curricula.png')


if __name__=='__main__':main()

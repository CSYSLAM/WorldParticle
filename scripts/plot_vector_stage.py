"""Plot full directional test errors with both physical controls."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'reports/shared_vector_v19'

def main():
    reports={mode:json.loads((DIRECTORY/f'fresh133_{mode}/evaluation.json').read_text()) for mode in ('physical','physical_vector','learned')}
    assert len({r['checkpoint_sha256'] for r in reports.values()})==1
    first=reports['learned']['results'][0]
    with np.load(first['dataset'],allow_pickle=False) as d:
        tx=d['x'].astype(float);tq=d['q'].astype(float);groups=d['object_id'];mobile=d['movable'];length=float(d['reference_length']);meta=json.loads(str(d['metadata']))
    fig,axes=plt.subplots(2,3,figsize=(13,6.2))
    colors={'physical':'#777777','physical_vector':'#d48818','learned':'#1769aa'}
    labels={'physical':'Local physical','physical_vector':'Physical vector','learned':'Learned vector'}
    for mode,report in reports.items():
        row=report['results'][0]
        with np.load(row['prediction_path'],allow_pickle=False) as d:x=d['x'].astype(float);q=d['q'].astype(float)
        times=np.arange(len(x))*row['dt'];label=labels[mode]+(' (stopped)' if not row['accepted'] else '')
        for index,obj in enumerate(first['objects']):
            key=next(i for i,g in enumerate(meta['groups']) if g['name']==obj['name']);mask=(groups==key)&mobile
            pos=np.sqrt(np.mean(np.sum(((x[:,mask]-tx[:len(x),mask])/length)**2,-1),-1))*100
            a=q[:,mask];b=tq[:len(q),mask];dot=np.abs((a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))
            angle=np.degrees(2*np.arccos(dot.clip(0,1)));angle=np.sqrt(np.mean(angle**2,-1))
            axes[0,index].plot(times,pos,color=colors[mode],label=label);axes[1,index].plot(times,angle,color=colors[mode],label=label)
            axes[0,index].set_title(obj['name']);axes[1,index].set_xlabel('Physical time (s)')
            for axis in axes[:,index]:axis.grid(alpha=.2)
    axes[0,0].set_ylabel('Position RMS (% L)');axes[1,0].set_ylabel('Orientation RMS (deg)');axes[0,0].legend(fontsize=8)
    fig.suptitle('Frozen material 1.33: both physical controls and learned vector response')
    fig.tight_layout();fig.savefig(DIRECTORY/'fresh133_three_way.png',dpi=160);plt.close(fig)
    print('Saved complete/explicitly-stopped three-way trajectories; plot is not acceptance.')

if __name__=='__main__':main()

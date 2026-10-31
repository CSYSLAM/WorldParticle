"""Export paired physical/learned errors, retaining all three rod cases."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'reports/shared_inverse_v18'

def main():
    learned=json.loads((DIRECTORY/'fresh_holdout_learned/evaluation.json').read_text())
    physical=json.loads((DIRECTORY/'fresh_holdout_physical/evaluation.json').read_text())
    assert learned['checkpoint_sha256']==physical['checkpoint_sha256']
    a=learned['results'][0];b=physical['results'][0]
    assert a['accepted'] and b['accepted'] and a['completed_substeps']==a['requested_substeps']==3900
    with np.load(a['dataset'],allow_pickle=False) as data:
        target_x=data['x'].copy();target_q=data['q'].copy();objects=data['object_id'].copy();mobile=data['movable'].copy()
        metadata=json.loads(str(data['metadata']));length=float(data['reference_length'])
    with np.load(a['prediction_path']) as data:ax=data['x'].copy();aq=data['q'].copy()
    with np.load(b['prediction_path']) as data:bx=data['x'].copy();bq=data['q'].copy()
    time=np.arange(len(ax))*a['dt'];fig,axes=plt.subplots(2,3,figsize=(13,6.4),sharex=True)
    for i,row in enumerate(a['objects']):
        # Exporter groups are in object_id order; fixed nodes are excluded.
        group=next(index for index,group in enumerate(metadata['groups']) if group['name']==row['name'])
        mask=(objects==group)&mobile
        for x,q,label,color in ((bx,bq,'Physical','#777777'),(ax,aq,'Learned','#1769aa')):
            position=np.sqrt(np.mean(np.sum(((x[:,mask]-target_x[:,mask])/length)**2,-1),-1))*100
            q1=q[:,mask].astype(float);q2=target_q[:,mask].astype(float)
            dot=np.sum(q1*q2,-1)/(np.linalg.norm(q1,axis=-1)*np.linalg.norm(q2,axis=-1))
            angle=np.degrees(2*np.arccos(np.clip(np.abs(dot),0,1)));angle=np.sqrt(np.mean(angle**2,-1))
            axes[0,i].plot(time,position,label=label,color=color);axes[1,i].plot(time,angle,label=label,color=color)
        axes[0,i].set_title(row['name']);axes[1,i].set_xlabel('Physical time (s)')
        for axis in axes[:,i]:axis.grid(alpha=.2)
    axes[0,0].set_ylabel('Position RMS (% L)');axes[1,0].set_ylabel('Orientation RMS (deg)');axes[0,0].legend()
    fig.suptitle('Frozen material 1.17: full 6.5 s rollout, same physical budget')
    fig.tight_layout();fig.savefig(DIRECTORY/'heldout_ablation.png',dpi=160);plt.close(fig)
    l=DIRECTORY/'native/vbd.example_cable_twist_transfer.json';p=DIRECTORY/'curve_physical.json'
    if l.exists() and p.exists():
        a=json.loads(l.read_text());b=json.loads(p.read_text())
        assert a['checkpoint_sha256']==b['checkpoint_sha256'] and a['implementation_sha256']==b['implementation_sha256']
        target=json.loads((ROOT/'reports/rod_curvature_v13/transfer_cpu256_final.json').read_text())['twist_profiles_radians']
        fig,axes=plt.subplots(1,3,figsize=(13,3.5))
        for axis,name in zip(axes,('straight','v_kink','semicircle')):
            for values,label,color in ((target[name],'CPU 256 reference','#222222'),(b['original_task_metrics']['twist_profiles_radians'][name],'Physical','#e79624'),(a['original_task_metrics']['twist_profiles_radians'][name],'Learned','#1769aa')):
                axis.plot(np.linspace(0,1,len(values)),np.degrees(values),label=label,color=color)
            axis.set_title(name);axis.set_xlabel('Normalized segment index');axis.grid(alpha=.2)
        axes[0].set_ylabel('Terminal material twist (deg)');axes[0].legend(fontsize=8)
        fig.suptitle('Original transfer task: terminal profiles after 6.5 s')
        fig.tight_layout();fig.savefig(DIRECTORY/'curve_ablation.png',dpi=160);plt.close(fig)
    print('Saved paired error figures; no acceptance status inferred from plots.')

if __name__=='__main__':main()

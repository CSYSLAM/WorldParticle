"""Show free-ring geometry and shape spectra from a measured saved rollout."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,default=ROOT/'reports/rod_cycle_v10/heldout_michell/evaluation.json')
    args=parser.parse_args();evaluation=json.loads(args.evaluation.read_text());row=evaluation['results'][0]
    with np.load(ROOT/row['dataset'],allow_pickle=False) as data:
        truth=data['x'][row['completed_substeps']].astype(np.float64)
        objects=data['object_id'];mobile=data['movable'];joints=data['joints'];metadata=json.loads(str(data['metadata']))
    with np.load(ROOT/row['prediction_path'],allow_pickle=False) as data:prediction=data['x'][-1].astype(np.float64)
    selected=[obj for obj in np.unique(objects) if np.any(mobile[objects==obj])]
    figure=plt.figure(figsize=(11,3.6*len(selected)),layout='constrained');measurements=[]
    for i,obj in enumerate(selected):
        ids=np.flatnonzero(objects==obj);a=truth[ids]-truth[ids].mean(0);b=prediction[ids]-prediction[ids].mean(0)
        def spectrum(x):return np.sqrt(np.maximum(np.linalg.eigvalsh(x.T@x/len(x)),0))
        sa,sb=spectrum(a),spectrum(b)
        axis=figure.add_subplot(len(selected),2,2*i+1,projection='3d')
        lookup={int(node):index for index,node in enumerate(ids)}
        for left,right in joints:
            if int(left) not in lookup or int(right) not in lookup:continue
            pair=[lookup[int(left)],lookup[int(right)]]
            axis.plot(*a[pair].T,color='black',linewidth=1.5)
            axis.plot(*b[pair].T,color='tab:orange',linewidth=1.4,linestyle='--')
        axis.plot([],[],[],color='black',label='Authored VBD reference')
        axis.plot([],[],[],color='tab:orange',linestyle='--',label='Shared learned inference')
        extent=max(np.ptp(np.concatenate((a,b)),axis=0).max()/2,.1)
        axis.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent),xlabel='x [m]',ylabel='y [m]',zlabel='z [m]',title=metadata['groups'][int(obj)]['name']+' | centered; rotations retained')
        axis.set_box_aspect((1,1,1));axis.legend(fontsize=8)
        bars=figure.add_subplot(len(selected),2,2*i+2);p=np.arange(3)
        bars.bar(p-.18,sa,width=.36,color='black',label='Authored VBD reference')
        bars.bar(p+.18,sb,width=.36,color='tab:orange',label='Shared learned inference')
        bars.set(xticks=p,xticklabels=['Smallest','Middle','Largest'],ylabel='Principal position RMS [m]',title='Size and nonplanarity, independent of rigid pose')
        bars.legend(fontsize=8);bars.grid(axis='y',alpha=.2)
        measurements.append({'object_id':int(obj),'reference_principal_rms_m':sa.tolist(),'predicted_principal_rms_m':sb.tolist()})
    figure.suptitle(f'Unseen stiffness factor 1.1 | {row["physical_seconds"]:g} s | same checkpoint',fontsize=12)
    output=args.evaluation.parent/'shape_comparison.png';figure.savefig(output,dpi=140);plt.close(figure)
    (args.evaluation.parent/'shape_metrics.json').write_text(json.dumps({'checkpoint_sha256':evaluation['checkpoint_sha256'],'results':measurements,'figure':str(output.relative_to(ROOT)),'scope':'Measured shape comparison. Raw world-coordinate errors remain in evaluation.json; no full-duration held-out task or speed acceptance claim.'},indent=2)+'\n')
    print(json.dumps(measurements,indent=2))


if __name__=='__main__':main()

"""Plot measured held-out rod trajectories in physical coordinates."""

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
    parser.add_argument('--summary',type=Path,default=ROOT/'reports/rod_history_v9/suite/summary.json')
    args=parser.parse_args()
    summary=json.loads(args.summary.read_text())
    outputs=[]
    for row in summary['cases']:
        if row['split']!='test' or not row['dataset_id'].startswith('vbd.example_cable_'):continue
        result=row['rollout'];reference=Path(result['dataset']);prediction=Path(result['prediction_path'])
        with np.load(reference,allow_pickle=False) as data:
            truth=data['x'].copy();joints=data['joints'].copy();mobile=data['movable'].copy()
        with np.load(prediction,allow_pickle=False) as data:inferred=data['x'].copy()
        truth=truth[:len(inferred)];times=np.arange(len(inferred))*result['dt']
        error=np.linalg.norm(inferred[:,mobile]-truth[:,mobile],axis=-1)
        figure=plt.figure(figsize=(12,4.5),layout='constrained')
        shape=figure.add_subplot(121,projection='3d');curve=figure.add_subplot(122)
        for a,b in joints:
            shape.plot(*truth[-1,[a,b]].T,color='black',linewidth=1.6)
            shape.plot(*inferred[-1,[a,b]].T,color='tab:orange',linewidth=1.3,linestyle='--')
        shape.plot([],[],[],color='black',label='Authored VBD reference')
        shape.plot([],[],[],color='tab:orange',linestyle='--',label='Shared learned inference')
        points=np.concatenate((truth[-1],inferred[-1]));extent=np.ptp(points,axis=0)
        shape.set_box_aspect(np.maximum(extent,.1*max(extent.max(),1e-6)))
        shape.set(xlabel='x [m]',ylabel='y [m]',zlabel='z [m]',title=f'Final pose at {times[-1]:g} s')
        shape.legend(fontsize=8)
        curve.plot(times,np.sqrt(np.mean(error**2,axis=-1)),label='Position RMSE')
        curve.plot(times,np.quantile(error,.95,axis=-1),label='Position p95',alpha=.7)
        curve.set(xlabel='Physical time [s]',ylabel='Position error [m]',title='Unseen stiffness factor 1.1')
        curve.legend();curve.grid(alpha=.2)
        figure.suptitle(row['dataset_id']+' | same checkpoint for every type',fontsize=10)
        destination=prediction.parent/'comparison.png';figure.savefig(destination,dpi=150);plt.close(figure)
        outputs.append({'dataset_id':row['dataset_id'],'path':str(destination.relative_to(ROOT)),'physical_seconds':float(times[-1]),'accepted':result['accepted']})
    report={'checkpoint_sha256':summary['checkpoint_sha256'],'figures':outputs,'scope':'Measured held-out episodes, no claim of full authored task acceptance or realtime speed'}
    (args.summary.parent/'visual_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

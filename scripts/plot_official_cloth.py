"""Plot reference and autonomous cloth motion without rendering a replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--prediction',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--label',default='shared inference');a=p.parse_args()
    with np.load(a.reference) as data:
        truth=data['x'];rest=data['rest_x'];mobile=data['movable'];metadata=json.loads(str(data['metadata']))
    with np.load(a.prediction) as data:predicted=data['x']
    count=min(len(truth),len(predicted));truth=truth[:count];predicted=predicted[:count];dt=metadata['dt']
    # Pick the same material midline for both trajectories, including pins.
    y=rest[:,1];level=y[np.argmin(np.abs(y))];ids=np.where(np.isclose(y,level,atol=1e-6))[0];ids=ids[np.argsort(rest[ids,0])]
    fig,axes=plt.subplots(1,4,figsize=(14,3.8),constrained_layout=True)
    colors=['#333d48','#087e8b'];labels=['Newton reference',a.label]
    for seq,color,label in zip([truth,predicted],colors,labels):
        mean=seq[:,mobile].mean(1);axes[0].plot(mean[:,0],mean[:,2],color=color,label=label)
    axes[0].set_title('Center trajectory');axes[0].set_xlabel('x (m)');axes[0].set_ylabel('z (m)');axes[0].legend(fontsize=8)
    for axis,second in zip(axes[1:],[.4,1.,2.]):
        frame=min(count-1,round(second/dt))
        for seq,color,label in zip([truth,predicted],colors,labels):axis.plot(seq[frame,ids,0],seq[frame,ids,2],color=color,label=label,linewidth=2)
        axis.scatter(rest[~mobile,0].mean(),rest[~mobile,2].mean(),s=20,color='#c64035',zorder=3)
        axis.set_title(f'Material midline: {frame*dt:.2f} s');axis.set_xlabel('x (m)')
    for axis in axes:axis.axhline(0,color='#ccd1d5',linewidth=1);axis.grid(alpha=.2);axis.set_aspect('equal',adjustable='box')
    fig.suptitle('Original asset, materials and timestep; autonomous shared inference',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);plt.close(fig)

if __name__=='__main__':main()

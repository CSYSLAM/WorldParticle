"""Compare original task measurements without conflating geometry and training."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    paths=[('VBD 256 iterations','reports/rod_curvature_v13/transfer_cpu256_final.json','black','--'),
        ('v11 operator','reports/rod_boundary_v11/native_velocity_transfer.json','#a1a1aa',':'),
        ('v14 operator','reports/rod_precision_v14/native_transfer_probe.json','#ea580c','-.'),
        ('v15 flexure operator','reports/rod_flexure_v15/native_transfer_probe.json','#2563eb','-')]
    calibrated=ROOT/'reports/shared_refined_v16/native/vbd.example_cable_twist_transfer.json'
    if calibrated.exists():paths.append(('v16 calibrated','reports/shared_refined_v16/native/vbd.example_cable_twist_transfer.json','#16a34a','--'))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4),layout='constrained');sources={}
    for label,path,color,style in paths:
        raw=(ROOT/path).read_bytes();record=json.loads(raw)
        profiles=record.get('twist_profiles_radians') or record['original_task_metrics']['twist_profiles_radians']
        for axis,name in zip(axes,('straight','v_kink','semicircle')):
            values=np.degrees(profiles[name]);axis.plot(np.arange(len(values)),values,color=color,linestyle=style,linewidth=1.8,label=label)
        sources[label]={'path':path,'sha256':hashlib.sha256(raw).hexdigest(),'test_final':record['test_final']}
    for axis,title in zip(axes,('Straight rod','Concentrated curvature','Semicircle')):
        axis.set(title=title,xlabel='Body index');axis.grid(alpha=.22)
    axes[0].set_ylabel('Authored material-axis rotation (degrees)')
    axes[1].plot([14],[8],marker='x',color='#b91c1c',markersize=7,label='V pre-kink threshold')
    axes[0].legend(fontsize=8,frameon=False);axes[1].legend(fontsize=8,frameon=False,loc='upper right')
    title='Geometry operators retain the v10 NN; v16 adds separate encoder calibration' if calibrated.exists() else 'Original 6.5 s transfer task: geometry operators share the same trained v10 neural tensors'
    fig.suptitle(title,fontsize=11)
    directory=ROOT/'reports/rod_flexure_v15';fig.savefig(directory/'twist_profiles.png',dpi=160);plt.close(fig)
    (directory/'twist_profiles_provenance.json').write_text(json.dumps({'status':'FIGURE_EXPORTED','sources':sources,'scope':'Original terminal measurements; operator variants are not additional optimizer stages. v16, when present, is a separate calibration.'},indent=2)+'\n')


if __name__=='__main__':main()

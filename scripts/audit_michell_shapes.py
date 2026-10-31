"""Compare unstable-ring reference shapes without treating spectra as labels."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def points(data,segment_length):
    # Same start-node convention as the pinned Newton examples/vbd/_viewer.py.
    q=data['q'].astype(float);v=np.zeros_like(data['x'],dtype=float);v[...,2]=segment_length/2
    cross=np.cross(q[...,:3],v)
    return data['x'].astype(float)-(v+2*(q[...,3:]*cross+np.cross(q[...,:3],cross)))

def shape(points):
    center=points-points.mean(-2,keepdims=True)
    covariance=np.einsum('tni,tnj->tij',center,center)/points.shape[-2]
    eigen=np.linalg.eigvalsh(covariance).clip(0)
    return np.sqrt(eigen),3*eigen[:,0]/eigen.sum(-1).clip(1e-30)

def main():
    cfg=json.loads((ROOT/'configs/refined_michell_data_v18.json').read_text())
    newton=Path('/home/oem/code/engine/newton');sha=subprocess.check_output(['git','-C',str(newton),'rev-parse','HEAD'],text=True).strip();assert sha==cfg['newton_sha']
    source=newton/'newton/examples/vbd/example_cable_michell_threshold.py'
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Example')
    constants={}
    for node in cls.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            try:constants[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    segment=2*constants['RING_RADIUS']*np.sin(np.pi/constants['NUM_SEGMENTS'])
    directory=ROOT/cfg['report_dir'];data=[];reports=[]
    for budget in cfg['budgets']:
        path=ROOT/cfg['data_dir']/f'original_audit_cpu{budget}.npz'
        with np.load(path,allow_pickle=False) as values:data.append({k:values[k].copy() for k in values.files})
        reports.append(json.loads((directory/f'original_audit_cpu{budget}_final.json').read_text()))
    assert reports[0]['test_final']==reports[1]['test_final']=='PASS'
    assert data[0]['x'].shape==data[1]['x'].shape
    for key in ('object_id','kind','movable','rest_x','rest_q','joint_stiffness','input_force','input_torque'):assert np.array_equal(data[0][key],data[1][key]),key
    low,high=(points(d,segment) for d in data);length=float(data[0]['reference_length']);rows=[]
    metadata=json.loads(str(data[0]['metadata']))
    for i,group in enumerate(metadata['groups']):
        ids=data[0]['object_id']==i;assert ids.sum()==constants['NUM_SEGMENTS']
        a,ca=shape(low[:,ids]);b,cb=shape(high[:,ids]);difference=np.linalg.norm(a-b,axis=-1)
        rows.append({'group':group['name'],'dynamic_entities':int(data[0]['movable'][ids].sum()),
            'maximum_principal_rms_difference_m':float(difference.max()),'maximum_principal_rms_difference_over_L':float(difference.max()/length),
            'terminal_principal_rms_m_lower':a[-1].tolist(),'terminal_principal_rms_m_higher':b[-1].tolist(),
            'terminal_coplanarity_lower':float(ca[-1]),'terminal_coplanarity_higher':float(cb[-1]),'maximum_coplanarity_difference':float(np.abs(ca-cb).max())})
    result={'status':'SHAPE_REFINEMENT_MEASURED','newton_sha':sha,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_terminal_checks':[r['test_final'] for r in reports],'physical_seconds':(len(data[0]['x'])-1)*metadata['dt'],'rows':rows,
        'all_entities_of_subcritical_and_critical_source_cases_are_fixed':all(r['dynamic_entities']==0 for r in rows[:4]),
        'source_test_note':'Original example freezes factor<=1 rings. Passing its stable-group check is not a learned dynamic critical-threshold prediction.',
        'training_admission_granted':False,'scope':'Rotation/translation invariant centerline spectra and original coplanarity only. Spectra discard overall rigid orientation and node correspondence, but not temporal oscillation phase. This audit cannot distinguish temporal phase separation from local solver error, or certify full pose, twist/history convergence, physical correctness or source label admission.'}
    (directory/'shape_refinement.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dynamic=[i for i,row in enumerate(rows) if row['dynamic_entities']]
    fig,axes=plt.subplots(2,len(dynamic),figsize=(12,6),sharex=True,squeeze=False)
    time=np.arange(len(low))*metadata['dt']
    for column,index in enumerate(dynamic):
        ids=data[0]['object_id']==index
        for values,budget,style in ((low,cfg['budgets'][0],'-'),(high,cfg['budgets'][1],'--')):
            spectrum,coplanarity=shape(values[:,ids])
            for axis in range(3):axes[0,column].plot(time,spectrum[:,axis],style,color=('tab:blue','tab:orange','tab:green')[axis],alpha=.8,label=f'{budget}, axis {axis+1}')
            axes[1,column].plot(time,coplanarity,style,label=f'{budget} iterations')
        axes[0,column].set_title(rows[index]['group']);axes[1,column].set_xlabel('Physical time (s)')
        for axis in axes[:,column]:axis.grid(alpha=.2)
    axes[0,0].set_ylabel('Principal centerline RMS (m)');axes[1,0].set_ylabel('Original coplanarity metric')
    axes[0,0].legend(fontsize=7,ncol=2);axes[1,0].legend(fontsize=8)
    fig.suptitle('Michell reference: both original tests PASS; shapes still differ')
    fig.tight_layout();fig.savefig(directory/'shape_refinement.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()

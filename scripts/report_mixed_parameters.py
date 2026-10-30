"""Material-response diagnostics and a paired-friction scientific figure."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from wp_vbd.mixed_experiment import load_sample,select,configure
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_physics import rod_measure
from wp_vbd import math3d as so3
from wp_vbd.runtime import CapturedStepper


def main():
    config=json.loads((ROOT/'configs/mixed_response_v1.json').read_text());configure(config);sys.modules['newton']=None
    checkpoint=torch.load(ROOT/config['checkpoint_dir']/'shared.pt',weights_only=True)
    model=MixedSolver(checkpoint['config']['model']).cuda().eval();model.load_state_dict(checkpoint['model'])
    records=[]
    for index in (3,4,6,7):
        scene,states=load_sample(ROOT/config['data_dir']/f'mixed_{index:02d}.npz')
        current=select(states,slice(0,1));graph=CapturedStepper(model,scene,current,config['dt']);sequence=[current];accepted=True
        for _ in range(240):
            current,d=graph.step(current)
            if not bool(d['accepted'].all()):accepted=False;break
            sequence.append(current)
        predicted={k:torch.cat([getattr(s,k) for s in sequence],0) for k in ('x','q')}
        def observable(values):
            p=values['x'][:,scene.tets];f=(p[:,:,1:]-p[:,:,:1]).transpose(-1,-2)@scene.tet_Dm
            strain=(f.transpose(-1,-2)@f-torch.eye(3,device='cuda')).square().sum((-1,-2)).sqrt()
            joints=scene.joints[scene.joint_tag==1];qa=so3.multiply(values['q'][:,joints[:,0]],scene.anchor_qp[scene.joint_tag==1]);qb=so3.multiply(values['q'][:,joints[:,1]],scene.anchor_qc[scene.joint_tag==1])
            curvature=rod_measure(qa,qb)-scene.rod_rest[scene.joint_tag==1]
            return {'maximum_tet_metric_strain':float(strain.max()),'settled_rod_mean_squared_curvature':float(curvature[-30:].square().sum(-1).mean())}
        records.append({'data_index':index,'kind':'training-parameter response diagnostic, not a held-out test','completed_steps':len(sequence)-1,'accepted':accepted,'learned':observable(predicted),'teacher':observable(states)})
        print(records[-1],flush=True)
    soft_order=records[0]['learned']['maximum_tet_metric_strain']>records[1]['learned']['maximum_tet_metric_strain']
    teacher_soft=records[0]['teacher']['maximum_tet_metric_strain']>records[1]['teacher']['maximum_tet_metric_strain']
    rod_order=records[2]['learned']['settled_rod_mean_squared_curvature']>records[3]['learned']['settled_rod_mean_squared_curvature']
    teacher_rod=records[2]['teacher']['settled_rod_mean_squared_curvature']>records[3]['teacher']['settled_rod_mean_squared_curvature']
    report={'status':'DIAGNOSTICS_EXECUTED','cases':records,'softer_softbody_larger_peak_strain':soft_order,'reference_softbody_order':teacher_soft,'softer_cable_larger_curvature':rod_order,'reference_cable_order':teacher_rod,'scope':'Material response observations on training parameter pairs; frozen unseen combinations are reported separately.'}
    directory=ROOT/config['report_dir'];(directory/'parameter_response.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figure,axis=plt.subplots(figsize=(8,4))
    for index,color,mu in [(0,'#2563eb',0.),(1,'#dc2626',.65)]:
        scene,reference=load_sample(ROOT/'.local/mixed_response_v1/frozen_test'/f'mixed_{index:02d}.npz','cpu')
        prediction=np.load(directory/f'frozen_{index:02d}_prediction.npz')
        entity=scene.metadata['particle_count']+next(g['body_start'] for g in scene.metadata['groups'] if g['family']=='rigid')
        teacher=reference['x'][:,entity,0].numpy();learned=prediction['x'][:,entity,0]
        axis.plot(np.arange(len(teacher))*config['dt'],teacher-teacher[0],color=color,label=f'VBD mu={mu:g}',linewidth=2)
        axis.plot(np.arange(len(learned))*config['dt'],learned-learned[0],color=color,linestyle='--',label=f'learned mu={mu:g}')
    axis.set(xlabel='Simulated time (s)',ylabel='Free box horizontal displacement (m)',title='Same unseen material combination; only friction changes')
    axis.legend();axis.grid(alpha=.2);figure.tight_layout();figure.savefig(directory/'friction_response.png',dpi=160);plt.close(figure)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

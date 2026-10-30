"""Independent coupled rollouts, force transfer and a zero-stiffness counterfactual."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
import torch

from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.mixed_experiment import configure,load_sample,select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/mixed_coupled_v3/shared.pt')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'reports/coupling_v3/final')
    args=parser.parse_args();raw=args.checkpoint.read_bytes();checkpoint=torch.load(io.BytesIO(raw),weights_only=True)
    config=checkpoint['config'];configure(config);sys.modules['newton']=None
    model=MixedSolver(config['model']).cuda().eval();model.load_state_dict(checkpoint['model'])
    args.report_dir.mkdir(parents=True,exist_ok=True)
    records=[];saved={}
    cases=[('demo',ROOT/config['data_dir']/'mixed_00.npz'),('validation',ROOT/config['data_dir']/'mixed_08.npz'),('development_test',ROOT/config['data_dir']/'mixed_09.npz'),('disabled',ROOT/'.local/coupling_v3/decoupled/mixed_00.npz')]
    for name,path in cases:
        scene,states=load_sample(path);initial=select(states,slice(0,1))
        graph=CapturedStepper(model,scene,initial,config['dt']);current=initial;sequence=[current];accepted=True
        with torch.no_grad():
            for _ in range(config['steps']):
                candidate,d=graph.step(current)
                if not bool(d['accepted'].all()):accepted=False;break
                current=candidate;sequence.append(current)
        predicted={key:torch.cat([getattr(s,key) for s in sequence],0) for key in ('x','q','v','omega')}
        objects=[]
        for obj,group in enumerate(scene.metadata['groups']):
            mask=(scene.object_id==obj)&scene.movable
            error=(predicted['x'][:,mask]-states['x'][:len(sequence),mask]).norm(dim=-1)/scene.length
            angle=so3.log(so3.multiply(predicted['q'][:,mask],so3.conjugate(states['q'][:len(sequence),mask]))).norm(dim=-1)
            objects.append({'family':group['family'],'position_rmse_over_L':float(error.square().mean().sqrt()),'angular_rmse_radians':float(angle.square().mean().sqrt()) if group['family'] in ('rigid','joint','rod') else None})
        p=predicted['x'][:,scene.tets];f=(p[:,:,1:]-p[:,:,:1]).transpose(-1,-2)@scene.tet_Dm
        sites=predicted['x'][:,scene.site_owner]+so3.rotate(predicted['q'][:,scene.site_owner],scene.site_local)
        clearance=float((sites[...,2]-scene.site_radius-scene.plane_height).min())
        body=int(scene.attachments[0,1]);particles=scene.attachments[:,0]
        def gap(values):
            return values['x'][:,scene.attachments[:,1]]+so3.rotate(values['q'][:,scene.attachments[:,1]],scene.attachment_anchor)-values['x'][:,particles]
        gaps=gap(predicted);reference_gap=gap(states)[:len(sequence)]
        future_poison=0. if name=='demo' else None
        if name=='demo':
            # Start from the same accepted state; no future label is available
            # to this independent stepper.
            poisoned={key:value.clone() for key,value in states.items()}
            for value in poisoned.values():value[1:]=float('nan')
            again=select(poisoned,slice(0,1))
            for i in range(3):
                again,d=graph.step(again)
                assert bool(d['accepted'].all())
                future_poison=max(future_poison,float((again.x-predicted['x'][i+1:i+2]).abs().max()))
            assert future_poison<=1e-6
            zero=torch.zeros_like(initial.x);force=zero.clone();force[:,body,0]=1.
            baseline,d=graph.step(initial,zero,zero)
            pulled,e=graph.step(initial,force,zero)
            body_to_cloth=float((pulled.x[:,particles]-baseline.x[:,particles]).norm())
            force.zero_();force[:,particles[0],0]=1.
            pulled_back,e2=graph.step(initial,force,zero)
            cloth_to_body=float((pulled_back.x[:,body]-baseline.x[:,body]).norm())
            other=(scene.interaction_id!=scene.interaction_id[body])
            unrelated=float((pulled.x[:,other]-baseline.x[:,other]).abs().max())
            assert bool(d['accepted'].all()&e['accepted'].all()&e2['accepted'].all())
            assert min(body_to_cloth,cloth_to_body)>1e-8 and unrelated<=1e-7,(body_to_cloth,cloth_to_body,unrelated)
            transfer={'body_force_changes_cloth_position_m':body_to_cloth,'cloth_force_changes_body_position_m':cloth_to_body,'unrelated_component_max_position_change_m':unrelated,'force_N':1.}
        if name=='disabled':
            zero=torch.zeros_like(initial.x);force=zero.clone();force[:,body,0]=1.
            baseline,d=graph.step(initial,zero,zero);pulled,e=graph.step(initial,force,zero)
            disabled_transfer=float((pulled.x[:,particles]-baseline.x[:,particles]).abs().max())
            assert bool(d['accepted'].all()&e['accepted'].all()) and disabled_transfer<=1e-7
        records.append({'case':name,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'accepted':accepted,'steps':len(sequence)-1,'objects':objects,'minimum_physical_plane_clearance':clearance,'minimum_detF':float(torch.linalg.det(f).min()),'attachment_gap_rms_m':float(gaps.square().sum(-1).mean().sqrt()),'reference_attachment_gap_rms_m':float(reference_gap.square().sum(-1).mean().sqrt()),'attachment_force_rms_N':float((gaps*scene.attachment_stiffness[None,:,None]).square().sum(-1).mean().sqrt()),'future_label_poison_max_position_error':future_poison})
        saved[name]=(scene,{key:value.cpu().numpy() for key,value in predicted.items()},{key:value.cpu().numpy() for key,value in states.items()})
        np.savez_compressed(args.report_dir/f'{name}_prediction.npz',**saved[name][1])
        print(json.dumps(records[-1],indent=2),flush=True)
    body=int(saved['demo'][0].attachments[0,1])
    body_difference=float(saved['demo'][1]['x'][-1,body,0]-saved['disabled'][1]['x'][-1,body,0])
    reference_difference=float(saved['demo'][2]['x'][-1,body,0]-saved['disabled'][2]['x'][-1,body,0])
    passed=all(r['accepted'] and r['steps']==config['steps'] and r['minimum_physical_plane_clearance']>=-1e-7 and r['minimum_detF']>=.05 for r in records)
    report={'status':'COUPLED_ROLLOUTS_EXECUTED' if passed else 'FAIL','architecture':checkpoint['architecture'],'checkpoint_step':checkpoint['step'],'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'same_checkpoint_all_cases_and_types':True,'newton_import_blocked':True,'bidirectional_external_force_transfer':transfer,'zero_stiffness_body_force_to_cloth_position_change_m':disabled_transfer,'coupled_minus_disabled_final_box_x_m':body_difference,'reference_coupled_minus_disabled_final_box_x_m':reference_difference,'box_counterfactual_direction_agrees':body_difference*reference_difference>0,'cases':records,'scope':config['scope'],'formal_whole_demo_acceptance':False}
    (args.report_dir/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(10,4))
    for name,color in [('demo','#2563eb'),('disabled','#dc2626')]:
        scene,predicted,teacher=saved[name];label='attached' if name=='demo' else 'stiffness 0'
        particles=scene.attachments[:,0].cpu().numpy()
        for values,style,source in [(teacher,'-','VBD'),(predicted,'--','learned')]:
            t=np.arange(len(values['x']))*config['dt']
            axes[0].plot(t,values['x'][:,body,0]-values['x'][0,body,0],style,color=color,label=f'{source}: {label}')
            axes[1].plot(t,values['x'][:,particles,2].mean(-1),style,color=color)
    axes[0].set(ylabel='Box horizontal displacement (m)',xlabel='Simulated time (s)');axes[0].legend(fontsize=8)
    axes[1].set(ylabel='Attachment-node mean height (m)',xlabel='Simulated time (s)')
    for axis in axes:axis.grid(alpha=.2)
    figure.tight_layout();figure.savefig(args.report_dir/'attachment_effect.png',dpi=160);plt.close(figure)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))


if __name__=='__main__':main()

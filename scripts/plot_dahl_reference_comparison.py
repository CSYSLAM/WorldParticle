"""Compare full authored Dahl cycles against a refined source audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from audit_dahl_reference_budget import load,bend_trace


def reference_curves(values):
    frames=np.arange(10,len(values['x']),10);bend=[bend_trace(values,i)[frames] for i in (0,1)]
    reaction=[]
    for obj in (2,3):
        rows=np.flatnonzero(values['object_id'][values['joints'][:,1]]==obj)
        torque=values['joint_stiffness'][rows,5][None]*values['history__kappa'][:,rows,2]+values['history__stress'][:,rows,2]
        # The authored case range also includes its FREE root, whose kappa
        # and sigma are zero. Match that diagnostic denominator explicitly.
        joint_range_size=int(np.sum(values['object_id']==obj))
        assert len(rows)+1==joint_range_size
        reaction.append((torque.sum(-1)/joint_range_size)[frames])
    tip=np.flatnonzero(values['object_id']==0)[-1]
    force=-values['input_force'][::10,tip,2]
    return {'bend':bend,'reaction':reaction,'force':force}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-report',type=Path,default=ROOT/'reports/rod_boundary_v11/native_velocity_dahl.json')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/rod_boundary_v11/dahl_full_comparison')
    args=parser.parse_args();native=json.loads(args.model_report.read_text());metrics=native['original_task_metrics']
    authored=reference_curves(load('.local/rod_history_v9/vbd.example_cable_dahl_hysteresis_train.npz'))
    refined=reference_curves(load('.local/rod_boundary_v11/dahl_cpu512_full.npz'))
    force=np.asarray(metrics['force']);command=np.asarray(metrics['twist_command'])
    assert len(force)==840 and np.max(np.abs(force-refined['force']))<1e-7
    figure,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained');results=[];cycle=720
    for i,name in enumerate(('Elastic','Dahl')):
        for kind,column,unit,x in [('bend',0,'Tip deflection [m]',force),('reaction',1,'Twist reaction [Nm]',command)]:
            model=np.asarray(metrics['bend_downward' if kind=='bend' else 'twist_reaction'][i])
            source=refined[kind][i];old=authored[kind][i];axis=axes[i,column]
            axis.plot(x[:cycle],old[:cycle],color='gray',alpha=.65,label='Authored 10 iterations')
            axis.plot(x[:cycle],source[:cycle],color='black',label='Source audit: 512 iterations')
            axis.plot(x[:cycle],model[:cycle],color='tab:orange',linestyle='--',label='Learned inference')
            axis.set(xlabel='Force [N]' if kind=='bend' else 'Prescribed twist [rad]',ylabel=unit,title=name+' '+kind)
            axis.grid(alpha=.2);axis.legend(fontsize=8)
            rms=float(np.sqrt(np.mean((model-source)**2)));peak=float(np.max(np.abs(source)))
            results.append({'case':name.lower()+'_'+kind,'rmse':rms,'reference_absolute_peak':peak,'rmse_over_reference_peak':rms/max(peak,1e-30),'reference_final_value':float(source[-1]),'inference_final_value':float(model[-1])})
    figure.suptitle('Full 14-second authored cycle | same physical inputs and timestep\n512-iteration audit is not a full-cycle convergence certificate',fontsize=11)
    args.output.mkdir(parents=True,exist_ok=True);figure.savefig(args.output/'comparison.png',dpi=150);plt.close(figure)
    report={'status':'FULL_CYCLE_MEASURED','checkpoint_sha256':native['checkpoint_sha256'],'native_original_final_check':native['test_final'],'physical_seconds':14.,'observed_bend_point':'Authored capsule start node, matching node_xyz','observed_twist_reaction':'Authored joint-range mean of K_twist*kappa_twist + sigma_twist, including the zero FREE-root row and excluding viscous torque','force_input_max_difference':float(np.max(np.abs(force-refined['force']))),'metrics':results,'full_cycle_teacher_convergence_certified':False,'scope':'Refined-source comparison, no training use or change to the original terminal assertions. Default-budget differences and model error are separate.'}
    report['reference_sha256']={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in ('.local/rod_history_v9/vbd.example_cable_dahl_hysteresis_train.npz','.local/rod_boundary_v11/dahl_cpu512_full.npz')}
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(results,indent=2))


if __name__=='__main__':main()

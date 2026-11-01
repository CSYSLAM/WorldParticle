"""Preserve the strict Dahl failure and compare complete refined-source cycles."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from audit_dahl_reference_budget import load
from plot_dahl_reference_comparison import reference_curves


def main():
    directory=ROOT/'reports/shared_legacy_suite_v25';native=json.loads((directory/'native/dahl.json').read_text());metrics=native['original_task_metrics']
    paths={10:'.local/rod_history_v9/vbd.example_cable_dahl_hysteresis_train.npz',512:'.local/rod_boundary_v11/dahl_cpu512_full.npz',1024:'.local/rod_chain_v12/dahl_cpu1024_full.npz'}
    data={key:load(value) for key,value in paths.items()};curves={key:reference_curves(value) for key,value in data.items()}
    assert native['frames']==840 and native['failure'] is None and abs(native['physical_seconds']-14.)<1e-12
    assert native['test_final'].startswith('FAIL: bend elastic barely deflected')
    force=np.asarray(metrics['force']);command=np.asarray(metrics['twist_command']);assert len(force)==len(command)==840
    assert max(float(np.max(np.abs(force-c['force']))) for c in curves.values())<1e-7
    assert all(np.array_equal(data[512][key],data[1024][key]) for key in ('input_force','input_torque','input_x','input_q'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,2,figsize=(11,7.6),constrained_layout=True);rows=[];cycle=720
    for i,name in enumerate(('Elastic','Dahl')):
        for kind,column in [('bend',0),('reaction',1)]:
            observed=np.asarray(metrics['bend_downward' if kind=='bend' else 'twist_reaction'][i]);reference=curves[1024][kind][i];low=curves[10][kind][i];medium=curves[512][kind][i]
            peak=float(np.abs(reference).max());rms=float(np.sqrt(np.mean((observed-reference)**2)))
            rows.append({'case':name.lower()+'_'+kind,'model_reference_rms':rms,'reference_absolute_peak':peak,'rms_over_reference_peak':rms/max(peak,1e-30),'model_absolute_peak':float(np.abs(observed).max()),'model_final':float(observed[-1]),'reference_final':float(reference[-1]),'reference_512_1024_max_curve_difference':float(np.abs(reference-medium).max())})
            axis=axes[i,column];x=force if kind=='bend' else command
            axis.plot(x[:cycle],low[:cycle],color='#9ca3af',label='VBD authored budget (10)')
            axis.plot(x[:cycle],reference[:cycle],color='#111827',label='VBD refined reference (1024)')
            axis.plot(x[:cycle],observed[:cycle],color='#2563eb',ls='--',label='Shared inference')
            axis.set(xlabel='Force (N)' if kind=='bend' else 'Prescribed twist (rad)',ylabel='Tip deflection (m)' if kind=='bend' else 'Twist reaction (Nm)',title=name+' '+kind);axis.grid(alpha=.2);axis.legend(fontsize=7)
    figure.suptitle('Full 14 s | original deflection threshold FAIL | refined-source development diagnostic',fontsize=11)
    figure.savefig(directory/'dahl_behavior.png',dpi=160);plt.close(figure)
    result={'status':'FULL_CYCLE_REFINED_BEHAVIOR_MEASURED_WITH_STRICT_FAILURE','checkpoint_sha256':native['checkpoint_sha256'],'physical_seconds':14.,'original_final_check':native['test_final'],'original_deflection_threshold_unchanged':True,'input_force_max_difference':float(np.abs(force-curves[1024]['force']).max()),'reference_512_1024_control_inputs_bitexact':True,'metrics':rows,'observed_parameter_response':{'elastic_bend_peak_m':metrics['bend_rows'][0]['max_deflection'],'dahl_bend_peak_m':metrics['bend_rows'][1]['max_deflection'],'elastic_bend_residual_m':metrics['bend_rows'][0]['residual'],'dahl_bend_residual_m':metrics['bend_rows'][1]['residual'],'elastic_twist_loop_area_normalized':metrics['twist_rows'][0]['loop_area_norm'],'dahl_twist_loop_area_normalized':metrics['twist_rows'][1]['loop_area_norm'],'dahl_residual_twist_reaction_Nm':metrics['twist_rows'][1]['residual_reaction']},'reference_sha256':{str(key):hashlib.sha256((ROOT/value).read_bytes()).hexdigest() for key,value in paths.items()},'teacher_reads_during_prediction':native['trajectory_files_read'],'full_vbd_prediction_calls':native['full_vbd_calls'],'scope':'Same authored parameters, controls, timestep and measurement points. Uses complete 1024-budget default-material training reference as a development diagnostic, never a held-out generalization claim or a rewrite of strict FAIL. Clear physical hysteresis and trajectory quality still require demo behavior review.'}
    (directory/'dahl_behavior.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'metrics':rows,'parameter_response':result['observed_parameter_response']},indent=2))


if __name__=='__main__':main()

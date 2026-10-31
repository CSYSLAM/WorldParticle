"""Separate default-budget artifacts from source refinement and model error."""
import json
import hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def load(path):
    with np.load(ROOT/path,allow_pickle=False) as data:return {key:data[key].copy() for key in data.files}


def rotate(q,v):
    return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)


def bend_trace(values,obj):
    ids=np.flatnonzero(values['object_id']==obj);tip=ids[np.argmax(values['rest_x'][ids,0])]
    row=np.flatnonzero(values['joints'][:,1]==tip)[-1];local=values['anchor_c'][row].astype(np.float64)
    rest=values['rest_x'][tip].astype(np.float64)+rotate(values['rest_q'][tip].astype(np.float64),local)
    positions=values['x'][:,tip].astype(np.float64)+rotate(values['q'][:,tip].astype(np.float64),local)
    return rest[2]-positions[:,2]


def main():
    paths={10:'.local/rod_boundary_v11/dahl_cpu10_peak.npz',128:'.local/rod_boundary_v11/dahl_high_budget_peak.npz',512:'.local/rod_boundary_v11/dahl_cpu512_peak.npz',1024:'.local/rod_boundary_v11/dahl_cpu1024_peak.npz'}
    data={count:load(path) for count,path in paths.items()}
    rows=[]
    for count,values in data.items():
        objects=values['object_id'];rest=values['rest_x'];peaks=[]
        for obj in (0,1):
            ids=np.flatnonzero(objects==obj);tip=ids[np.argmax(rest[ids,0])]
            peaks.append(float(bend_trace(values,obj).max()))
        rows.append({'iterations':count,'device':'cpu','bend_elastic_peak_m':peaks[0],'bend_dahl_peak_m':peaks[1],'recorded_physical_seconds':(len(values['x'])-1)*json.loads(str(values['metadata']))['dt'],'episode_sha256':hashlib.sha256((ROOT/paths[count]).read_bytes()).hexdigest()})
    left,right=data[512],data[1024];mobile=left['movable']
    error=np.linalg.norm(left['x'][:,mobile].astype(np.float64)-right['x'][:,mobile],axis=-1)
    q1,q2=left['q'][:,mobile].astype(np.float64),right['q'][:,mobile].astype(np.float64)
    dot=np.abs((q1*q2).sum(-1)/(np.linalg.norm(q1,axis=-1)*np.linalg.norm(q2,axis=-1)))
    angle=2*np.arccos(dot.clip(0,1));length=float(left['reference_length'])
    inputs_equal={key:bool(np.array_equal(left[key],right[key])) for key in ('input_x','input_q','input_force','input_torque')}
    with np.load(ROOT/'.local/rod_history_v9/vbd.example_cable_dahl_hysteresis_train.npz',allow_pickle=False) as authored:
        cpu_gpu_difference=float(np.linalg.norm(data[10]['x'].astype(np.float64)-authored['x'][:len(data[10]['x'])].astype(np.float64),axis=-1).max())
    native=json.loads((ROOT/'reports/rod_cycle_v10/native/vbd.example_cable_dahl_hysteresis.json').read_text())
    metrics=native['original_task_metrics'];model_peaks=[float(np.max(np.asarray(curve[:180]))) for curve in metrics['bend_downward']]
    result={'status':'REFERENCE_BUDGET_MEASURED','peak_window_seconds':3.,'observed_bend_point':'Last capsule start node (child anchor), matching the original demo measurement','source_budgets':rows,'source_default_cpu_gpu_max_position_difference_m':cpu_gpu_difference,'source_512_vs_1024':{'maximum_position_difference_m':float(error.max()),'maximum_position_difference_over_L':float(error.max()/length),'maximum_angular_difference_rad':float(angle.max()),'same_current_physical_inputs':inputs_equal,'window_position_refinement_below_0_002_L':bool(error.max()/length<.002)},'trained_v10_first_3_seconds':{'checkpoint_sha256':native['checkpoint_sha256'],'bend_elastic_peak_m':model_peaks[0],'bend_dahl_peak_m':model_peaks[1],'relative_peak_errors_vs_source1024':[(p-r)/r for p,r in zip(model_peaks,(rows[-1]['bend_elastic_peak_m'],rows[-1]['bend_dahl_peak_m']))]},'scope':'Same h and physical parameters. Three-second refinement only; not full-cycle or all-demo teacher certification. Audit datasets never enter training.'}
    path=ROOT/'reports/rod_boundary_v11/dahl_reference_budget.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path.read_text())


if __name__=='__main__':main()

"""Run each original test_final on its recorded authored-budget reference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--prediction',type=Path);a=p.parse_args()
    import numpy as np
    import warp as wp
    from wp_vbd.official import make_example
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    with np.load(a.data) as archive:data={k:archive[k] for k in archive.files}
    metadata=json.loads(str(data['metadata']));identifier=metadata['official_demo']
    if metadata['parameter_factor']!=1.:raise ValueError('This check requires the original parameter baseline')
    if a.prediction:
        with np.load(a.prediction) as prediction:
            for key in ('x','q','v','omega'):data[key]=prediction[key]
    example,_,_=make_example(identifier,reference=False);state=example.state_0;n=example.model.particle_count;b=example.model.body_count
    if n:state.particle_q.assign(data['x'][-1,:n]);state.particle_qd.assign(data['v'][-1,:n])
    if b:
        q=data['q'][-1,n:n+b];com=data['body_com'][n:n+b]
        rotate=lambda quat,v:v+2*np.cross(quat[...,:3],np.cross(quat[...,:3],v)+quat[...,3:]*v)
        position=data['x'][-1,n:n+b]-rotate(q,com)
        state.body_q.assign(np.concatenate((position,q),-1));state.body_qd.assign(np.concatenate((data['v'][-1,n:n+b],data['omega'][-1,n:n+b]),-1))
        if hasattr(example,'min_stem_axis_y'):
            history=data['q'][:,n:n+b];axis=rotate(history,np.array([0,1,0],np.float32))
            example.min_stem_axis_y=float(axis[...,1].min())
    example.sim_time=(len(data['x'])-1)*metadata['dt']
    result={'demo':identifier,'reference_data_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),'teacher_iterations':metadata['teacher_iterations'],'physical_seconds':example.sim_time,'status':'RUNNING'}
    if len(data['x'])!=metadata['teacher_substeps']+1:result.update(status='FAIL_INCOMPLETE',error='Prediction did not complete the requested reference duration')
    else:
        try:example.test_final();result['status']='PASS'
        except Exception as error:result.update(status='FAIL',error=str(error))
    result['scope']='Original test_final on an autonomous learned trajectory; no teacher correction.' if a.prediction else 'Original test_final on original-budget offline reference; no learned state is involved.'
    if a.prediction:result['prediction_sha256']=hashlib.sha256(a.prediction.read_bytes()).hexdigest()
    directory=ROOT/'reports/official_demos'/('prediction_final' if a.prediction else 'teacher_final');directory.mkdir(exist_ok=True)
    (directory/(identifier+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

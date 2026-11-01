"""Audit real disjoint labels and prevent accidental continuous rollouts."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from wp_vbd.mixed_experiment import load_sample,rollout


def main():
    cfg=json.loads((ROOT/'configs/qualified_windows_v20.json').read_text());rows=[]
    for family in cfg['families']:
        for episode in cfg['episodes']:
            name=family['name']+'_'+episode['name'];record=json.loads((ROOT/cfg['report_dir']/(name+'.json')).read_text())
            assert record['status']=='PASS' and record['all_windows_qualified']
            path=ROOT/record['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
            scene,states=load_sample(path,'cpu');starts=scene.qualified_starts.numpy();horizon=scene.metadata['qualified_window_horizon']
            assert len(starts)==cfg['windows_per_episode'] and horizon==cfg['horizon']
            assert len(states['x'])==len(starts)*(horizon+1)
            assert np.array_equal(starts,np.arange(len(starts))*(horizon+1))
            assert np.array_equal(scene.qualified_step_indices.numpy(),np.concatenate([starts+offset for offset in range(horizon)]))
            assert scene.metadata['validation_windows']=={'starts':starts.tolist(),'steps':horizon}
            assert np.isfinite(states['x'].numpy()).all()
            try:rollout(None,scene,states,{'dt':scene.metadata['dt']},captured=False)
            except ValueError as error:assert 'cannot be concatenated' in str(error)
            else:raise AssertionError('Disjoint windows were treated as a continuous physical trajectory')
            with np.load(ROOT/record['initial_states_source']) as original:
                changed=0;initial_error=0.
                for index,window in enumerate(record['windows']):
                    anchor=window['anchor'];first=starts[index]
                    initial_error=max(initial_error,float(np.linalg.norm(states['x'][first].numpy()-original['x'][anchor],axis=-1).max()/scene.length))
                    changed+=any(not np.array_equal(states[key][first+1].numpy(),original[key][anchor+1]) for key in ('x','q','v','omega'))
            assert initial_error<cfg['initial_roundtrip_limit_over_L']
            rows.append({'dataset':name,'split':episode['split'],'qualified_starts':len(starts),'horizon':horizon,'original_future_labels_changed_by_fresh_queries':changed,'initial_roundtrip_over_L':initial_error,'continuous_rollout_rejected':True})
    report={'status':'PASS','results':rows,'source_splits_preserved':True,'training_and_validation_boundaries_explicit':True,'scope':'Data/layout audit only. Query qualification does not turn the failed original full-trajectory refinements into PASS or certify full P1.'}
    path=ROOT/'reports/shared_hierarchy_v20/window_verification.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Exercise actual embedded authored data and refuse inconsistent definitions."""
import argparse
from copy import deepcopy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_data import load_reference
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0,'collision_query':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD construction in data checks')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in data checks')
    def forbidden_query(*unused,**kwargs):calls['collision_query']+=1;raise AssertionError('No collision query in data checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    newton.CollisionPipeline.collide=forbidden_query
    original_data_sha256=digest(args.data)
    with np.load(args.data,allow_pickle=False) as archive:source={k:archive[k].copy() for k in archive.files}
    metadata=json.loads(str(source['metadata']));asset_file=Path(metadata['asset_definition']['asset_file'])
    original_read_text=Path.read_text
    def guard(path,*a,**kw):
        if path.resolve()==asset_file.resolve():raise AssertionError('Reconstruction reread a mutable original asset JSON')
        return original_read_text(path,*a,**kw)
    with patch.object(Path,'read_text',guard):
        scene,states=load_reference(args.data,wp,newton,allow_short_probe=not metadata['eligible_normal_course_length'])
    assert scene.metadata['asset_definition']==metadata['asset_definition']
    checks=[{'case':'embedded_static_definition_loads_without_reading_original_json','result':'PASS'}]
    if not metadata['eligible_normal_course_length']:
        try:load_reference(args.data,wp,newton)
        except ValueError as error:checks.append({'case':'short_probe_refused_by_normal_loader','failure':str(error)})
        else:raise AssertionError('Short authored data admitted to normal course')
    with tempfile.TemporaryDirectory(prefix='native-asset-data-checks-') as folder:
        labels=('missing_version','future_input_in_static_asset','wrong_material','wrong_builder',
                'wrong_configuration','wrong_dt','wrong_motion_envelope','wrong_mesh_hash','legacy_factory_injection','missing_accepted_history')
        for label in labels:
            values=source.copy();meta=deepcopy(metadata);definition=meta['asset_definition']
            if label=='missing_version':definition.pop('schema')
            elif label=='future_input_in_static_asset':definition['resolved_spec']['input_future_pose']=[[0,0,0]]
            elif label=='wrong_material':definition['resolved_spec']['objects'][1]['material']['mu']*=2
            elif label=='wrong_builder':definition['builder_sha256']='0'*64
            elif label=='wrong_configuration':definition['solver_configuration']['integrate_with_external_rigid_solver']=True
            elif label=='wrong_dt':meta['dt']*=2
            elif label=='wrong_motion_envelope':meta['self_contact_motion_budget']*=2
            elif label=='wrong_mesh_hash':definition['mesh_sha256'][str(ROOT/'assets/live/native_five_families.json')]='0'*64
            elif label=='legacy_factory_injection':meta.pop('asset_definition')
            elif label=='missing_accepted_history':values.pop('history__rod_dual')
            values['metadata']=np.asarray(json.dumps(meta));path=Path(folder)/(label+'.npz');np.savez_compressed(path,**values)
            try:load_reference(path,wp,newton,allow_short_probe=True)
            except ValueError as error:checks.append({'case':label,'failure':str(error)})
            else:raise AssertionError('Inconsistent authored definition accepted: '+label)
    assert calls=={'construct':0,'step':0,'collision_query':0}
    assert digest(args.data)==original_data_sha256
    result={'status':'EMBEDDED_NATIVE_ASSET_CAUSAL_DATA_DEFINITION_CPU_VERIFIED','checks':checks,
        'physical_substeps':metadata['teacher_substeps'],'eligible_normal_course_length':metadata['eligible_normal_course_length'],
        'full_solver_and_collision_query_calls':calls,'reconstructed_node_count':scene.n,'data_sha256':digest(args.data),
        'new_optimizer_updates':0,'new_training_admissions':0,'script_sha256':digest(Path(__file__)),
        'module_sha256':{name:digest(ROOT/'src/wp_vbd'/name) for name in ('elastic_rod_data.py','native_asset_training_definition.py','native_assets.py')},
        'scope':'Actual embedded authored data and mutated-input refusals. No neural prediction, normal training admission, GPU/Adam proof, complete source convergence, physical quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

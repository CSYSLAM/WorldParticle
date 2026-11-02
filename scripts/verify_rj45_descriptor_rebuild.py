"""Rebuild CPU asset descriptors while forbidding SDF use and integration.

The resulting model is only a static descriptor audit. It must never supply
collision witnesses, inference or a teacher simulation without real SDFs.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import arrays
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rod_contact_data import SOURCE_FIELDS,FINITE_SOURCE_FIELDS
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    manifest=json.loads((args.trace/'manifest.json').read_text())
    assert manifest['id']=='contacts.example_contacts_rj45_plug'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()==manifest['source_sha']
    static=args.trace/manifest['static']['path'];assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static,allow_pickle=False) as archive:
        recorded={key.removeprefix('solver0__model__'):archive[key].copy() for key in archive.files if key.startswith('solver0__model__')}
    calls={'full_vbd_construct':0,'full_vbd_step':0,'collision':0,'suppressed_sdf_build':0};requests=[]
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden_construct(*unused,**kwargs):calls['full_vbd_construct']+=1;raise AssertionError('No VBD constructor in descriptor audit')
    def forbidden_step(*unused,**kwargs):calls['full_vbd_step']+=1;raise AssertionError('No VBD step in descriptor audit')
    def forbidden_collision(*unused,**kwargs):calls['collision']+=1;raise AssertionError('SDF-free descriptors must not collide')
    def suppress_sdf(mesh,*values,**options):
        calls['suppressed_sdf_build']+=1
        requests.append({'arguments':list(values),'options':options,
            'vertices_sha256':hashlib.sha256(np.ascontiguousarray(mesh.vertices).tobytes()).hexdigest(),
            'indices_sha256':hashlib.sha256(np.ascontiguousarray(mesh.indices).tobytes()).hexdigest()})
    newton.solvers.SolverVBD.__init__=forbidden_construct;newton.solvers.SolverVBD.step=forbidden_step
    newton.CollisionPipeline.collide=forbidden_collision;newton.Mesh.build_sdf=suppress_sdf
    example,solvers,_=make_example(manifest['id'],reference=False,preserve_defaults=True)
    model=example.model;actual=arrays(model)
    mass_fields={'body_mass','body_inv_mass','body_com','body_inertia','body_inv_inertia'}
    # Mesh inertia construction uses parallel float32 reductions. Restore the
    # recorded physical inputs only after checking each body's rounding bound;
    # this is explicit reference parameter input, never geometry replacement.
    restored={}
    for key in mass_fields:
        a=actual[key].astype(np.float64);b=recorded[key].astype(np.float64)
        difference=np.abs(a-b).reshape(model.body_count,-1).max(-1)
        scale=np.abs(b).reshape(model.body_count,-1).max(-1)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.all(difference<=1e-5*scale),(key,difference,scale)
        if difference.any():restored[key]={'maximum_absolute_difference':float(difference.max()),'maximum_relative_per_body_difference':float(np.max(np.divide(difference,scale,out=np.zeros_like(scale),where=scale>0)))}
        getattr(model,key).assign(recorded[key])
    actual=arrays(model);mismatches=[]
    for key,value in recorded.items():
        if key=='bvh_shape_enabled':
            count=model.bvh_shape_count_enabled
            assert len(np.unique(value[:count]))==count
            np.testing.assert_array_equal(np.sort(value[:count]),np.sort(actual[key][:count]))
            continue
        if key not in actual or not np.array_equal(value,actual[key]):
            mismatches.append({'field':key,'present':key in actual,
                'maximum_difference':float(np.max(np.abs(value.astype(np.float64)-actual[key].astype(np.float64)))) if key in actual and value.shape==actual[key].shape and value.size else None})
    assert not mismatches,mismatches
    assert len(solvers)==1 and solvers[0][1]==manifest['solvers'][0]['configuration']
    scene=export_model(model,solvers[0][1],manifest['id'],newton,example.sim_dt,'cpu',sdf_mesh_contacts=True,massless_prescribed=True)
    assert calls=={'full_vbd_construct':0,'full_vbd_step':0,'collision':0,'suppressed_sdf_build':3}
    fingerprints=[]
    for shape in scene.metadata['mesh_shape_ids']:
        mesh=model.shape_source[shape]
        fingerprints.append({'shape':shape,'vertices_shape':list(mesh.vertices.shape),'indices_shape':list(mesh.indices.shape),
            'vertices_sha256':hashlib.sha256(np.ascontiguousarray(mesh.vertices).tobytes()).hexdigest(),
            'indices_sha256':hashlib.sha256(np.ascontiguousarray(mesh.indices).tobytes()).hexdigest()})
    result={'status':'RJ45_CPU_DESCRIPTORS_VERIFIED_WITH_EXPLICIT_REFERENCE_MASS_INPUTS_NO_SDF_USE',
        'recorded_numeric_static_fields_compared':len(recorded),'physical_static_fields_bitexact_after_explicit_reference_mass_input':True,
        'reference_mass_inputs_restored_with_per_body_relative_bound':1e-5,'mass_reduction_roundoff':restored,
        'bvh_enabled_shape_membership_exact_order_ignored':True,
        'body_count':model.body_count,'rod_count':len(scene.rod.joints),'finite_joint_count':len(scene.joint_spec.owners),
        'prescribed_body_ids':scene.prescribed_ids.tolist(),'calls':calls,'sdf_build_requests':requests,
        'mesh_geometry_fingerprints':fingerprints,'filter_pairs_sha256':hashlib.sha256(np.ascontiguousarray(model.shape_collision_filter_pairs.pairs_array()).tobytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),static,Path(newton.examples.get_asset('rj45_plug.usd'))]},
        'scope':'Static descriptors only. Five recorded physical mass/COM/inertia inputs restored after per-body rounding checks; BVH shape membership checked without atomic ordering or unused suffix. Three SDF builds explicitly suppressed and all collision/integration forbidden. Not an inference/teacher geometry oracle; actual SDF-backed queries mandatory in GPU loading.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

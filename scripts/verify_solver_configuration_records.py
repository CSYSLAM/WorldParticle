"""Verify typed collision schedules against the legacy tape description."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example,solver_configuration_record
    from wp_vbd.self_contact_scene import export_model,authored_full_surface
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    path=ROOT/'.local/cloth_rollers_v74/original_reference_cuda/cloth.example_cloth_rollers/manifest.json'
    manifest=json.loads(path.read_text())
    example,configurations,_=make_example(manifest['id'],reference=False,preserve_defaults=True)
    raw=configurations[0][1]
    recorded=manifest['solvers'][0]['configuration']
    descriptions=solver_configuration_record(raw)
    assert raw!=recorded and descriptions==recorded
    assert json.loads(json.dumps(descriptions))==recorded
    schedules={key:raw[key] for key in ('collision_frequency','collision_frequency_type')}
    assert all(isinstance(value,dict) for value in schedules.values())
    assert {key:repr(value) for key,value in schedules.items()}=={key:recorded[key] for key in schedules}
    scene=export_model(example.model,raw,manifest['id'],newton,example.sim_dt,
                       motion_budget=.04,full_surface=authored_full_surface(example))
    assert scene.metadata['solver_configuration']==recorded
    json.dumps(scene.metadata)
    assert all(raw[key] is value for key,value in schedules.items())
    negative=[]
    for key,changed in (('iterations',raw['iterations']+1),('particle_self_contact_margin',raw['particle_self_contact_margin']*2),
                        ('collision_frequency',{slot:int(value)+1 for slot,value in schedules['collision_frequency'].items()}),
                        ('collision_frequency_type',None)):
        assert solver_configuration_record({**raw,key:changed})!=recorded,key
        negative.append(key)
    plain={key:value for key,value in raw.items() if key not in schedules}
    assert solver_configuration_record(plain)==plain
    result={'status':'LEGACY_TYPED_COLLISION_SCHEDULE_RECORD_VERIFIED','demo':manifest['id'],'device':'cpu',
            'typed_schedule_keys':list(schedules),'original_typed_solver_kwargs_unchanged':True,
            'serialized_configuration_exactly_matches_original_cuda_tape':True,
            'scene_metadata_json_roundtrip_verified':True,'plain_configuration_unchanged':True,
            'physical_and_schedule_changes_still_rejected':negative,'source_manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                                     ('src/wp_vbd/official.py','src/wp_vbd/self_contact_scene.py','scripts/prepare_self_contact_tape.py')},
            'scope':'Metadata representation equality only. No collision schedule is evaluated from strings or passed back as constructor kwargs. Full trace continuity, original final checks and model training remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

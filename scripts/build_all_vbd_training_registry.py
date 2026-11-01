"""Keep every VBD demo in a dependency queue, separate from optimizer counts."""
import ast
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEWTON = Path('/home/oem/code/engine/newton')


def enum_names(path, name):
    node = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == name)
    return {ast.literal_eval(row.value): row.targets[0].id for row in node.body
            if isinstance(row, ast.Assign) and isinstance(row.value, ast.Constant) and isinstance(row.value.value, int)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage-report',type=Path,default=ROOT/'reports/shared_vector_v19/training_coverage.json')
    args=parser.parse_args()
    joint_names = enum_names(NEWTON/'newton/_src/sim/enums.py','JointType')
    shape_names = enum_names(NEWTON/'newton/_src/geometry/types.py','GeoType')
    inventory=json.loads((ROOT/'reports/official_demos/coverage.json').read_text())
    previous=json.loads(args.coverage_report.read_text())
    sampled={row['id']:row['actual_sampled_training_updates'] for row in previous['examples']}
    rows=[]
    for example in inventory['examples']:
        identifier=example['id'];directory=ROOT/'.local/official_substeps_v1'/identifier
        manifest=json.loads((directory/'manifest.json').read_text());static=directory/manifest['static']['path']
        assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
        slots=[];requirements=set();wave=0
        with np.load(static,allow_pickle=False) as archive:
            for solver in manifest['solvers']:
                prefix=f"solver{solver['slot']}__model__";configuration=solver['configuration']
                tags=Counter(joint_names.get(int(value),str(value)) for value in archive.get(prefix+'joint_type',[]))
                shapes=Counter(shape_names.get(int(value),str(value)) for value in archive.get(prefix+'shape_type',[]))
                particles=solver['particle_count'];bodies=solver['body_count']
                if particles:requirements.add('particle_materials')
                if bodies:requirements.add('rigid_inertia')
                if tags.get('ROD'):requirements.add('rod_compliant_history')
                if set(tags)-{'FREE','ROD'}:requirements.add('joint_alm_drives_limits_mimic')
                if configuration['particle_enable_self_contact']:requirements.add('self_contact_vf_ee_motion_guard')
                if configuration['rigid_contact_history']:requirements.add('matched_contact_history')
                if configuration['integrate_with_external_rigid_solver']:requirements.add('external_solver_exchange')
                counts={name:int(archive.get(prefix+name,np.asarray(0))) for name in ('spring_count','tendon_count','attachment_particle_body_count')}
                if counts['spring_count']:requirements.add('spring_relations')
                if counts['tendon_count']:requirements.add('tendon_relations')
                if counts['attachment_particle_body_count']:requirements.add('particle_body_attachments')
                slots.append({'slot':solver['slot'],'particles':particles,'bodies':bodies,'joint_types':dict(tags),'shape_types':dict(shapes),'additional_relation_counts':counts,'original_iterations':configuration['iterations'],'external_rigid_solver':configuration['integrate_with_external_rigid_solver'],'self_contact':configuration['particle_enable_self_contact']})
        # Existing source audit includes active collision and multi-solver paths
        # that cannot be inferred from counts or shape presence alone.
        for missing in example['missing_operators']:
            if 'rigid_contacts' in missing:requirements.add('rigid_and_particle_shape_contact')
            if 'coupling' in missing or 'coupled_solver' in missing:requirements.add('external_solver_exchange')
            if 'Dahl' in missing:requirements.add('dahl_material_history')
        if 'self_contact_vf_ee_motion_guard' in requirements:wave=max(wave,3)
        if requirements&{'joint_alm_drives_limits_mimic','rigid_and_particle_shape_contact','spring_relations','tendon_relations'}:wave=max(wave,1)
        if 'matched_contact_history' in requirements:wave=max(wave,2)
        if 'external_solver_exchange' in requirements:wave=4
        rows.append({'id':identifier,'target_training':True,'integration_wave':wave,'required_capabilities':sorted(requirements),'solver_slots':slots,'raw_trace_calls':manifest['physical_vbd_calls'],'raw_trace_feature_set':manifest['trace_feature_set'],'source_sha':manifest['source_sha'],'static_sha256':manifest['static']['sha256'],'raw_trace_training_admission':False,'active_checkpoint_optimizer_samples':sampled[identifier],'current_training_status':'SAMPLED_BY_ACTIVE_ARCHITECTURE' if sampled[identifier] else 'PENDING_QUALIFIED_INTEGRATION','next_gate':'full_duration_quality_geometry_and_performance' if sampled[identifier] else 'same_h_reference_and_shared_network_training' if wave==0 else ['','dynamic_contact_and_joint_alm','contact_identity_and_history','self_contact_candidates_and_motion_path','external_solver_state_control_reaction_exchange'][wave]})
    assert len(rows)==51 and all(row['target_training'] for row in rows)
    result={'status':'ALL_VBD_DEMOS_REGISTERED_FOR_INTEGRATION','candidate_count':len(rows),'target_training_count':51,'active_architecture':previous['training_architecture'],'actual_active_trained_demo_count':sum(row['active_checkpoint_optimizer_samples']>0 for row in rows),'sample_count_scope':previous.get('optimizer_count_scope','Legacy run totals'),'wave_counts':dict(sorted(Counter(row['integration_wave'] for row in rows).items())),'architecture_requirement':'One typed/conditioned hierarchical backbone and full-resolution hyperedge bypass; physics/history/geometry admission is a separate gate, never a per-demo weight file.','scope':'A complete integration queue, not a training manifest. No raw authored-budget trace is promoted to converged supervision. Multiple solver slots keep separate state owners and explicit exchange; only VBD-owned dynamics is replaced.','examples':rows}
    directory=ROOT/'reports/all_vbd_integration_v20';directory.mkdir(parents=True,exist_ok=True)
    (directory/'registry.json').write_text(json.dumps(result,indent=2)+'\n')
    with (directory/'registry.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=['id','target_training','integration_wave','required_capabilities','raw_trace_calls','active_checkpoint_optimizer_samples','current_training_status','next_gate'],lineterminator='\n');writer.writeheader()
        for row in rows:writer.writerow({key:';'.join(row[key]) if isinstance(row[key],list) else row[key] for key in writer.fieldnames})
    print(json.dumps({key:value for key,value in result.items() if key!='examples'},indent=2))


if __name__=='__main__':main()

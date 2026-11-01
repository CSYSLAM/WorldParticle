"""Qualify complete fresh-contact rod references with causal new-model states."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--expected-frames', type=int, default=360); args = parser.parse_args()
    if args.expected_frames <= 0: parser.error('--expected-frames must be positive')
    if args.output.exists() or args.report.exists(): raise FileExistsError('Preserve data qualifications')
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_data import SOURCE_FIELDS
    from wp_vbd.rod_contact_system import strain
    from wp_vbd.joint_history import rod_strain_increment
    from wp_vbd.data import State
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    manifest_path = args.tape/'manifest.json'; manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY' and manifest['vbd_instances'] == 1
    assert manifest['source_sha'] == '25298aea1691e060c86f95e8d2b773c898c006d3'
    example, solvers, _ = make_example(manifest['id'], reference=False, preserve_defaults=True)
    configuration = solvers[0][1]; assert configuration == manifest['solvers'][0]['configuration']
    model = example.model; n = model.body_count; dt = example.sim_dt
    scene = export_model(model, configuration, manifest['id'], newton, dt, 'cpu')
    fixed = np.flatnonzero(~scene.movable[:-1].numpy())
    fixed_pose = model.body_q.numpy()[fixed].copy()
    assert not bool(scene.rod.rod_dahl_eps.any()), 'Nonzero Dahl requires explicit physical-memory import'
    static_path = args.tape/manifest['static']['path']
    assert hashlib.sha256(static_path.read_bytes()).hexdigest() == manifest['static']['sha256']
    with np.load(static_path, allow_pickle=False) as archive:
        source = {key.removeprefix('solver0__model__'):archive[key].copy() for key in archive.files if key.startswith('solver0__model__')}
    ids = scene.rod.source_joint_ids.numpy()
    def convert(pose, velocity):
        q = pose[:, 3:].astype(np.float64); q /= np.linalg.norm(q, axis=-1, keepdims=True)
        com = scene.body_com[:-1].numpy()
        x = pose[:, :3]+com+2*np.cross(q[:, :3], np.cross(q[:, :3], com)+q[:, 3:]*com)
        return {'x':np.concatenate((x,np.zeros((1,3)))), 'q':np.concatenate((q,np.asarray([[0.,0.,0.,1.]]))),
                'v':np.concatenate((velocity[:, :3].astype(np.float64),np.zeros((1,3)))),
                'omega':np.concatenate((velocity[:, 3:].astype(np.float64),np.zeros((1,3))))}
    def dual(data, prefix): return np.concatenate((data[prefix+'__joint_lambda_lin'][ids],data[prefix+'__joint_lambda_ang'][ids]),-1).astype(np.float64)
    states = []; duals = []; forces = []; torques = []; previous = None; calls = 0; candidates = []
    for data, timing in read_tape(args.tape):
        assert timing['sequence'] == calls and timing['solver_slot'] == 0 and timing['dt'] == dt
        assert bool(data['aux_before___update_rigid_history']), 'Retained collision history is a separate contract'
        incoming = (data['input__body_q'],data['input__body_qd']); output = (data['output__body_q'],data['output__body_qd'])
        assert all(np.isfinite(value).all() for value in (*incoming,*output))
        for pose, velocity in (incoming, output):
            assert np.array_equal(pose[fixed], fixed_pose), 'Moving prescribed bodies need their explicit causal input preparation'
            assert not velocity[fixed].any(), 'Stationary prescribed bodies must have zero velocity'
        if previous is None: states.append(convert(*incoming));duals.append(dual(data,'aux_before'))
        else:
            assert all(np.array_equal(a,b) for a,b in zip(previous,incoming))
            assert np.array_equal(duals[-1],dual(data,'aux_before'))
        assert not data['control__joint_f'].any()
        for name in ('joint_target_q','joint_target_qd'): assert np.array_equal(data['control__'+name],source[name])
        for name,value in data.items():
            if not name.startswith('model_input__'):continue
            key=name.removeprefix('model_input__')
            if key in source: assert np.array_equal(value,source[key]), 'Unrepresented mutable input: '+key
        wrench=data['input__body_f'].astype(np.float64)
        forces.append(np.concatenate((wrench[:,:3],np.zeros((1,3)))))
        torques.append(np.concatenate((wrench[:,3:],np.zeros((1,3)))))
        candidates.append(int(data['contacts_before__rigid_contact_count'][0]))
        states.append(convert(*output));duals.append(dual(data,'aux_after'));previous=output;calls+=1
    assert calls == manifest['physical_vbd_calls'] == args.expected_frames*example.sim_substeps
    example.state_0.body_q.assign(previous[0]);example.state_0.body_qd.assign(previous[1]);example.sim_time=calls*dt;example.test_final()
    values={key:np.stack([state[key] for state in states]) for key in states[0]}
    with torch.no_grad():
        c=strain(scene,State(*(torch.as_tensor(values[key]) for key in ('x','q','v','omega'))))[...,3:]
        increment=torch.cat((torch.zeros_like(c[:1]),rod_strain_increment(c[1:],c[:-1])),0)
    # No-Dahl causal memory follows THIS model's commit semantics. Numeric
    # duals are imported from the source's already accepted past, never from
    # the future target. Do not reuse VBD's private previous-pose buffer.
    kappa=c.numpy().copy();kappa[0]=0.
    values.update(history__rod_dual=np.asarray(duals),history__rod_kappa=kappa,
                  history__rod_increment=increment.numpy(),history__rod_stress=np.zeros_like(kappa),
                  history__rod_previous_x=values['x'].copy(),history__rod_previous_q=values['q'].copy(),
                  history__rod_initialized=np.arange(calls+1)>0,input_force=np.asarray(forces),input_torque=np.asarray(torques),
                  source_rigid_contact_candidate_count=np.asarray(candidates,np.int64))
    metadata={**scene.metadata,'teacher_frames':args.expected_frames,'teacher_substeps':calls,'teacher_iterations':configuration['iterations'],
              'reference_final_check':'PASS','newton_sha':manifest['source_sha'],'zero_Dahl_unprescribed_training_schema':not len(fixed),
              'zero_Dahl_stationary_training_schema':True,'stationary_body_indices':fixed.tolist(),
              'source_trace_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'history_provenance':'COM previous pose is last accepted native output; zero-Dahl kappa/increment derived causally from accepted current/past poses. Numeric duals are the source accepted past auxiliary state, not future labels.',
              'teacher_target':'Original five-iteration authored source; no converged-teacher or private-pose-history equivalence claim.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**{key:value.numpy() for key,value in scene.values.items()},
                        **{'rod__'+key:value.numpy() for key,value in vars(scene.rod).items()},
                        **{'source__'+key:source[key] for key in SOURCE_FIELDS if key in source},
                        **values,metadata=np.asarray(json.dumps(metadata)))
    report={'status':'ROD_CONTACT_TEACHER_DATA_QUALIFIED','demo':manifest['id'],'path':str(args.output),
            'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),'teacher_frames':args.expected_frames,'teacher_substeps':calls,
            'body_count':n,'rod_count':len(ids),'original_source_final_check':'PASS',
            'native_state_and_past_dual_continuity_exact':True,'chunk_hashes_verified':True,
            'stationary_body_indices':fixed.tolist(),'stationary_prescribed_pose_and_zero_velocity_exact':True,
            'source_contact_candidates_not_loads':sum(candidates),'causal_history_provenance':metadata['history_provenance'],
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Complete source qualification for zero-Dahl, stationary or unprescribed, fresh-contact rods only. Actual queried losses, selected optimization and native model task behavior are independent gates.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__ == '__main__':main()

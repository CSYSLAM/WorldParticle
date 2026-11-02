"""Check authored RJ45 controller pose phases on an existing raw source trace."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NEWTON = Path('/home/oem/code/engine/newton')
sys.path[:0] = [str(ROOT/'src'), str(NEWTON)]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import warp as wp
    import newton
    import newton.examples
    from pxr import Usd
    from wp_vbd.reference_tape import read_tape
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device('cpu')
    manifest = json.loads((args.trace/'manifest.json').read_text())
    assert manifest['id'] == 'contacts.example_contacts_rj45_plug'
    assert manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=NEWTON, text=True).strip() == manifest['source_sha']
    assert len(manifest['solvers']) == 1 and not manifest['solvers'][0]['configuration']['integrate_with_external_rigid_solver']
    static_path = args.trace/manifest['static']['path'];assert sha(static_path) == manifest['static']['sha256']
    with np.load(static_path, allow_pickle=False) as stored:
        fields = {key.removeprefix('solver0__model__'): stored[key].copy()
                  for key in stored.files if key.startswith('solver0__model__')}
    source = importlib.import_module('newton.examples.'+manifest['id'])
    counts = {'vbd_construct': 0, 'vbd_step': 0, 'sdf_build': 0, 'model_finalize': 0}
    def forbid(name):
        def reject(*unused, **kwargs):
            counts[name] += 1
            raise AssertionError('No dynamics, SDF build or model construction in pose-phase audit: '+name)
        return reject
    newton.solvers.SolverVBD.__init__ = forbid('vbd_construct')
    newton.solvers.SolverVBD.step = forbid('vbd_step')
    newton.Mesh.build_sdf = forbid('sdf_build')
    newton.ModelBuilder.finalize = forbid('model_finalize')
    asset_path = Path(newton.examples.get_asset('rj45_plug.usd'))
    stage = Usd.Stage.Open(str(asset_path))
    points = source._load_cable_centerline(stage)
    rod = newton.Rod(points, radius=source.CABLE_RADIUS)
    n = len(fields['body_q']);rod_ids = np.arange(2, n, dtype=np.int32)
    assert n == 2+len(points)-1
    k = source.CABLE_KINEMATIC_COUNT
    anchors = rod_ids[:k]
    align = rod_ids[max(k-1, 0):-1];next_ids = rod_ids[max(k-1, 0)+1:]
    align_offsets = tuple(wp.vec3(0., 0., -.5*float(wp.length(points[i+2]-points[i+1])))
                          for i in range(max(k-1, 0), len(rod_ids)-1))
    plug_pos = wp.vec3(*fields['body_q'][0, :3])
    anchor_offsets = tuple(.5*(points[i]+points[i+1])-plug_pos for i in range(k))
    anchor_rotations = tuple(wp.quat(*(float(v) for v in frame)) for frame in rod.quaternions[:k])
    pose = wp.empty(n, dtype=wp.transform, device='cpu')
    velocity = wp.empty(n, dtype=wp.spatial_vector, device='cpu')
    aid = wp.array(align, dtype=int, device='cpu');nxt = wp.array(next_ids, dtype=int, device='cpu')
    off = wp.array(align_offsets, dtype=wp.vec3, device='cpu')
    anchors_wp = wp.array(anchors, dtype=int, device='cpu')
    anchor_offset_wp = wp.array(anchor_offsets, dtype=wp.vec3, device='cpu')
    anchor_rotation_wp = wp.array(anchor_rotations, dtype=wp.quat, device='cpu')
    def angle(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        a, b = a/np.linalg.norm(a, axis=-1, keepdims=True), b/np.linalg.norm(b, axis=-1, keepdims=True)
        return 4*np.arctan2(np.minimum(np.linalg.norm(a-b, axis=-1), np.linalg.norm(a+b, axis=-1)),
                            np.maximum(np.linalg.norm(a-b, axis=-1), np.linalg.norm(a+b, axis=-1)))
    previous = None;transitions = 0;edited = 0;maximum_edit = 0.;maximum_q_error = 0.;maximum_x_error = 0.
    state_history_bitexact = True;velocity_bitexact = True;positions_bitexact = True
    examples = [];sequence = 0
    mobile = fields['body_inv_mass'] > 0
    for current, metadata in read_tape(args.trace):
        assert metadata['sequence'] == sequence and metadata['solver_slot'] == 0
        assert np.array_equal(current['output__body_q'], current['aux_after__body_q_prev'])
        if previous is not None:
            old = previous['output__body_q'];new = current['input__body_q']
            state_history_bitexact &= np.array_equal(current['aux_before__body_q_prev'], old)
            positions_bitexact &= np.array_equal(new[mobile, :3], old[mobile, :3])
            travel = angle(old[mobile, 3:], new[mobile, 3:])
            changed = bool(np.any(travel > 1e-6));edited += changed
            maximum_edit = max(maximum_edit, float(travel.max(initial=0.)))
            pose.assign(old);velocity.assign(previous['output__body_qd'])
            wp.launch(source._align_cable_orientations, len(align), inputs=[pose, aid, nxt, off], device='cpu')
            wp.launch(source._sync_cable_anchors, k,
                      inputs=[pose, velocity, 0, anchors_wp, anchor_offset_wp, anchor_rotation_wp], device='cpu')
            predicted = pose.numpy()
            q_error = float(angle(predicted[:, 3:], new[:, 3:]).max(initial=0.))
            x_error = float(np.linalg.norm(predicted[:, :3]-new[:, :3], axis=-1).max(initial=0.))
            velocity_bitexact &= np.array_equal(velocity.numpy(), current['input__body_qd'])
            maximum_q_error = max(maximum_q_error, q_error);maximum_x_error = max(maximum_x_error, x_error)
            if len(examples) < 5 and changed:
                examples.append({'next_sequence': sequence, 'maximum_dynamic_pose_edit_radians': float(travel.max()),
                                 'cpu_source_controller_q_error_radians': q_error, 'cpu_source_controller_x_error_m': x_error})
            transitions += 1
        previous = current;sequence += 1
    assert sequence == manifest['physical_vbd_calls'] and transitions == sequence-1
    assert all(value == 0 for value in counts.values())
    types, shape_types = fields['joint_type'], fields['shape_type']
    result = {'status': 'RJ45_RECORDED_CONTROLLER_POSE_PHASE_AUDIT_COMPLETE', 'device': 'cpu',
              'source_commit': manifest['source_sha'], 'source_file_sha256': sha(source.__file__),
              'manifest_sha256': sha(args.trace/'manifest.json'), 'static_sha256': manifest['static']['sha256'],
              'asset_sha256': sha(asset_path), 'calls': sequence, 'transitions': transitions,
              'body_count': n, 'rod_joints': int((types == int(newton.JointType.ROD)).sum()),
              'finite_joints': int(((types != int(newton.JointType.ROD))&(types != int(newton.JointType.FREE))).sum()),
              'mesh_shapes': int((shape_types == int(newton.GeoType.MESH)).sum()),
              'prescribed_massless_body_ids': np.where(~mobile)[0].tolist(),
              'dynamic_pose_edited_transitions': edited, 'maximum_dynamic_external_pose_edit_radians': maximum_edit,
              'next_solver_previous_pose_matches_unaligned_previous_output_bitexact': state_history_bitexact,
              'dynamic_body_origins_unchanged_by_controller_bitexact': positions_bitexact,
              'controller_velocity_phase_matches_next_input_bitexact': velocity_bitexact,
              'source_cpu_controller_maximum_q_error_radians': maximum_q_error,
              'source_cpu_controller_maximum_x_error_m': maximum_x_error,
              'source_cpu_controller_matches_recorded_phase_with_float32_tolerance': maximum_q_error <= 5e-5 and maximum_x_error <= 1e-7,
              'examples': examples, 'forbidden_calls': counts,
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'scope': 'Existing720-call raw trace and the actual source CPU controller kernels only. '
                       'Previous accepted physical history remains unaligned while caller pose inputs are edited. '
                       'No model/SDF reconstruction, collision completeness, qualified teacher, neural prediction, '
                       'training or GPU admission. CPU/recorded-controller comparison uses the stated float32 tolerance.',
              'script_sha256': sha(__file__)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':main()

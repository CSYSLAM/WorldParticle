"""Check complete recorded gripper tasks and controls without running VBD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, default=ROOT/'.local/contact_ports_v37/reference_cpu')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    rows = []
    for name in ('vbd.example_vbd_gripper_soft_triangle', 'vbd.example_vbd_gripper_soft_grid'):
        tape = args.reference_root/name
        manifest_path = tape/'manifest.json'; manifest = json.loads(manifest_path.read_text())
        assert manifest['id'] == name and manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY'
        assert manifest['source_sha'] == '25298aea1691e060c86f95e8d2b773c898c006d3'
        assert manifest['environment']['device'] == 'cpu' and manifest['vbd_instances'] == 1
        example, configurations, _ = make_example(name, reference=False, preserve_defaults=True)
        assert manifest['frames_completed'] == example.params['num_frames'] == 360
        assert configurations[0][1] == manifest['solvers'][0]['configuration']
        static_path = tape/manifest['static']['path']
        assert hashlib.sha256(static_path.read_bytes()).hexdigest() == manifest['static']['sha256']
        fields = ('particle_q', 'particle_qd', 'body_q', 'body_qd')
        previous = None; prior_target = None; controls_changed = 0; count = 0; kinds = {1: 0, 2: 0, 3: 0}
        initial_height = None; final = None
        for data, timing in read_tape(tape):
            assert timing['solver_slot'] == 0 and timing['sequence'] == count and timing['dt'] == example.sim_dt
            inputs = [data['input__'+key] for key in fields]
            outputs = [data['output__'+key] for key in fields]
            assert all(np.isfinite(value).all() for value in (*inputs, *outputs))
            if previous is not None:
                assert all(np.array_equal(a, b) for a, b in zip(previous, inputs)), 'Unexpected native input state mutation'
            else: initial_height = float(inputs[0][:, 2].mean())
            target = data['control__joint_target_q']
            if prior_target is not None and not np.array_equal(target, prior_target): controls_changed += 1
            prior_target = target.copy()
            contacts = int(data['contacts_before__soft_contact_count'][0])
            corners = data['contacts_before__soft_contact_indices'][:contacts]
            sizes = (corners >= 0).sum(-1)
            for kind in kinds: kinds[kind] += int((sizes == kind).sum())
            previous = outputs; final = outputs; count += 1
        assert count == manifest['physical_vbd_calls'] == 360*example.sim_substeps == 7200
        assert controls_changed > 0 and kinds[3 if name.endswith('triangle') else 2] > 0
        for key, value in zip(fields, final): getattr(example.state_0, key).assign(value)
        example.sim_time = count*example.sim_dt
        failure = None
        try: example.test_final()
        except Exception as error: failure = str(error)
        rows.append({'demo': name, 'teacher_device': 'cpu', 'frames': 360, 'offline_vbd_calls': count,
                     'physical_seconds': count*example.sim_dt, 'original_test_final': 'PASS' if failure is None else 'FAIL',
                     'failure': failure, 'initial_mean_particle_height_m': initial_height,
                     'final_mean_particle_height_m': float(final[0][:, 2].mean()),
                     'native_target_changes': controls_changed, 'recorded_soft_feature_occurrences': kinds,
                     'chunk_hashes_verified': True, 'native_state_continuity_exact': True,
                     'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()})
    passed = all(row['original_test_final'] == 'PASS' for row in rows)
    result = {'status': 'FULL_REFERENCE_GRIPPER_TASKS_PASS' if passed else 'REFERENCE_TASK_REVIEW_REQUIRED',
              'results': rows, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'full_vbd_calls_during_review': 0, 'scope': 'Complete authored CPU teacher tasks only; geometry, history and force-law integration still precede selected shared-model training. No gripper model inference or realtime claim.',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

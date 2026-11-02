"""Verify exact constant-time host storage, including complete archived fields."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import torch
    from wp_vbd.reference_storage import temporal_tensor, storage_summary
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1)

    def exact(value, tensor):
        assert value.shape == tuple(tensor.shape) and value.dtype == tensor.numpy().dtype
        left, right = hashlib.sha256(), hashlib.sha256()
        count = max(1, 8*1024**2//max(value[:1].nbytes, 1))
        for start in range(0, len(value), count):
            a = np.ascontiguousarray(value[start:start+count]).view(np.uint8)
            b = np.ascontiguousarray(tensor[start:start+count].numpy()).view(np.uint8)
            assert np.array_equal(a, b)
            left.update(memoryview(a))
            right.update(memoryview(b))
        assert left.digest() == right.digest()
        return left.hexdigest()

    inputs = []
    for dtype in (np.float64, np.float32, np.int64, np.bool_):
        first = np.arange(12).astype(dtype).reshape(4, 3)
        inputs.append(('constant_'+np.dtype(dtype).name, np.broadcast_to(first, (257, 4, 3)).copy(), True))
    value = np.zeros((257, 4, 3), dtype=np.float64)
    value[-1, -1, -1] = np.nextafter(0., 1.)
    inputs.append(('late_subnormal_change', value, False))
    value = np.zeros((257, 4, 3), dtype=np.float64)
    value[197, 3, 2] = -0.
    inputs.append(('signed_zero_change', value, False))
    value = np.broadcast_to(np.arange(12.).reshape(4, 3), (37, 4, 3)).copy()
    inputs.append(('fortran_storage', np.asfortranarray(value), True))
    inputs.extend([('empty_features', np.empty((257, 0, 6)), True),
                   ('single_frame', np.ones((1, 4, 3)), False),
                   ('no_frames', np.empty((0, 4, 3)), False)])
    cases = []
    for label, value, expected_shared in inputs:
        packed, evidence = temporal_tensor(value, compact_constants=True, scan_chunk_bytes=79)
        assert (evidence['representation'] == 'constant_time_axis') == expected_shared
        digest = exact(value, packed)
        dense, unused = temporal_tensor(value, compact_constants=False)
        assert exact(value, dense) == digest
        if expected_shared:
            assert packed.untyped_storage().nbytes() == value[:1].nbytes
        cases.append({'case': label, **evidence, 'all_logical_bytes_equal_dense': True})
    try:
        temporal_tensor(np.ones((3, 2)), 'cuda:0', compact_constants=True)
    except ValueError as error:
        assert 'host-trajectory' in str(error)
    else:
        raise AssertionError('Host storage policy must reject a device reference before CUDA allocation')
    # Exercise normal causal-window slicing and independent working copies.
    state_names = ('x', 'q', 'v', 'omega')
    arrays = {name: np.ones((9, 4, 4 if name == 'q' else 3)) for name in state_names}
    arrays.update(input_force=np.zeros((8, 4, 3)), history__pin_initialized=np.ones(9, dtype=np.bool_))
    states = {key: temporal_tensor(value, compact_constants=True)[0] for key, value in arrays.items()}
    for start in (0, 3, 6):
        window = transfer_window(states, start, 2, 'cpu')
        for key, value in window.items():
            exact(arrays[key][start:start+3], value)
        working = window['x'].clone()
        working.add_(3)
        assert exact(arrays['x'], states['x'])

    archive_result = None
    if args.data:
        names = ('x', 'q', 'v', 'omega', 'history__pin_x_prev', 'history__pin_initialized',
                 'history__joint_angle_prev', 'input_pin_x', 'input_joint_target',
                 'input_joint_target_rate', 'input_joint_effort', 'input_force', 'input_torque')
        with np.load(args.data, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata']))
            if metadata['reference_final_check'] != 'PASS':
                raise ValueError('A qualified complete source reference is required')
            if metadata.get('prescribed_pose_history'):
                names += ('history__prescribed_x_prev', 'history__prescribed_q_prev', 'history__prescribed_initialized',
                          'input_prescribed_x', 'input_prescribed_q', 'input_prescribed_v', 'input_prescribed_omega')
            states, fields, hashes = {}, {}, {}
            for name in names:
                value = archive[name]
                states[name], fields[name] = temporal_tensor(value, compact_constants=True)
                hashes[name] = exact(value, states[name])
                print(json.dumps({'field': name, **fields[name]}), flush=True)
            archive_result = {'demo': metadata['official_demo'], 'data_sha256': sha(args.data),
                              'storage': storage_summary(states, fields),
                              'every_frame_state_input_and_history_bytes_equal': True,
                              'complete_field_sha256': hashes}
    result = {'status': 'EXACT_CONSTANT_TIME_REFERENCE_STORAGE_CPU_PASS', 'cases': cases,
              'source': archive_result, 'host_policy_rejects_cuda_before_allocation': True,
              'causal_window_slices_and_working_state_copies_verified': True,
              'implementation_sha256': sha(ROOT/'src/wp_vbd/reference_storage.py'),
              'script_sha256': sha(Path(__file__)), 'new_optimizer_updates': 0,
              'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'scope': 'Read-only storage equivalence across complete time rows; signed zero, late changes, '
                       'empty features, dtypes and layouts remain exact. Full shared-network gradients, '
                       'dense-scene peak memory, GPU resources and training admission remain separate.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('cases', 'source')}, indent=2))


if __name__ == '__main__':
    main()

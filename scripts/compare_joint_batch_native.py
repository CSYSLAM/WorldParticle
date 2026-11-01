"""Compare recorded full native trajectories before and after batching."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    current = ROOT / 'reports/shared_joint_batch_v31'
    parent = ROOT / 'reports/shared_prescribed_v30'
    target = current / 'native_parent_equivalence.json'
    if target.exists(): raise FileExistsError(target)
    summary = json.loads((current / 'affected_native_summary.json').read_text())
    assert summary['status'] == 'ALL_AFFECTED_NATIVE_TASKS_PASS'
    rows = []
    for case in summary['cases']:
        name = case['name']; fields = []; exact = True
        paths = [directory / (name + '.npz') for directory in (parent, current)]
        with np.load(paths[0], allow_pickle=False) as before, np.load(paths[1], allow_pickle=False) as after:
            assert set(before.files) == set(after.files)
            for key in before.files:
                a, b = before[key], after[key]
                if a.dtype.kind not in 'biuf': continue
                assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                difference = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.
                bitexact = np.array_equal(a, b); exact &= bitexact
                if a.dtype.kind in 'biu': assert bitexact
                else: assert difference < 3e-6, (name, key, difference)
                fields.append({'name': key, 'shape': list(a.shape), 'bitexact': bitexact, 'maximum_absolute_difference': difference})
        rows.append({'native_task': name, 'physical_seconds': case['physical_seconds'], 'all_recorded_numeric_fields_bitexact': exact, 'fields': fields, 'trajectory_sha256': {'parent': hashlib.sha256(paths[0].read_bytes()).hexdigest(), 'batched': hashlib.sha256(paths[1].read_bytes()).hexdigest()}})
    result = {'status': 'ALL_RECORDED_NATIVE_TRAJECTORIES_EQUIVALENT', 'checkpoint_sha256': summary['checkpoint_sha256'], 'tasks': rows, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'offline_parent_trajectory_reads': len(rows), 'teacher_trajectory_reads_during_native_prediction': 0, 'scope': 'Full recorded native poses and available angle history at matched physical substeps. This tight numerical comparison audits an operator refactor; user task acceptance remains approximate physical behavior. Native archives do not contain all velocities or full restart state. CPU/CUDA fixed-snapshot tests separately cover velocities and complete history.'}
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'bitexact_tasks': sum(row['all_recorded_numeric_fields_bitexact'] for row in rows), 'tasks': len(rows), 'maximum_difference': max(field['maximum_absolute_difference'] for row in rows for field in row['fields'])}, indent=2))


if __name__ == '__main__':
    main()

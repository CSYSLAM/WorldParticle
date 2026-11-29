"""Validate causal own-history initialization for offline VBD recovery queries."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def load_initial_history(path, run, arrays, parent_weights):
    """Return past committed history, never a current/future teacher state.

    Physical state/rest/control equality is checked against the independently
    recorded source. This does not promise numerical-factor-cache resume.
    """
    path = Path(path)
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (data.get('schema') != 'own_input_native_label_prefix_v43'
            or data.get('training_prohibited') or not data.get('accepted_history_retained')):
        raise ValueError('Trainable autonomous prefixes with committed history are required')
    if run['mode'] != 'continuous_pure_vbd_continuation':
        raise ValueError('Own history is only valid for an exact-source Native continuation')
    original = json.loads((Path(run['source_motor_schedule']) / 'run.json').read_text())
    source = Path(data['run']).parent
    observed = json.loads((source / 'run.json').read_text())
    if (observed['status'] != 'COMPLETE' or observed['mode'] != 'shared_network_inference'
            or any(observed['forbidden_solver_calls'].values())
            or observed.get('teacher_trajectory_reads', 0)):
        raise ValueError('Independent complete own-source recording required')
    if (observed['checkpoint_sha256'] != data['parent_checkpoint_sha256']
            or original['checkpoint_sha256'] != data['parent_checkpoint_sha256']):
        raise ValueError('History and Native source used different networks')
    if observed['physical_parameters'] != run['physical_parameters']:
        raise ValueError('History and Native material/scene parameters differ')
    checkpoint = Path(data['parent_checkpoint'])
    if hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest() != data['parent_checkpoint_sha256']:
        raise ValueError('Own-history source checkpoint changed')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    for key, value in saved['model'].items():
        if key not in parent_weights or not torch.equal(value, parent_weights[key]):
            raise ValueError('Own-history parent tensor differs: ' + key)
    time = float(run['source_start_time_s'])
    selected = [s for s in data['samples']
                if abs(s['frame']['provenance']['time_end'] - time) < 1e-9]
    if len(selected) != 1:
        raise ValueError('Exactly one committed own-history endpoint must match the Native start')
    history = selected[0].get('observed_model_accepted_history')
    if not history or any(not isinstance(v, torch.Tensor) for v in history.values()):
        raise ValueError('Committed own history must contain only tensors')
    from wp_vbd.temporal_dynamics import KEYS
    if not KEYS <= history.keys():
        raise ValueError('Actual committed temporal memory is missing')
    with np.load(source / 'trajectory.npz') as tape:
        indices = np.flatnonzero(abs(tape['physical_time'] - time) < 1e-9)
        if len(indices) != 1:
            raise ValueError('Own source frame clock does not match the continuation')
        index = int(indices[0])
        for key in ('particle_position', 'particle_velocity', 'body_pose', 'body_velocity'):
            if not np.array_equal(arrays[key][0], tape[key][index]):
                raise ValueError('Own-history pose/velocity is not the exact Native initial state: ' + key)
        if not np.array_equal(arrays['particle_material_rest'], tape['particle_material_rest']):
            raise ValueError('Own-history material rest differs')
        original_index = int(run['source_start_frame'])
        with np.load(Path(run['source_motor_schedule']) / 'trajectory.npz') as original_tape:
            if not np.array_equal(tape['motor_target'][index], original_tape['motor_target'][original_index]):
                raise ValueError('Own-history source control differs')
    report = dict(policy='exact_own_committed_history_v1', path=str(path),
                  sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
                  source=str(source), source_time_end_s=time,
                  initial_pose_velocity_rest_control_exact=True,
                  all_source_parent_tensors_exact=True, source_history_keys=sorted(history),
                  future_native_states_used=False,
                  numerical_factor_cache_resumed=False)
    return history, report

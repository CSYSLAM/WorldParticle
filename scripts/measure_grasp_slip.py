"""Measure saved material/payload motion relative to the actual hand pose."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def measure(points, poses, times, interval):
    selected = np.flatnonzero((times >= interval[0] - 1e-8) & (times <= interval[1] + 1e-8))
    if len(selected) < 2:
        raise ValueError('At least two states in the requested interval required')
    rotation = Rotation.from_quat(poses[:, 3:])
    local = np.stack([r.inv().apply(x - p[:3]) for r, x, p in zip(rotation, points, poses)])
    # Transport the previous material point with the actual rigid hand.
    # Project in world gravity each interval, including a rotating hand.
    displacement = np.stack([rotation[i].apply(local[i] - local[i - 1])
                             for i in selected[1:]])
    downward = -displacement[..., 2]
    center = downward.mean(-1)
    cumulative = np.r_[0., np.cumsum(center)]
    return dict(interval_s=[float(times[selected[0]]), float(times[selected[-1]])],
                net_downward_relative_motion_mm=float(cumulative[-1] * 1000),
                maximum_downward_excursion_mm=float((cumulative - np.minimum.accumulate(cumulative)).max() * 1000),
                mean_relative_downward_speed_mm_s=float(cumulative[-1] / np.diff(times[selected[[0, -1]]])[0] * 1000),
                samples=len(selected), tracked_points=points.shape[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--hand-body', type=int, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--payload-body', type=int)
    group.add_argument('--particle-ids', type=int, nargs='+')
    p.add_argument('--interval', type=float, nargs=2, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run = json.loads((a.recording / 'run.json').read_text())
    if run['status'] != 'COMPLETE':
        raise ValueError('Complete saved inference required')
    trajectory = a.recording / 'trajectory.npz'
    with np.load(trajectory) as z:
        times = z['physical_time']
        hand = z['body_pose'][:, a.hand_body]
        if a.payload_body is not None:
            points = z['body_pose'][:, a.payload_body, :3][:, None]
        else:
            points = z['particle_position']
            if a.particle_ids is not None:
                points = points[:, a.particle_ids]
        rows = [measure(points.astype(float), hand, times, interval) for interval in a.interval]
    with trajectory.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = dict(recording=str(a.recording.resolve()), checkpoint_sha256=run['checkpoint_sha256'],
                  trajectory_sha256=digest, hand_body_id=a.hand_body, payload_body_id=a.payload_body,
                  particle_ids=a.particle_ids, intervals=rows,
                  scope='Actual hand motion removed. Rigid payload translation measures relative slip; material point motion also includes deformation. No dynamics, no filtering, no imposed sticking.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Compare saved cloth motion in the actual robot hand frame; no dynamics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def summarize(position, center, quaternion, times, faces, interval):
    dt = np.diff(times)
    if len(dt) < 2 or not np.allclose(dt, dt[0], rtol=1e-5, atol=1e-9):
        raise ValueError('Second-difference comparison requires a uniform saved frame clock')
    selected = (times >= interval[0] - 1e-8) & (times <= interval[1] + 1e-8)
    if selected.sum() < 3:
        raise ValueError('At least three saved states are required in the comparison interval')
    local = np.stack([Rotation.from_quat(q).inv().apply(p - c)
                      for p, c, q in zip(position[selected], center[selected], quaternion[selected])])
    second = np.diff(local, n=2, axis=0)
    speed = np.diff(local, axis=0) / dt[0]
    corners = local[:, faces]
    normal = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(norm <= 1e-15):
        raise ValueError('Degenerate cloth triangle; cannot interpret its normal changes')
    normal /= norm
    angle = np.arccos(np.clip((normal[1:] * normal[:-1]).sum(-1), -1, 1))
    return dict(interval=list(interval), samples=int(selected.sum()), frame_dt_s=float(dt[0]),
                shape_frame_second_difference_rms_mm=float(np.sqrt(np.mean(second ** 2)) * 1000),
                shape_frame_second_difference_p99_mm=float(np.quantile(np.linalg.norm(second, axis=-1), .99) * 1000),
                relative_speed_rms_m_s=float(np.sqrt(np.mean(speed ** 2))),
                normal_change_p99_degrees=float(np.rad2deg(np.quantile(angle, .99))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--native-frame-stride', type=int, default=12)
    parser.add_argument('--hand-body-id', type=int, required=True,
                        help='Actual palm body ID, verified against the robot asset; not a finger')
    parser.add_argument('--recording', action='append', default=[], metavar='NAME=TRAJECTORY_NPZ')
    parser.add_argument('--interval', nargs=2, type=float, default=(2.4, 2.8))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.native_frame_stride < 1 or args.interval[1] <= args.interval[0]:
        parser.error('Positive frame stride and increasing interval required')
    hand = args.hand_body_id
    with np.load(args.native) as native:
        meta = json.loads(str(native['metadata']))
        count = meta['particle_count']
        com = native['body_com'][count + hand].copy()
        frames = slice(None, None, args.native_frame_stride)
        position = native['x'][frames, :count].astype(float)
        center = native['x'][frames, count + hand]
        quaternion = native['q'][frames, count + hand]
        faces = native['triangles'].copy()
        times = native['physical_time'][frames]
        rows = [dict(source='native_VBD', path=str(args.native),
                     **summarize(position, center, quaternion, times, faces, args.interval))]
    for item in args.recording:
        name, separator, path = item.partition('=')
        if not separator or not name:
            parser.error('--recording requires NAME=PATH')
        path = Path(path)
        run = json.loads(path.with_name('run.json').read_text())
        if run['status'] != 'COMPLETE':
            raise ValueError('Recording has not completed: ' + str(path))
        with np.load(path) as saved:
            q = saved['body_pose'][:, hand, 3:]
            center = saved['body_pose'][:, hand, :3] + Rotation.from_quat(q).apply(np.broadcast_to(com, (len(q), 3)).copy())
            if not np.array_equal(saved['faces'], faces):
                raise ValueError('Reference and recording have different cloth topology')
            rows.append(dict(source=name, path=str(path),
                             trajectory_sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
                             **summarize(saved['particle_position'].astype(float), center, q,
                                         saved['physical_time'], faces, args.interval)))
    result = dict(hand_body_id=hand, cases=rows,
                  scope='Uniform saved frames in actual hand coordinates. Includes genuine cloth motion; second differences are not displacement amplitude or proof of instability.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

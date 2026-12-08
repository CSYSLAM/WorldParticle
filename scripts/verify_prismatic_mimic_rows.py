"""Verify the scalar joint inference paths and the mixed-joint fallback."""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.general_joint_scene import JointContactScene
from wp_vbd.joint_drive_readout import _prismatic_load_axis
from wp_vbd.mimic_constraint import retract, rows


@torch.no_grad()
def main():
    torch.manual_seed(631)
    x = torch.randn(4, 4, 3, dtype=torch.float64)
    q = so3.exp(torch.randn_like(x))
    state = State(x, q, torch.zeros_like(x), torch.zeros_like(x))
    axes = torch.eye(3, dtype=x.dtype).expand(2, -1, -1).clone()
    frame_offsets = torch.randn(2, 2, 3, dtype=x.dtype)
    frames = torch.cat((frame_offsets, so3.exp(frame_offsets)), -1)
    joints = SimpleNamespace(
        owners=torch.tensor([[0, 1], [1, 2]]), enabled=torch.tensor([True, True]),
        frames=frames, angular_axes=axes, linear_axes=axes)
    mimic = SimpleNamespace(
        pairs=torch.tensor([[0, 1], [1, 0]]), linear=torch.ones(2, 2, dtype=torch.bool),
        coefficients=x.new_tensor([[.2, -1.], [0., 0.]]))
    scene = SimpleNamespace(metadata={}, joint_spec=joints, mimic_spec=mimic,
                            body_com=torch.randn(4, 3, dtype=x.dtype), length=.25)

    def compare(expected_specialization):
        scene.metadata['prismatic_mimic_rows'] = False
        reference = rows(scene, state)
        scene.metadata['prismatic_mimic_rows'] = True
        actual = rows(scene, state)
        assert scene._mimic_linear_mode[1] is expected_specialization
        for name, expected in vars(reference).items():
            assert torch.equal(getattr(actual, name), expected), name

    compare(True)
    joints.enabled[1] = False
    compare(True)
    joints.enabled[1] = True
    mimic.linear[0, 1] = False
    compare(False)
    mimic.linear = torch.ones_like(mimic.linear)
    compare(True)

    scene.n = x.shape[1]
    scene.mass = x.new_ones(scene.n)
    scene.inverse_inertia = torch.eye(3, dtype=x.dtype).expand(scene.n, 3, 3).clone()
    scene.movable = torch.ones(scene.n, dtype=torch.bool)
    for offset in (0., .1):
        mimic.coefficients[0, 0] = offset
        scene.metadata['articulated_pose_trace'] = False
        eager, eager_valid = retract(scene, state)
        scene.metadata['articulated_pose_trace'] = True
        traced, traced_valid = retract(scene, state)
        assert torch.equal(eager_valid, traced_valid)
        assert torch.equal(eager.x, traced.x) and torch.equal(eager.q, traced.q)

    joints.angular_mode = torch.tensor([0, 1])
    joints.rest_parent = joints.rest_child = q.new_tensor([[0., 0., 0., 1.]]).expand(2, -1)
    joints.linear_projector = joints.angular_projector = axes
    joints.coordinate_offset = x.new_zeros(2, 6)
    previous = x.new_zeros(len(x), 2)
    for angular_mode in (1, 2, 1):
        joints.angular_mode[1] = angular_mode
        for jacobian in (True, False):
            scene.metadata['single_axis_joint_rows'] = False
            reference = JointContactScene._joint_coordinates_uncached(scene, state, previous, jacobian=jacobian)
            scene.metadata['single_axis_joint_rows'] = True
            actual = JointContactScene._joint_coordinates_uncached(scene, state, previous, jacobian=jacobian)
            assert scene._compiled_joint_modes[1] is (angular_mode < 2)
            for name, expected in vars(reference).items():
                value = getattr(actual, name)
                assert value is None if expected is None else torch.equal(value, expected), name
    joints.linear_axes = torch.nn.functional.normalize(torch.randn_like(axes), dim=-1)
    reference = JointContactScene._joint_coordinates_uncached(scene, state, previous)
    joint_ids = torch.tensor([1, 0])
    for slots in ((0, 1), (2, 0), (1, 3)):
        slot = torch.tensor(slots)
        plan = dict(rows=joint_ids, slot=slot, owners=joints.owners[joint_ids], frames=frames[joint_ids])
        expected = reference.axis_jacobian[:, joint_ids, slot, 1, :3]
        actual = _prismatic_load_axis(scene, state, plan)
        torch.testing.assert_close(actual, expected, rtol=0., atol=2e-15)
    print('PASS: exact prismatic rows, disabled joints, and mixed-joint fallback')


if __name__ == '__main__':
    main()

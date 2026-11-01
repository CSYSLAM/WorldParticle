"""Verify real face/edge detection maps to owned weighted physical points."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.soft_surface_ports import SoftSurfacePorts, native_state
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    rows = []
    for identifier, desired in (('vbd.example_vbd_gripper_soft_triangle', 3), ('vbd.example_vbd_gripper_soft_grid', 2)):
        example, _, _ = make_example(identifier, reference=False, preserve_defaults=True)
        assert example.contacts._enable_rigid_soft_full_surface_contact
        # The grid starts open. Query the authored closed-jaw geometry, without
        # a dynamics step, to exercise the contact its full task depends on.
        pose = example.state_0.body_q.numpy()
        finger = np.abs(pose[:, 1]) > .5*example.params['open_half_gap']
        pose[finger, 1] = np.sign(pose[finger, 1])*example.params['closed_half_gap']
        example.state_0.body_q.assign(pose)
        example.collision_pipeline.collide(example.state_0, example.contacts)
        ports = SoftSurfacePorts.snapshot(example.model, example.contacts, wp)
        state, com, _ = native_state(example.model, example.state_0, wp)
        point, jacobian, depth = ports.geometry(state, com)
        counts = {str(size): int((ports.feature_size == size).sum()) for size in (1, 2, 3)}
        assert counts[str(desired)] > 0, (identifier, counts)
        soft = ports.ports.weights[:, 1, 1:]
        expected = (state.x[:, ports.corners.clamp_min(0)]*soft[None, ..., None]).sum(-2)
        assert torch.allclose(point[:, :, 1], expected, atol=1e-14, rtol=0)
        assert torch.isfinite(depth).all() and bool((depth[:, ports.feature_size == desired] > 0).any())
        chosen = int(torch.where(ports.feature_size == desired)[0][0])
        second_corner = int(ports.corners[chosen, 1])
        radius_input = wp.to_torch(example.model.particle_radius)
        radius_input[second_corner] = radius_input.max()+.05
        raw_bary = wp.to_torch(example.contacts.soft_contact_barycentric)
        raw_bary[chosen] = raw_bary.new_tensor([1., 0., 0.])
        boundary = SoftSurfacePorts.snapshot(example.model, example.contacts, wp)
        assert boundary.radius[chosen] == radius_input[second_corner].double()
        assert boundary.ports.weights[chosen, 1, 2] == 0
        # Mutating/reusing the native contact buffer cannot rewrite a frozen
        # port snapshot, including complete rigid primitive metadata.
        before = point.clone(); primitive = ports.rigid_primitive.clone()
        example.contacts.soft_contact_barycentric.zero_()
        example.contacts.soft_contact_body_pos.zero_()
        assert torch.equal(before, ports.geometry(state, com)[0]) and torch.equal(primitive, ports.rigid_primitive)
        rows.append({'demo': identifier, 'closed_jaw_geometry_only': True, 'detected_feature_counts': counts,
                     'maximum_positive_contact_depth_m': float(depth.max()),
                     'all_native_weighted_points_match': True, 'snapshot_survives_native_buffer_reuse': True,
                     'separate_metadata_countercase_keeps_max_radius_of_zero_weight_corner': True})
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    builder.add_particle(wp.vec3(0., 0., .005), wp.vec3(0.), .01, radius=.01)
    builder.add_ground_plane(); builder.color(); model = builder.finalize()
    assert model.body_count == 0
    native = model.state()
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=.02, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts(); pipeline.collide(native, contacts)
    world_ports = SoftSurfacePorts.snapshot(model, contacts, wp)
    state, com, _ = native_state(model, native, wp)
    _, _, depth = world_ports.geometry(state, com)
    assert len(world_ports.shape) == 1 and int(world_ports.ports.owners[0, 0]) == model.particle_count
    assert float(depth[0, 0]) > 0
    result = {'status': 'PASS', 'device': 'cpu', 'results': rows, 'native_dynamics_steps': 0,
              'zero_native_bodies_with_static_world_contact_verified': True,
              'full_vbd_constructor_calls': 0, 'full_vbd_prediction_calls': 0,
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), ROOT/'src/wp_vbd/contact_ports.py', ROOT/'src/wp_vbd/soft_surface_ports.py')},
              'scope': 'Authored closed-jaw collision geometry only. No soft force law, force-eligibility filter, motion-path guarantee, mixed finite joint route or complete gripper inference is claimed.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

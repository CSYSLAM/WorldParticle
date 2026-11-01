"""Profile actual native joint solver substeps after one warmup frame."""
import argparse
import cProfile
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--demo', default='basic.example_basic_conveyor')
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--component-batch', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    if args.frames < 1: parser.error('Positive profiling frames required')
    implementation = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT / 'src/wp_vbd').glob('*.py')}
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.general_joint_scene import export_model
    from wp_vbd.general_joint_runtime import JointExampleSolver
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    raw = args.checkpoint.read_bytes()
    stored = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    configuration = copy.deepcopy(stored['config']['model'])
    if args.component_batch: configuration['rigid_component_batch'] = True
    network = MixedSolver(configuration).eval(); network.load_state_dict(stored['model'])
    viewer = newton.viewer.ViewerNull(num_frames=args.frames + 1)
    example, configurations, _ = make_example(args.demo, reference=False, viewer=viewer, host_scalar_compat=args.demo == 'basic.example_basic_conveyor', preserve_defaults=args.demo == 'basic.example_basic_urdf')
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden during profiling')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    scene = export_model(example.model, configurations[0][1], args.demo, newton, example.sim_dt, 'cpu', prescribed_motion=bool(np.any(example.model.body_flags.numpy() == 2)), packed_worlds=len(example.model.gravity.numpy().reshape(-1, 3)) > 1)
    solver = JointExampleSolver(network, scene, scene.initial_state(example.model, wp), example.sim_dt, wp, newton, example.model)
    example.solver = solver
    example.step()
    start_steps = solver.steps
    profile = cProfile.Profile()
    begin = time.perf_counter(); profile.enable()
    for _ in range(args.frames): example.step()
    profile.disable(); elapsed = time.perf_counter() - begin
    viewer.close()
    stats = pstats.Stats(profile)
    ranked = sorted(stats.stats.items(), key=lambda pair: pair[1][3], reverse=True)
    top = [{'function': f'{key[0]}:{key[1]}:{key[2]}', 'primitive_calls': value[0], 'total_calls': value[1], 'self_seconds': value[2], 'cumulative_seconds': value[3]} for key, value in ranked[:50]]
    result = {'status': 'NATIVE_PROFILE_RECORDED', 'checkpoint_sha256': hashlib.sha256(raw).hexdigest(), 'demo': args.demo, 'warmup_physical_steps': start_steps, 'profiled_physical_steps': solver.steps - start_steps, 'physical_seconds': (solver.steps - start_steps) * example.sim_dt, 'profiled_wall_seconds': elapsed, 'component_mobile_body_counts': [int(scene.movable[ids].sum()) for ids in scene.interaction_entities], 'top_cumulative': top, 'implementation_sha256_at_start': implementation, 'full_vbd_prediction_calls': 0, 'teacher_trajectory_reads': 0, 'scope': 'cProfile-instrumented native CPU run after one warmup frame. Concurrent host load and profiler overhead apply; this localizes costs, not an isolated realtime benchmark.'}
    result['runtime_model_config_overrides'] = {'rigid_component_batch': True} if args.component_batch else {}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'profiled_wall_seconds', 'component_mobile_body_counts', 'top_cumulative')}, indent=2))


if __name__ == '__main__':
    main()

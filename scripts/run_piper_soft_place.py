"""Frozen shared-model Piper grasp and place; IK supplies motor targets only."""
import argparse
from collections import Counter
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

COMPRESSION_REFINEMENT_RATIO = .70
COMPRESSION_REFINEMENT_DT = 1 / 300


def main():
    p = argparse.ArgumentParser(description=__doc__)
    repo_asset = ROOT / 'assets/robot_assets/piper/piper.urdf'
    bundled_asset = ROOT / '.local/replay_robot_assets/piper/piper.urdf'
    default_asset = repo_asset if repo_asset.is_file() else (
        bundled_asset if bundled_asset.is_file() else (
            Path.home() / '下载/assets/scene/松灵 Piper 机械臂-urdf/piper/piper.urdf'
        )
    )
    p.add_argument('--asset', type=Path, default=default_asset)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'model_releases/shared_vbd_v56_panel_flow/model.pt')
    p.add_argument('--disable-learning', action='store_true',
                   help='Run the same residual iteration budget with the shared network disabled')
    p.add_argument('--record-jaw-loads', action='store_true',
                   help='Save the accepted solver contact loads on the soft block from each jaw')
    p.add_argument('--residual-constraint-coarse', action='store_true', help='Resolve the coupled joint constraints in each residual iteration')
    p.add_argument('--execution-policy',choices=('reference','assembly','fused','fused_search','fused_fast','fused_device','fused_graph'),default='reference')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    p.add_argument('--neural-device', choices=('cuda:0',),
                   help='Run the shared backbone on CUDA while keeping physics on the CPU')
    p.add_argument('--resident-static-structure', action='store_true',
                   help='Reuse immutable asset and joint structure, with validation at both rollout boundaries')
    p.add_argument('--kinematic-cache', action=argparse.BooleanOptionalAction, default=None,
                   help='Reuse matching pose geometry inside each physical substep')
    p.add_argument('--compact-terminal-rows', action='store_true',
                   help='Evaluate only consumed terminal row outputs on the direct response path')
    p.add_argument('--neural-precision', choices=('fp32', 'bf16'), default='fp32',
                   help='Use lower precision only inside the primary shared backbone')
    p.add_argument('--frames', type=int, default=312)
    p.add_argument('--substeps', type=int, default=3)
    p.add_argument('--settle-substeps', type=int,
                   help='Use this many steps during the authored final settling phase')
    p.add_argument('--settle-during-withdrawal', action='store_true',
                   help='Use the settling timestep from the start of gripper withdrawal')
    p.add_argument('--maximum-direct-substeps', type=int, default=2,
                   help='Bound the learned substeps per adaptive interval')
    p.add_argument('--learned-overlap-limit-m', type=float,
                   help='Bound new or increasing overlap in the learned proposal')
    p.add_argument('--contact-repair-approach-m', type=float,
                   help='Distance below which to spend the remaining local overlap repair sweeps')
    p.add_argument('--deterministic-algorithms', action=argparse.BooleanOptionalAction, default=None,
                   help='Override the execution policy reduction arithmetic')
    p.add_argument('--friction', type=float, default=2.)
    p.add_argument('--material-mu', type=float, default=5000.)
    p.add_argument('--material-lambda', type=float, default=5000.)
    p.add_argument('--inertial-port-all-phases', action=argparse.BooleanOptionalAction, default=None,
                   help='Apply the checkpoint contact readout whenever moving material ports are present')
    p.add_argument('--material-momentum-checkpoint', type=Path, help='Optional bulk motion readout at its trained cadence')
    p.add_argument('--material-strain-checkpoint', type=Path, help='Optional strain readout paired with bulk weights')
    p.add_argument('--cpu-threads', type=int, default=1,
                   help='Number of Torch intra-operation CPU threads')
    p.add_argument('--fresh-jaw-overlap-limit-m', type=float,
                   help='Refresh near-jaw collision witnesses and correct shallow material penetration')
    p.add_argument('--seat-quiet-stack-on-witnesses', action='store_true',
                   help='Close sub-radius gaps on the verified broad support of a nearly stationary stack')
    p.add_argument('--finer-material-checkpoints',type=Path,nargs=2,metavar=('MOMENTUM','STRAIN'),
                   help='Use 120 Hz material weights when an adaptive 60 Hz interval is subdivided')
    p.add_argument('--finer-material-contact-approach',type=float,
                   help='Subdivide near a driven deformable contact at this distance in metres')
    p.add_argument('--finer-material-relative-speed', type=float,
                   help='Permit the coarse interval below this relative pad speed in metres per second')
    p.add_argument('--finer-material-normal-speed', type=float,
                   help='Subdivide when the material closes on a driven pad faster than this speed in metres per second')
    p.add_argument('--finer-material-contact-work', action='store_true',
                   help='Subdivide for loaded slip and witnesses that can close during the current step')
    p.add_argument('--surface-tangent-cpu-search', action='store_true',
                   help='Search accepted surface friction witnesses with the Warp CPU kernel')
    p.add_argument('--articulated-pose-cpu-kernel', action='store_true',
                   help='Evaluate the driven pose chart and rigid witness geometry with Warp CPU kernels')
    p.add_argument('--rigid-witness-cpu-kernel', action='store_true',
                   help='Evaluate rigid witnesses with the Warp CPU kernel')
    p.add_argument('--surface-witness-cpu-kernel', action='store_true',
                   help='Evaluate rigid and deformable surface point positions with the Warp CPU kernel')
    p.add_argument('--finer-tool-tracking-error', type=float,
                   help='Use the finer cadence when the motor-controlled tool lags its trajectory by this many metres')
    p.add_argument('--reactive-material-contact', action='store_true',
                   help='Use coupled overlap repair with finite arm reaction and fractional material steps')
    p.add_argument('--jaw-contact-projection', action='store_true',
                   help='Balance opposing jaw loads and damp measured tangential slip within Coulomb limits')
    p.add_argument('--dynamic-jaw-friction', action='store_true',
                   help='Project continued slip using physical compression on the opposed pads')
    p.add_argument('--material-jaw-normal-sweeps', type=int, choices=(1, 2, 3), default=1,
                   help='Reevaluate the active pad witnesses within the local normal correction budget')
    p.add_argument('--soft-jaw-overlap-limit-m', type=float,
                   help='Limit new overlap with the fingers independently of the stack contact')
    p.add_argument('--reactive-prismatic-drives',action='store_true',
                   help='Apply measured deformable contact loads to the finger drives')
    p.add_argument('--rigid-support-checkpoint', type=Path, help='Use the learned tangential response on established static supports')
    p.add_argument('--project-passive-ground-rates', action='store_true',
                   help='Project inward terminal rates at loaded passive rigid ground contacts')
    p.add_argument('--project-passive-stack-rates', action='store_true',
                   help='Resolve coupled impact rates at the soft block and its rigid support')
    p.add_argument('--sticking-rigid-support', action='store_true',
                   help='Admit sticking on broad passive support within the Coulomb budget')
    p.add_argument('--sticking-rigid-yaw', action='store_true',
                   help='Use the remaining stationary contact friction budget to damp rigid yaw')
    p.add_argument('--balance-unloaded-cube-support', action='store_true',
                   help='Enforce local momentum balance on the cube supported only by the table')
    p.add_argument('--analytic-fallback-checkpoint', type=Path, help='Try the validated analytic-seed model on risky learned intervals')
    p.add_argument('--fallback-execution-policy', choices=('reference','assembly','fused','fused_search','fused_fast','fused_device','fused_graph'),
                   help='Use a separate execution policy for the infrequent analytic fallback')
    p.add_argument('--fallback-max-dt', type=float, help='Limit the analytic branch to a finer integration step')
    p.add_argument('--fallback-support-max-dt', type=float, help='Further refine near a free rigid support')
    p.add_argument('--passive-support-fallback-only', action='store_true',
                   help='Keep reactive learned motion until contact with a nearby passive rigid support')
    p.add_argument('--passive-support-approach-margin', type=float, default=.005,
                   help='Distance to a passive carrier that enables proximity checks for the fallback')
    p.add_argument('--refine-compression', action='store_true',
                   help='Use smaller physics steps while material is compressed')
    p.add_argument('--tet-volume-barrier', type=float,
                   help='Add compression-only stabilization below this tetrahedron volume ratio')
    p.add_argument('--tet-volume-barrier-at-floor', action='store_true',
                   help='Use the remaining gap to the hard volume floor in the compression potential')
    p.add_argument('--tet-volume-floor', type=float,
                   help='Require this minimum relative tetrahedral volume along each accepted residual step')
    p.add_argument('--tet-volume-path-limiter', action='store_true',
                   help='Try limiting unsafe internal deformation while preserving bulk transport')
    p.add_argument('--support-overlap-onset-m', type=float,
                   help='Stabilize soft material overlap above this depth on the rigid support')
    p.add_argument('--support-overlap-gain', type=float,
                   help='Scale the overlap penalty relative to the authored support stiffness')
    p.add_argument('--tet-distortion-activation', type=float,
                   help='Penalize excessive tetrahedron shear independent of volume change')
    support_head = p.add_mutually_exclusive_group()
    support_head.add_argument('--passive-volume-support-checkpoint', type=Path,
                   help='Admit a learned support step once the material is released and supported')
    support_head.add_argument('--coupled-stack-support-checkpoint', type=Path,
                              help='Update the supported volume and its grounded rigid carrier together')
    p.add_argument('--stack-local-volume-tolerance', action='store_true',
                   help='Allow sparse valid tetrahedron compression when checking supported stack admission')
    p.add_argument('--geometry-only', action='store_true')
    p.add_argument('--window',action='store_true',help='Display accepted states while inference advances')
    p.add_argument('--batched-frame-readback',action='store_true',
                   help='Transfer all recorded frame fields together with one synchronization')
    p.add_argument('--collision-graphs', action='store_true',
                   help='Replay eligible fixed-buffer native geometry queries on CUDA')
    p.add_argument('--compact-motion-budget', type=float, action='append', default=[],
                   help='Smaller complete adaptive collision envelope; repeat for multiple sizes')
    p.add_argument('--surface-tangent-gpu-search', action='store_true',
                   help='Use the CUDA search for accepted surface contact history')
    p.add_argument('--backbone-graphs', action='store_true', help='Replay the shared neural backbone on CUDA')
    p.add_argument('--backbone-graph-capacity', type=int, default=3,
                   help='Maximum resident CUDA backbone graphs')
    p.add_argument('--backbone-graph-row-bucket', type=int, default=64,
                   help='Padding multiple for active relation rows in CUDA replays')
    p.add_argument('--articulated-pose-graph', action='store_true',
                   help='Replay forward kinematics for the learned articulated proposal on CUDA')
    p.add_argument('--tangent-support-scale', type=float, default=8.)
    a = p.parse_args()
    if a.record_jaw_loads and a.geometry_only:
        p.error('Jaw loads require model inference')
    if a.learned_overlap_limit_m is not None and not 0. < a.learned_overlap_limit_m <= .005:
        p.error('The learned overlap limit must lie in (0, 0.005] m')
    if a.support_overlap_onset_m is not None and (a.geometry_only or not 0. < a.support_overlap_onset_m <= .005):
        p.error('The support overlap onset requires residual inference and a depth in (0, 0.005] m')
    if a.support_overlap_gain is not None and (a.support_overlap_onset_m is None or
                                              not 0. < a.support_overlap_gain < math.inf):
        p.error('A positive finite support overlap gain requires --support-overlap-onset-m')
    if a.frames < 1 or a.substeps < 1:
        p.error('Positive frames and substeps required')
    if a.cpu_threads < 1:
        p.error('Use a positive CPU thread count')
    if a.backbone_graph_row_bucket < 1:
        p.error('Use a positive backbone graph padding multiple')
    if a.dynamic_jaw_friction and not a.jaw_contact_projection:
        p.error('Dynamic jaw friction requires the jaw contact projection')
    if a.finer_material_contact_work and not (a.finer_material_checkpoints and
                                               a.finer_material_relative_speed is not None):
        p.error('Contact work cadence requires finer material weights and a relative speed limit')
    if a.maximum_direct_substeps < 2:
        p.error('Allow at least two direct substeps')
    if a.neural_device and (a.device != 'cpu' or a.geometry_only or a.analytic_fallback_checkpoint):
        p.error('Split-device inference requires CPU physics and a single learned checkpoint')
    if a.surface_tangent_cpu_search and (a.device != 'cpu' or a.geometry_only):
        p.error('CPU surface tangent search requires CPU model inference')
    if a.articulated_pose_cpu_kernel and (a.device != 'cpu' or a.geometry_only):
        p.error('The articulated pose CPU kernel requires CPU physics with model inference')
    if (a.rigid_witness_cpu_kernel or a.surface_witness_cpu_kernel) and (a.device != 'cpu' or a.geometry_only):
        p.error('The witness CPU kernels require CPU physics with model inference')
    if ((a.collision_graphs or a.articulated_pose_graph or a.surface_tangent_gpu_search)
            and (a.geometry_only or a.device != 'cuda:0')):
        p.error('Graph replay requires CUDA model inference')
    if a.backbone_graphs and (a.geometry_only or not (a.device == 'cuda:0' or a.neural_device)):
        p.error('Backbone graph replay requires CUDA model inference')
    if not 1 <= a.backbone_graph_capacity <= 16:
        p.error('Backbone graph capacity must be between 1 and 16')
    if a.geometry_only and a.neural_precision != 'fp32':
        p.error('Neural precision applies to model inference')
    if a.compact_motion_budget and (a.geometry_only or not all(0. < size < .012 for size in a.compact_motion_budget)):
        p.error('Compact detection envelopes must be positive and below the .012 m base envelope')
    if not all(math.isfinite(v) and v > 0 for v in (a.material_mu, a.material_lambda)):
        p.error('Positive finite material stiffness coefficients required')
    if a.material_strain_checkpoint and not a.material_momentum_checkpoint:
        p.error('Pair strain weights with the momentum checkpoint')
    if a.fresh_jaw_overlap_limit_m is not None and (
            not a.material_strain_checkpoint or not a.reactive_material_contact or
            not 0. < a.fresh_jaw_overlap_limit_m < .005):
        p.error('Fresh jaw geometry requires reactive material motion and a limit in (0, 0.005) m')
    if a.material_momentum_checkpoint and (a.substeps not in (1,2) or a.geometry_only):
        p.error('Material readouts require one or two substeps in model inference')
    if a.finer_material_checkpoints and (a.substeps != 1 or not a.reactive_material_contact):
        p.error('Finer weights require adaptive 60 Hz inference with reactive material contacts')
    if a.finer_material_contact_approach is not None and (
            not a.finer_material_checkpoints or not 0. < a.finer_material_contact_approach < .012):
        p.error('Moving contact refinement requires finer weights and a distance below .012 m')
    if a.finer_material_relative_speed is not None and (
            a.finer_material_contact_approach is None or not 0. < a.finer_material_relative_speed < 1.):
        p.error('Relative speed refinement requires a contact distance and a speed in (0, 1) m/s')
    if a.finer_material_normal_speed is not None and (
            a.finer_material_relative_speed is None or not 0. < a.finer_material_normal_speed < 1.):
        p.error('Normal speed refinement requires a relative speed and a normal speed in (0, 1) m/s')
    if a.finer_tool_tracking_error is not None and (
            not a.finer_material_checkpoints or not 0. < a.finer_tool_tracking_error < .1):
        p.error('Tool tracking refinement requires finer weights and a distance below .1 m')
    if a.reactive_material_contact and not a.material_strain_checkpoint:
        p.error('Reactive material contacts require paired material weights')
    if a.jaw_contact_projection and not a.reactive_material_contact:
        p.error('Jaw contact projection requires reactive material contacts')
    if a.material_jaw_normal_sweeps != 1 and not a.jaw_contact_projection:
        p.error('Additional normal sweeps require jaw contact projection')
    if a.soft_jaw_overlap_limit_m is not None and (not a.jaw_contact_projection
                                                  or not 0. < a.soft_jaw_overlap_limit_m <= .005):
        p.error('A jaw overlap bound in (0, 0.005] m requires jaw contact projection')
    if a.contact_repair_approach_m is not None and (
            not a.reactive_material_contact or not 0. < a.contact_repair_approach_m <= .001):
        p.error('A local repair approach of at most .001 m requires reactive material contact')
    if a.balance_unloaded_cube_support and a.geometry_only:
        p.error('Unloaded cube support applies to model inference')
    if (a.project_passive_ground_rates or a.sticking_rigid_support) and not a.rigid_support_checkpoint:
        p.error('Ground rate and static friction checks require the learned rigid support readout')
    if a.sticking_rigid_yaw and not a.sticking_rigid_support:
        p.error('Rigid yaw sticking requires stationary support friction')
    if a.project_passive_stack_rates and not a.reactive_material_contact:
        p.error('Stack impact projection requires reactive material contact')
    if a.fallback_max_dt is not None and (not a.analytic_fallback_checkpoint or
            not math.isfinite(a.fallback_max_dt) or a.fallback_max_dt < 1/600):
        p.error('Use a fallback checkpoint and a timestep at or above the adaptive floor')
    if a.fallback_execution_policy and not a.analytic_fallback_checkpoint:
        p.error('A separate fallback execution policy requires a fallback checkpoint')
    if a.fallback_support_max_dt is not None and (a.fallback_max_dt is None or
            not 1/600 <= a.fallback_support_max_dt <= a.fallback_max_dt):
        p.error('The support timestep must lie between the adaptive floor and the analytic limit')
    if a.passive_support_fallback_only and (a.fallback_support_max_dt is None or not a.reactive_material_contact):
        p.error('Passive-only fallback requires reactive material contacts and a support timestep')
    if not math.isfinite(a.passive_support_approach_margin) or a.passive_support_approach_margin <= 0.:
        p.error('Passive support approach margin must be finite and positive')
    if a.refine_compression and a.geometry_only:
        p.error('Compression refinement requires a dynamics rollout')
    if a.settle_substeps is not None and (a.geometry_only or a.settle_substeps < a.substeps
                                         or a.settle_substeps > 10):
        p.error('Settling must use the original cadence or finer steps down to 1/600 s')
    if a.settle_during_withdrawal and a.settle_substeps is None:
        p.error('Withdrawal refinement requires --settle-substeps')
    if a.tet_volume_barrier is not None and (a.geometry_only or not 0 < a.tet_volume_barrier <= 1):
        p.error('Use a barrier volume ratio in (0, 1] for soft-block inference')
    if a.tet_volume_floor is not None and (a.geometry_only or not 0 < a.tet_volume_floor < 1):
        p.error('Use an accepted-path volume floor in (0, 1) for soft-block inference')
    if a.tet_volume_barrier_at_floor and (a.tet_volume_floor is None or a.tet_volume_barrier is None
                                         or a.tet_volume_floor >= a.tet_volume_barrier):
        p.error('A floor-relative volume barrier requires explicit values with floor < activation')
    if a.tet_volume_path_limiter and a.tet_volume_floor is None:
        p.error('The volume path limiter requires an explicit tetrahedral volume floor')
    if a.tet_distortion_activation is not None and (
            a.geometry_only or not math.isfinite(a.tet_distortion_activation) or a.tet_distortion_activation <= 0.):
        p.error('Use a positive finite distortion activation in a soft-block rollout')
    if a.passive_volume_support_checkpoint and (not a.material_momentum_checkpoint or a.fallback_support_max_dt is None
                                               or a.substeps != 2):
        p.error('Passive volume support requires 120 Hz material momentum and an analytic support fallback')
    if a.coupled_stack_support_checkpoint and (not a.material_momentum_checkpoint or a.substeps not in (1, 2)
            or (a.fallback_support_max_dt is None and
                (not a.reactive_material_contact or not a.material_strain_checkpoint))):
        p.error('Use matching 60 or 120 Hz material weights and reactive contacts or an analytic fallback for the stack readout')
    if a.stack_local_volume_tolerance and (not a.coupled_stack_support_checkpoint or a.analytic_fallback_checkpoint):
        p.error('Local volume tolerance requires the causal stack readout')
    if a.seat_quiet_stack_on_witnesses and (not a.coupled_stack_support_checkpoint or a.analytic_fallback_checkpoint):
        p.error('Seating quiet support requires the causal stack readout')
    a.output = a.output.expanduser().resolve()
    a.asset = a.asset.expanduser().resolve()
    if a.asset.is_dir():
        a.asset /= 'piper.urdf'
    if (a.output / 'run.json').exists():
        raise FileExistsError(a.output)
    from wp_vbd.newton_source import activate_newton_source, source_record
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    inference_device = 'cpu' if a.geometry_only else (a.neural_device or a.device)
    ownership = claim_cuda(inference_device, ROOT)
    a.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.piper_soft_place_scene import build, controller, tool_tracking_error, DURATION, TABLE_TOP, TABLE_BOUNDS, TOOL_OFFSET
    from wp_vbd.w1_table_clearance import TableClearance
    torch.set_num_threads(a.cpu_threads)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    device = 'cpu' if a.geometry_only else a.device
    wp.set_device(device)
    if device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    options = dict(iterations=10, integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=False, rigid_joint_linear_ke=1e5,
        rigid_joint_angular_ke=1e5, rigid_joint_linear_kd=0., rigid_joint_angular_kd=0.,
        rigid_body_contact_buffer_size=64, rigid_body_particle_contact_buffer_size=256)
    signature = inspect.signature(newton.solvers.SolverVBD).bind(None, **options)
    signature.apply_defaults()
    configuration = {k: v for k, v in signature.arguments.items() if k not in ('model', 'collision_pipeline')}
    forbidden_calls = dict(vbd_construct=0, vbd_step=0, featherstone_construct=0, featherstone_step=0)
    def forbid(name):
        def fail(*args, **kwargs):
            forbidden_calls[name] += 1
            raise AssertionError('Native dynamics forbidden in model demo: ' + name)
        return fail
    for cls, prefix in [(newton.solvers.SolverVBD, 'vbd'), (newton.solvers.SolverFeatherstone, 'featherstone')]:
        cls.__init__ = forbid(prefix + '_construct')
        cls.step = forbid(prefix + '_step')
    e = build(wp, newton, asset=a.asset, output=a.output, device=device, substeps=a.substeps,
              friction=a.friction, material_mu=a.material_mu, material_lambda=a.material_lambda)
    clearance = TableClearance(e.model, payload_id=e.payload_id, bounds=TABLE_BOUNDS, top=TABLE_TOP)
    positions, velocities, bodies, body_velocities, times, targets, phases, gaps = [], [], [], [], [], [], [], []
    jaw_loads = []
    nn_calls = 0
    backbone_replay = None
    neural_bridge = None
    compression_refined_frames = 0
    tracking_refined_frames = 0
    frame_step_counts = Counter()
    network = solver = scene = None
    precision = None
    completed = 0
    begin = time.perf_counter()
    from wp_vbd.frame_timing import FrameTiming
    from wp_vbd.frame_readback import FrameReadback
    timing=FrameTiming(inference_device,live=a.window)
    readback=FrameReadback(wp,device if a.batched_frame_readback else 'cpu')
    def record(now):
        x, v, body, body_rate, target = readback(
            e.state_0.particle_q, e.state_0.particle_qd, e.state_0.body_q, e.state_0.body_qd, e.control.joint_target_q)
        positions.append(x)
        velocities.append(v)
        bodies.append(body)
        body_velocities.append(body_rate)
        times.append(float(now))
        targets.append(target)
    def measure_saved_clearance():
        # Visual-mesh auditing consumes only the saved body poses. Keep it
        # outside the online control, dynamics, readback and rendering loop.
        gaps.extend(dict(time=time, **clearance.measure(body)) for time, body in zip(times, bodies, strict=True))
    def save():
        tmp = a.output / 'trajectory.tmp'
        with tmp.open('wb') as file:
            np.savez_compressed(file, particle_position=positions, particle_velocity=velocities,
                body_pose=bodies, body_velocity=body_velocities, physical_time=times,
                motor_target=targets, phase=phases, faces=e.model.tri_indices.numpy(),
                particle_rest=e.model.particle_q.numpy(), payload_id=e.payload_id)
        tmp.replace(a.output / 'trajectory.npz')
        if a.record_jaw_loads:
            tmp = a.output / 'jaw_loads.tmp'
            tmp.write_text(json.dumps(dict(links=jaw_links, samples=jaw_loads), indent=2) + '\n')
            tmp.replace(a.output / 'jaw_loads.json')
    def plain(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, np.generic):
            return value.item()
        return str(value)
    def report(status, failure=None):
        last_step = (solver.last_diagnostic or {}) if solver is not None else {}
        predictor_rounds = None
        if network is not None:
            configured_rounds = (0 if network.config.get('direct_inertial_prediction') else
                                 network.config.get('analytic_predictor_rounds', 0))
            predictor_rounds = last_step.get('analytic_predictor_rounds_executed', configured_rounds)
        result = dict(execution_policy=a.execution_policy,status=status, scene='research.piper_soft_place',
            mode=recording_mode,
            asset=str(a.asset), asset_sha256=hashlib.sha256(a.asset.read_bytes()).hexdigest(),
            newton_source=source_record(), device=inference_device, physics_device=device,
            checkpoint=None if a.geometry_only else str(a.checkpoint.resolve()),
            checkpoint_sha256=None if a.geometry_only else checkpoint_sha,
            checkpoint_step=None if a.geometry_only else stored['step'],
            resident_static_structure=a.resident_static_structure,
            compact_surface_terminal_rows=a.compact_terminal_rows,
            neural_precision=None if precision is None else precision.report(),
            neural_device_bridge=neural_bridge.report() if neural_bridge is not None else None,
            state_residency=(solver.resident_state.report() if solver is not None
                             and solver.resident_state is not None else None),
            model_architecture=None if network is None else network.architecture_id,
            residual_constraint_coarse=bool(network is not None and network.config.get('residual_constraint_coarse', False)),
            frames_completed=completed, frames_requested=a.frames, physical_seconds=times[-1] if times else 0.,
            physical_dt=e.sim_dt, substeps=a.substeps,
            settle_substeps=a.settle_substeps, settle_during_withdrawal=a.settle_during_withdrawal,
            maximum_direct_substeps=a.maximum_direct_substeps,
            record_jaw_loads=a.record_jaw_loads,
            cpu_threads=a.cpu_threads,
            requested_substeps_per_frame=dict(frame_step_counts),
            physical_substeps=0 if solver is None else solver.steps, nn_backbone_calls=nn_calls,
            wall_seconds=time.perf_counter()-begin, frame_timing=timing.report(), forbidden_solver_calls=forbidden_calls,
            teacher_trajectory_reads=0, new_optimizer_updates=0,
            analytic_predictor_rounds=predictor_rounds,
            volumetric_readout=False if network is None else network.config.get('inertial_volumetric_readout', False),
            inertial_port_all_phases=False if network is None else network.config.get('inertial_contact_port_all_phases', False),
            material_momentum_checkpoint_sha256=None if scene is None else scene.metadata.get('material_momentum_checkpoint_sha256'),
            material_strain_checkpoint_sha256=None if scene is None else scene.metadata.get('material_strain_checkpoint_sha256'),
            material_readout_dt=None if scene is None else scene.metadata.get('material_readout_dt'),
            finer_material_readout=None if scene is None else scene.metadata.get('finer_material_readout'),
            finer_material_contact_approach_m=a.finer_material_contact_approach,
            finer_material_relative_speed_m_s=a.finer_material_relative_speed,
            finer_material_normal_speed_m_s=a.finer_material_normal_speed,
            finer_material_contact_work=a.finer_material_contact_work,
            surface_tangent_cpu_search=a.surface_tangent_cpu_search,
            articulated_pose_cpu_kernel=a.articulated_pose_cpu_kernel,
            rigid_witness_cpu_kernel=a.rigid_witness_cpu_kernel or a.articulated_pose_cpu_kernel,
            surface_witness_cpu_kernel=a.surface_witness_cpu_kernel,
            fresh_material_jaw_guard_m=a.fresh_jaw_overlap_limit_m,
            seat_quiet_stack_on_witnesses=a.seat_quiet_stack_on_witnesses,
            finer_tool_tracking_error_m=a.finer_tool_tracking_error,
            tracking_refined_frames=tracking_refined_frames,
            reactive_material_contact=a.reactive_material_contact,
            batched_frame_readback=a.batched_frame_readback,
            reactive_prismatic_drives=a.reactive_prismatic_drives,
            learned_overlap_limit_m=a.learned_overlap_limit_m,
            deterministic_algorithms=a.deterministic_algorithms,
            jaw_contact_projection=a.jaw_contact_projection,
            material_jaw_normal_sweeps=a.material_jaw_normal_sweeps,
            dynamic_jaw_friction=a.dynamic_jaw_friction,
            soft_jaw_overlap_limit_m=a.soft_jaw_overlap_limit_m,
            rigid_support_checkpoint_sha256=None if scene is None else scene.metadata.get('rigid_support_checkpoint_sha256'),
            project_passive_ground_rates=a.project_passive_ground_rates,
            project_passive_stack_rates=a.project_passive_stack_rates,
            sticking_rigid_support=a.sticking_rigid_support,
            sticking_rigid_yaw=a.sticking_rigid_yaw,
            balance_unloaded_cube_support=a.balance_unloaded_cube_support,
            surface_tangent_gpu_search=a.surface_tangent_gpu_search,
            collision_graph_captured=bool(solver is not None and solver.oracle.collision_graph is not None),
            compact_collision_envelopes=[dict(motion_budget_m=oracle.motion_budget, queries=oracle.queries)
                                         for oracle in getattr(solver, 'compact_oracles', ())],
            contact_subdivision_collision_reuses=0 if solver is None else solver.contact_subdivision_collision_reuses,
            contact_repair_approach_m=a.contact_repair_approach_m,
            backbone_graph_replay=backbone_replay.report() if backbone_replay is not None else None,
            kinematic_cache=getattr(network,'last_kinematics_cache',None),
            articulated_pose_graphs_captured=len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_replay', {})),
            articulated_pose_traces=len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_trace', {})),
            fallback_routes=(dict(solver.inertial_fallback.committed) if solver is not None and
                             hasattr(solver, 'inertial_fallback') else {}),
            fallback_route_physical_seconds=(dict(solver.inertial_fallback.committed_seconds) if solver is not None and
                                             hasattr(solver, 'inertial_fallback') else {}),
            fallback_checkpoint_sha256=None if scene is None else scene.metadata.get('fallback_checkpoint_sha256'),
            fallback_execution_policy=(a.fallback_execution_policy or a.execution_policy) if a.analytic_fallback_checkpoint else None,
            fallback_max_dt=a.fallback_max_dt,
            fallback_support_max_dt=a.fallback_support_max_dt,
            passive_support_fallback_only=a.passive_support_fallback_only,
            passive_support_approach_margin_m=a.passive_support_approach_margin,
            prismatic_mimic_rows=a.execution_policy == 'assembly' and not a.geometry_only,
            single_axis_joint_rows=a.execution_policy == 'assembly' and not a.geometry_only,
            prepare_line_search_merit=a.execution_policy == 'assembly' and not a.geometry_only,
            compression_refinement=dict(
                admission='residual_material' if network.config.get('residual_optimizer') else 'near_passive_support',
                volume_ratio_threshold=COMPRESSION_REFINEMENT_RATIO, maximum_dt=COMPRESSION_REFINEMENT_DT,
                refined_frames=compression_refined_frames) if a.refine_compression else None,
            tet_volume_barrier_activation=network.residual_tet_volume_barrier if network else None,
            tet_volume_floor=scene.tet_floor if scene is not None and len(scene.tets) else None,
            tet_volume_barrier_at_floor=a.tet_volume_barrier_at_floor,
            tet_volume_path_limiter=a.tet_volume_path_limiter,
            support_overlap_onset_m=a.support_overlap_onset_m,
            support_overlap_gain=None if scene is None else scene.metadata.get('residual_surface_overlap_gain'),
            tet_projection_preserves_free_object_center=bool(a.tet_volume_floor is not None),
            tet_distortion_activation=network.residual_tet_distortion_activation if network else None,
            passive_volume_support_sha256=None if scene is None else scene.metadata.get('passive_volume_support_sha256'),
            coupled_stack_support_sha256=None if scene is None else scene.metadata.get('coupled_stack_support_sha256'),
            stack_local_volume_tolerance=a.stack_local_volume_tolerance,
            fallback_accepted_by_timestep_limit=(dict(solver.inertial_fallback.committed_limits) if solver is not None and
                                                hasattr(solver, 'inertial_fallback') else {}),
            fallback_attempts=(dict(solver.inertial_fallback.counts) if solver is not None and
                                hasattr(solver, 'inertial_fallback') else {}),
            model_unroll=None if network is None else network.config.get('unroll'),
            analytic_elastic_postsolve=False if network is None else network.config.get('analytic_elastic_postsolve', False),
            adaptive_retries=0 if solver is None else solver.adaptive_retries,
            adaptive_recovery_modes={} if solver is None else solver.adaptive_recovery_counts,
            adaptive_response_rounds=0 if solver is None else solver.adaptive_network_rounds,
            adaptive_min_accepted_dt_s=None if solver is None else solver.adaptive_min_accepted_dt,
            full_authored_timeline_recorded=bool(not a.geometry_only and times and times[-1]>=DURATION-1e-8),
            payload_body_id=e.payload_id, robot_body_count=e.robot_bodies, particle_count=e.model.particle_count,
            ik_maximum_position_error_m=float(e.ik_errors[:, 0].max()),
            imported_inertia_relative_asymmetry_repaired=e.inertia_roundoff,
            minimum_robot_visual_table_clearance_m=min((g['minimum_robot_visual_table_clearance_m'] for g in gaps if g['minimum_robot_visual_table_clearance_m'] is not None), default=None),
            physical_parameters=dict(friction=a.friction, material_mu=a.material_mu, material_lambda=a.material_lambda,
                soft_tangent_support_scale=a.tangent_support_scale, support_cube_dynamic=True,
                robot_motor_targets_only=True, finger_mimic_ratio=-1., table_height_m=TABLE_TOP),
            solver_configuration=configuration,
            scope='Imported Piper robot and negative finger mimic, dynamic soft block and free rigid support cube. No object pins, native dynamics, teacher trajectory or payload pose override.',
            failure=failure)
        tmp = a.output / 'run.tmp'
        cache=getattr(scene,'_response_index_workspace',None)
        if cache is not None:result['response_index_cache']=cache.report()
        from wp_vbd.diagnostic_io import to_plain
        tmp.write_text(json.dumps(to_plain(result), ensure_ascii=False, indent=2, default=plain)+'\n')
        tmp.replace(a.output / 'run.json')
    record(0.)
    if a.disable_learning and (a.geometry_only or a.analytic_fallback_checkpoint or a.neural_device
                               or a.material_momentum_checkpoint or a.passive_volume_support_checkpoint
                               or a.coupled_stack_support_checkpoint):
        p.error('--disable-learning requires an independent residual optimizer rollout')
    recording_mode = ('asset_geometry_preview' if a.geometry_only else
                      'analytic_residual_ablation' if a.disable_learning else 'shared_network_inference')
    if a.geometry_only:
        for now in np.linspace(0., DURATION, 105)[1:]:
            controller(e, float(now), wp)
            q=e.model.joint_q.numpy()
            q[:8]=e.control.joint_target_q.numpy()[:8]
            newton.eval_fk(e.model, wp.array(q, dtype=wp.float32, device='cpu'), e.model.joint_qd, e.state_0)
            record(now)
        completed=len(times)-1
        save()
        measure_saved_clearance()
        report('COMPLETE')
        (a.output/'table_visual_clearance.json').write_text(json.dumps(gaps, indent=2)+'\n')
        print('Geometry planned; minimum visual table clearance:',min(g['minimum_robot_visual_table_clearance_m'] for g in gaps if g['minimum_robot_visual_table_clearance_m'] is not None))
        return
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.adaptive_step import AdaptiveStepConfig
    from wp_vbd.gpu_budget import GpuBudget
    budget=GpuBudget(inference_device, 16.)
    checkpoint_sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    stored=torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    config=dict(stored.get('model_config') or stored['config']['model'])
    if a.residual_constraint_coarse:
        if not config.get('residual_optimizer'):
            p.error('Coupled residual constraints require a shared residual optimizer checkpoint')
        config['residual_constraint_coarse'] = True
    config.update(mimic_metric_tangent=True, contact_aware_warm_start=True)
    if a.resident_static_structure:
        config['resident_static_structure'] = True
    if a.inertial_port_all_phases is not None:
        config['inertial_contact_port_all_phases'] = a.inertial_port_all_phases
    from wp_vbd.inference_policy import configure
    config=configure(config,a.execution_policy)
    if a.kinematic_cache is not None:
        config['inference_kinematics_cache'] = a.kinematic_cache
    if a.deterministic_algorithms is not None:
        config['inference_deterministic_algorithms'] = a.deterministic_algorithms
    if a.reactive_prismatic_drives and not config.get('inertial_joint_coordinates'):
        p.error('Reactive prismatic drives require the shared joint-coordinate readout')
    if a.disable_learning and not config.get('residual_optimizer'):
        p.error('--disable-learning requires a shared residual optimizer checkpoint')
    if a.refine_compression and not (config.get('residual_optimizer') or a.fallback_support_max_dt is not None):
        p.error('Compression refinement requires a residual model or adaptive support fallback')
    if a.tet_volume_barrier is not None:
        config['residual_tet_volume_barrier'] = a.tet_volume_barrier
    if a.tet_volume_floor is not None and not config.get('residual_optimizer'):
        p.error('The accepted-path volume floor requires a shared residual optimizer checkpoint')
    if a.support_overlap_onset_m is not None and not config.get('residual_optimizer'):
        p.error('Support overlap stabilization requires a shared residual optimizer checkpoint')
    if a.tet_distortion_activation is not None:
        if not config.get('residual_optimizer'):
            p.error('Distortion stabilization requires a shared residual optimizer checkpoint')
        config['residual_tet_distortion_activation'] = a.tet_distortion_activation
    network=MixedSolver(config).to(device).eval()
    network.load_state_dict(stored['model'], strict=True)
    from wp_vbd.neural_precision import NeuralPrecision
    backbone = network.learned_iteration_module
    precision = NeuralPrecision(backbone, a.neural_precision, inference_device)
    scene=export_model(e.model, configuration, 'research.piper_soft_place', newton, e.sim_dt, device)
    if a.record_jaw_loads:
        jaw_labels = {'link7', 'link8'}
        jaw_indices = [index for index, label in enumerate(e.model.body_label)
                       if label.rsplit('/', 1)[-1] in jaw_labels]
        if len(jaw_indices) != len(jaw_labels):
            raise ValueError('Piper jaw load diagnostics require both articulated jaws')
        jaw_links = [e.model.body_label[index] for index in jaw_indices]
        scene.soft_force_diagnostic_owners = torch.tensor(jaw_indices, device=device) + e.model.particle_count
    if a.tet_volume_floor is not None:
        scene.tet_floor = a.tet_volume_floor
        scene.residual_tet_barrier_floor = a.tet_volume_floor if a.tet_volume_barrier_at_floor else 0.
        scene.certify_float32_tet_path = wp.to_torch(e.model.particle_q).dtype == torch.float32
        scene.project_residual_tet_compression = True
        scene.metadata['residual_tet_volume_path_limiter'] = a.tet_volume_path_limiter
    if a.support_overlap_onset_m is not None:
        from wp_vbd.surface_contact_rows import OVERLAP_STABILIZATION_GAIN
        scene.metadata.update(residual_surface_overlap_onset_m=a.support_overlap_onset_m,
                              residual_surface_overlap_owner=e.model.particle_count + e.payload_id,
                              residual_surface_overlap_gain=a.support_overlap_gain or OVERLAP_STABILIZATION_GAIN)
    if a.neural_device:
        from wp_vbd.neural_device_bridge import BackboneDeviceBridge

        neural_bridge = BackboneDeviceBridge(backbone, inference_device, capture=a.backbone_graphs,
                                             allow_autocast=a.neural_precision == 'bf16',
                                             graph_capacity=a.backbone_graph_capacity,
                                             row_bucket=a.backbone_graph_row_bucket)
        backbone_replay = neural_bridge.replay
        backbone._backbone_replay = neural_bridge
        scene.metadata['reuse_neural_partition'] = True
    scene.metadata.update(detection_motion_budget=.012, bounded_motion_forecast_target_only=True,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',
        articulation_material_motion_modes=True, independent_object_motion_modes=True,
        soft_tangent_support_scale=a.tangent_support_scale, force_aware_material_anticipation=True,
        compact_numerical_diagnostics=True, repair_native_mimic_roundoff=True,
        project_passive_ground_rates=a.project_passive_ground_rates,
        reactive_surface_load=a.reactive_prismatic_drives,
        mixed_rigid_sticking_support=a.sticking_rigid_support,
        mixed_rigid_sticking_yaw=a.sticking_rigid_yaw,
        surface_tangent_gpu_search=a.surface_tangent_gpu_search,
        surface_tangent_cpu_search=a.surface_tangent_cpu_search,
        articulated_pose_graph=a.articulated_pose_graph,
        articulated_pose_cpu_kernel=a.articulated_pose_cpu_kernel,
        rigid_witness_cpu_kernel=a.rigid_witness_cpu_kernel,
        surface_witness_cpu_kernel=a.surface_witness_cpu_kernel,
        surface_tangent_memory=True, surface_tangent_history_capacity=8192, record_grasp_forces=True,
        prismatic_mimic_rows=a.execution_policy == 'assembly', single_axis_joint_rows=a.execution_policy == 'assembly',
        articulated_pose_trace=a.device == 'cpu' and a.resident_static_structure,
        prepare_line_search_merit=a.execution_policy == 'assembly')
    if a.learned_overlap_limit_m is not None:
        scene.metadata['learned_overlap_limit_m'] = a.learned_overlap_limit_m
    if a.material_momentum_checkpoint:
        if not (config.get('direct_inertial_prediction') and config.get('inertial_coupled_readout')):
            p.error('Material momentum weights require coupled inertial inference')
        from wp_vbd.material_momentum_readout import load_runtime_weights, setup_runtime
        setup_runtime(scene, e.model, wp, newton, a.material_momentum_checkpoint, a.material_strain_checkpoint,
                      native_contacts=True)
        if abs(scene.metadata['material_readout_dt']-e.sim_dt)>1e-10:
            p.error('Choose the substep count matching the material checkpoint cadence')
        if a.finer_material_checkpoints:
            head, strain, detail = load_runtime_weights(device, *a.finer_material_checkpoints)
            if detail['material_readout_dt'] != e.sim_dt / 2:
                p.error('Finer material weights must have half the nominal timestep')
            scene.finer_material_readout = (head, strain, detail['material_readout_dt'])
            scene.metadata['finer_material_readout'] = detail
            scene.metadata['finer_material_contact_approach_m'] = a.finer_material_contact_approach
            scene.metadata['finer_material_relative_speed_m_s'] = a.finer_material_relative_speed
            scene.metadata['finer_material_normal_speed_m_s'] = a.finer_material_normal_speed
            scene.metadata['finer_material_contact_work'] = a.finer_material_contact_work
        scene.metadata.update(material_momentum_bilateral_support=True,
                              omit_analytic_strain_seed=bool(a.material_strain_checkpoint),
                              learned_material_support=bool(a.material_strain_checkpoint),
                              coupled_surface_overlap_repair=a.reactive_material_contact,
                              repair_articulated_contact=a.reactive_material_contact,
                              fractional_material_readout=a.reactive_material_contact,
                              project_material_jaw_normal=a.jaw_contact_projection,
                              project_material_jaw_spin=a.jaw_contact_projection,
                              material_jaw_normal_sweeps=a.material_jaw_normal_sweeps,
                              material_jaw_overlap_limit_m=a.soft_jaw_overlap_limit_m,
                              fresh_material_jaw_guard_m=a.fresh_jaw_overlap_limit_m,
                              bulk_jaw_contact_repair=a.soft_jaw_overlap_limit_m is not None,
                              settled_grasp_friction=a.jaw_contact_projection)
        scene.metadata['dynamic_jaw_friction'] = a.dynamic_jaw_friction
    if a.rigid_support_checkpoint:
        if not (config.get('direct_inertial_prediction') and config.get('inertial_coupled_readout')):
            p.error('Rigid support weights require coupled inertial inference')
        from wp_vbd.rigid_support_readout import install
        install(scene, a.rigid_support_checkpoint, device)
    if a.contact_repair_approach_m is not None:
        scene.metadata['contact_repair_approach_m'] = a.contact_repair_approach_m
    if a.compact_terminal_rows:
        scene.metadata['compact_surface_terminal_rows'] = True
    if a.project_passive_stack_rates:
        scene.metadata['passive_stack_impact_carrier'] = e.model.particle_count + e.payload_id
    if a.balance_unloaded_cube_support:
        if not (config.get('direct_inertial_prediction') and config.get('inertial_coupled_readout')):
            p.error('Unloaded cube support requires coupled inertial inference')
        from wp_vbd.rigid_support_readout import install_flat_patch
        install_flat_patch(scene, e.model, e.payload_id, newton)
        scene.metadata.update(passive_support_momentum_owner=e.model.particle_count + e.payload_id,
                              guard_unloaded_support_against_material=True)
    if a.passive_volume_support_checkpoint:
        from wp_vbd.passive_volume_support import PassiveVolumeSupport
        saved_support = torch.load(a.passive_volume_support_checkpoint, weights_only=True, map_location='cpu')
        if saved_support.get('schema') != 'passive_volume_support_v1':
            p.error('Invalid passive volume support checkpoint')
        scene.passive_volume_support = PassiveVolumeSupport().to(device).eval()
        scene.passive_volume_support.load_state_dict(saved_support['model'], strict=True)
        scene.metadata['passive_volume_support_sha256'] = hashlib.sha256(a.passive_volume_support_checkpoint.read_bytes()).hexdigest()
    if a.coupled_stack_support_checkpoint:
        from wp_vbd.coupled_stack_support import CoupledStackSupport
        saved_stack = torch.load(a.coupled_stack_support_checkpoint, weights_only=True, map_location='cpu')
        if saved_stack.get('schema') != CoupledStackSupport.schema:
            p.error('Invalid coupled stack support checkpoint')
        shape_relaxation = saved_stack.get('shape_relaxation', False)
        if shape_relaxation and not a.material_strain_checkpoint:
            p.error('The learned stack shape recovery requires the physical strain topology')
        scene.coupled_stack_support = CoupledStackSupport(shape_relaxation=shape_relaxation).to(device).eval()
        scene.coupled_stack_support.load_state_dict(saved_stack['model'], strict=True)
        scene.metadata['coupled_stack_support_sha256'] = hashlib.sha256(a.coupled_stack_support_checkpoint.read_bytes()).hexdigest()
        scene.metadata['causal_stack_support'] = a.analytic_fallback_checkpoint is None
        scene.metadata['stack_local_volume_tolerance'] = a.stack_local_volume_tolerance
        scene.metadata['seat_quiet_stack_on_witnesses'] = a.seat_quiet_stack_on_witnesses
    solver=SurfaceJointExampleSolver(network, scene, e.sim_dt, wp, newton, e.model, e.state_0,
                                    learned=not a.disable_learning)
    if a.compact_motion_budget:
        solver.enable_compact_collision(*a.compact_motion_budget)
    if a.collision_graphs:
        for oracle in (solver.oracle, *getattr(solver, 'compact_oracles', ())):
            oracle.enable_collision_graph()
    if a.backbone_graphs and neural_bridge is None:
        from wp_vbd.neural_cuda_graph import BackboneReplay
        backbone = network.protected_response.hierarchy
        backbone_replay = BackboneReplay(backbone, maximum_entries=a.backbone_graph_capacity,
                                         row_bucket=a.backbone_graph_row_bucket, allow_mixed=True,
                                         allow_autocast=a.neural_precision == 'bf16')
        backbone._backbone_replay = backbone_replay
        scene.metadata['reuse_neural_partition'] = True
    solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=e.sim_dt, minimum_dt=1/600,
        maximum_attempts=256, maximum_substeps=128, motion_safety=.8, relative_update_limit=.15),
        minimum_request_dt=a.fallback_max_dt if a.fallback_support_max_dt is not None else None,
        maximum_direct_substeps=a.maximum_direct_substeps)
    fallback = None
    if a.refine_compression:
        from wp_vbd.inertial_fallback import volume_ratio
    if a.analytic_fallback_checkpoint:
        from wp_vbd.inertial_fallback import InertialFallback
        saved = torch.load(a.analytic_fallback_checkpoint, map_location='cpu', weights_only=True)
        baseline_config = configure(saved['model_config'], a.fallback_execution_policy or a.execution_policy)
        baseline_config.update(mimic_metric_tangent=True, contact_aware_warm_start=True)
        fallback = MixedSolver(baseline_config).to(device).eval()
        fallback.load_state_dict(saved['model'], strict=True)
        solver.inertial_fallback = InertialFallback(network, fallback, maximum_analytic_dt=a.fallback_max_dt,
                                                  support_analytic_dt=a.fallback_support_max_dt,
                                                  passive_support_only=a.passive_support_fallback_only,
                                                  support_approach_margin=a.passive_support_approach_margin)
        scene.metadata['fallback_checkpoint_sha256'] = hashlib.sha256(a.analytic_fallback_checkpoint.read_bytes()).hexdigest()
    def count(module, args, result):
        nonlocal nn_calls
        nn_calls+=1
    hook=network.learned_iteration_module.register_forward_hook(count)
    fallback_hook = None if fallback is None else fallback.protected_response.hierarchy.register_forward_hook(count)
    source_hashes={}
    for source in [Path(__file__), *sorted((ROOT/'src/wp_vbd').glob('*.py'))]:
        relative=source.relative_to(ROOT)
        payload=source.read_bytes()
        source_hashes[str(relative)]=hashlib.sha256(payload).hexdigest()
        target=a.output/'implementation_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(source_hashes, indent=2)+'\n')
    begin=time.perf_counter()
    from wp_vbd.live_view import LiveView
    live=LiveView(e.model,enabled=a.window,position=(1.,-.8,.7),target=(.4,0.,.25))
    report('RUNNING')
    failure=None
    previously_compressed = False
    try:
        with torch.no_grad():
            while completed<a.frames:
                frame_start=timing.begin()
                time_now=completed*e.frame_dt
                name=controller(e, time_now, wp)
                diagnostic = solver.last_diagnostic or {}
                limit = diagnostic.get('analytic_timestep_limit_s')
                substeps = (e.sim_substeps if limit is None else
                            max(e.sim_substeps, math.ceil((e.frame_dt - 1e-12) / limit)))
                settling = name == 'settle on rigid cube' or (a.settle_during_withdrawal and name == 'withdraw gripper')
                if a.settle_substeps is not None and settling:
                    substeps = max(substeps, a.settle_substeps)
                if (substeps == 1 and a.finer_tool_tracking_error is not None
                        and tool_tracking_error(e, bodies[-1][e.tool_body], time_now) > a.finer_tool_tracking_error):
                    substeps = 2
                    tracking_refined_frames += 1
                if a.refine_compression:
                    compressed = False
                    if (config.get('residual_optimizer') or
                            diagnostic.get('inertial_route_reason') == 'near_passive_support'):
                        state = solver.read(e.state_0)
                        compressed = bool((volume_ratio(scene, state) < COMPRESSION_REFINEMENT_RATIO).any())
                    # Keep one fine frame through the transition out of compression.
                    if compressed or previously_compressed:
                        substeps = max(substeps, math.ceil((e.frame_dt - 1e-12) / COMPRESSION_REFINEMENT_DT))
                        compression_refined_frames += 1
                    previously_compressed = compressed
                dt = e.frame_dt / substeps
                for _ in range(substeps):
                    e.state_0.clear_forces()
                    e.state_1.clear_forces()
                    solver.step(e.state_0, e.state_1, e.control, None, dt)
                    if a.record_jaw_loads:
                        jaw_rows = solver.last_diagnostic['measured_soft_owner_forces'][0]
                        jaw_loads.append(dict(time_s=solver.physical_time, phase=name,
                            force_on_soft_block_world_n=[row[:3] for row in jaw_rows],
                            tangent_force_on_soft_block_world_n=[row[3:6] for row in jaw_rows],
                            elastic_normal_load_n=[row[6] for row in jaw_rows],
                            coulomb_capacity_n=[row[7] for row in jaw_rows]))
                    if a.neural_precision != 'fp32':
                        precision.verify_physical_boundary()
                    e.state_0, e.state_1=e.state_1, e.state_0
                completed+=1
                frame_step_counts[substeps] += 1
                phases.append(name)
                record(solver.physical_time)
                running=live.present(e.state_0,solver.physical_time)
                timing.complete(frame_start)
                if not running:break
                if completed%10==0 or completed==1:
                    report('RUNNING')
                    print(json.dumps(dict(frame=completed,time=times[-1],phase=name,
                        soft_com=np.mean(positions[-1],axis=0).tolist(),nn=nn_calls,
                        wall_seconds=time.perf_counter()-begin)),flush=True)
                    budget.observe()
                if completed%60==0:
                    save()
            if config.get('resident_static_structure', False):
                solver.validate_static_source(force=True)
    except Exception:
        failure=traceback.format_exc()
        print(failure, flush=True)
        (a.output/'failure_diagnostic.json').write_text(json.dumps(solver.last_diagnostic, default=plain, indent=2)+'\n')
    finally:
        precision.close()
        live.close()
        save()
        measure_saved_clearance()
        report('FAILED' if failure else 'COMPLETE' if completed==a.frames else 'INTERRUPTED', failure)
        final=solver.read(e.state_0)
        torch.save({'state':{k:getattr(final,k).detach().cpu() for k in ('x','q','v','omega')},
            'history':{k:v.detach().cpu() for k,v in (final.history or {}).items()},
            'physical_time':solver.physical_time,'model_config':dict(network.config)}, a.output/'final_runtime_state.pt')
        (a.output/'table_visual_clearance.json').write_text(json.dumps(gaps, indent=2)+'\n')
        hook.remove()
    if fallback_hook is not None:
        fallback_hook.remove()
    if failure:
        raise RuntimeError('Piper model run did not complete; see failure_diagnostic.json')
    print('Complete:',a.output,flush=True)


if __name__=='__main__':
    main()

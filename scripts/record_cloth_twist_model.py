"""Record independent shared-model cloth_twist states without rendering each substep."""
import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main(extension_signature=None, *, bind_boundary_motion=None):
    parser=argparse.ArgumentParser(description=__doc__)
    from wp_vbd.inference_policy import POLICIES
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'model_releases/shared_vbd_v56_panel_flow/model.pt')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--frames',type=int,default=660)
    parser.add_argument('--window',action='store_true',help='Display accepted model states in a Newton window while recording')
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--physics-device',choices=('cpu',),help='Optional CPU physical operators with CUDA neural blocks')
    parser.add_argument('--resolution',type=int,help='Explicit lower resolution cloth grid preview')
    parser.add_argument('--material-scales', type=float, nargs=3, metavar=('STRETCH', 'AREA', 'BEND'),
                        help='Scale the physical shell coefficients and pass the same scales to material readouts')
    parser.add_argument('--piecewise-linear-display', action='store_true',
                        help='Interpolate the original display mesh along the coarse triangle faces')
    parser.add_argument('--conforming-display-surface', action='store_true',
                        help='Subdivide each physical triangle without crossing its material boundaries')
    parser.add_argument('--certify-original-display-surface', action='store_true',
                        help='Reconstruct the original mesh and check endpoint crossings within each timed frame')
    parser.add_argument('--guard-reconstructed-substeps', action='store_true',
                        help='Use the reconstructed mesh as an additional substep contact constraint')
    parser.add_argument('--state-interval',type=int,default=0,help='Save exact native/accepted-history states every N video frames')
    parser.add_argument('--state-frame', type=int, action='append', default=[],
                        help='Save an exact accepted-history state at this display frame')
    parser.add_argument('--path-subdivision-depth',type=int,default=0)
    parser.add_argument('--resume-state',type=Path);parser.add_argument('--resume-recording',type=Path)
    parser.add_argument('--resume-interrupted-recording', action='store_true',
                        help='Restore a committed own-state checkpoint from an interrupted recording')
    parser.add_argument('--resume-boundary-retry', action='store_true',
                        help='Restore a state from a prior pin-path rejection with adaptive retry support')
    parser.add_argument('--resume-refine-shell', action='store_true',
                        help='Resume accepted adaptive frames with finer cadence and tighter shell admission')
    parser.add_argument('--resume-smaller-timestep',action='store_true',help='Explicit own-state continuation with smaller physical steps')
    parser.add_argument('--resume-exact-search',action='store_true',
                        help='Verify bitwise equivalence on the saved state before resuming with the shorter search')
    replay=parser.add_mutually_exclusive_group()
    replay.add_argument('--neural-graphs',action='store_true')
    replay.add_argument('--backbone-graphs',action='store_true',help='Replay the shared CUDA backbone')
    parser.add_argument('--surface-message-graph', action='store_true',
                        help='Replay the resident CUDA shell message layers')
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--collision-graph', action='store_true',
                        help='Replay the fixed-buffer native collision query on CUDA')
    parser.add_argument('--gpu-finite-self-contact-check',action='store_true',
                        help='Check the finite oriented self-overlap bounds with Warp CUDA')
    parser.add_argument('--fused-self-contact-geometry', action=argparse.BooleanOptionalAction, default=None,
                        help='Fuse closest-feature and separation-certificate arithmetic on CUDA')
    parser.add_argument('--compact-terminal-rows', action='store_true',
                        help='Evaluate only consumed terminal row outputs on the direct response path')
    parser.add_argument('--contract-particle-geometric-readout', action='store_true',
                        help='Apply isotropic particle readout modes in their reference frame')
    parser.add_argument('--kinematic-cache', action=argparse.BooleanOptionalAction, default=None,
                        help='Reuse validated kinematics at unchanged poses within a physical step')
    parser.add_argument('--exhaustive-line-search',action=argparse.BooleanOptionalAction,default=None,
                        help='Measure the old all-ray schedule after a proposal has been accepted')
    parser.add_argument('--neural-precision',choices=('fp32','bf16'),default='fp32')
    parser.add_argument('--simulation-substeps',type=int,help='Explicit numerical preview; changes h while retaining original60Hz controls')
    parser.add_argument('--adaptive-substeps',action='store_true',
                        help='Refine certified steps when motion or acceptance requires it')
    parser.add_argument('--match-native-pin-phase', action='store_true',
                        help='Sample the original pin phase at every display-frame endpoint')
    parser.add_argument('--split-rejected-cloth-intervals', action='store_true',
                        help='Refine a rejected interval before retrying the entire frame')
    parser.add_argument('--reuse-adaptive-substep-count', action='store_true',
                        help='Start from the previous accepted frame cadence and periodically test coarser intervals')
    parser.add_argument('--minimum-adaptive-substeps', type=int, choices=range(1, 21),
                        help='Minimum certified steps per frame, default 2')
    parser.add_argument('--maximum-adaptive-substeps', type=int, choices=range(3, 21),
                        help='Bound the number of physical steps per displayed frame, default 3')
    parser.add_argument('--self-motion-budget',type=float,default=.005)
    parser.add_argument('--compact-motion-budget', type=float, action='append', default=[],
                        help='Use a smaller complete self-contact query when physical travel fits')
    parser.add_argument('--compact-query-accepted-transport', action=argparse.BooleanOptionalAction, default=None,
                        help='Forecast a compact query from motion committed in the previous physical interval')
    parser.add_argument('--self-contact-broad-phase',choices=('kdtree','gpu_bvh'),
                        help='Defaults to CUDA BVH on GPU and kdtree on CPU. Resumes retain their recorded backend.')
    parser.add_argument('--maximum-self-contact-rows',type=int,default=2000000,help='Complete candidate capacity; does not truncate or change detection geometry')
    parser.add_argument('--persistent-self-sides',action=argparse.BooleanOptionalAction,default=None,
        help='Remember accepted interior contact directions; defaults on for finite-overlap frozen-witness models')
    parser.add_argument('--compact-self-contact-history',action=argparse.BooleanOptionalAction,default=None,
                        help='Store only accepted interior side history; defaults on for new recordings')
    parser.add_argument('--local-self-contact-guard', action=argparse.BooleanOptionalAction, default=None,
                        help='Include nearby topology-excluded pairs in geometric repair and validation')
    parser.add_argument('--separated-self-contact-paths', action=argparse.BooleanOptionalAction, default=None,
                        help='Certify continuous separation through changing feature frames for failed oriented bounds')
    parser.add_argument('--compact-self-contact-forces', action=argparse.BooleanOptionalAction, default=None,
                        help='Evaluate force-only contact terms on the active particle witnesses')
    parser.add_argument('--shell-edge-stretch-limit', type=float,
                        help='Apply a bounded projection to excessive edge stretch in learned shell proposals')
    parser.add_argument('--shell-edge-stretch-sweeps', type=int,
                        help='Maximum local edge stretch projection sweeps')
    parser.add_argument('--shell-edge-follow-pins',action=argparse.BooleanOptionalAction,default=None,
                        help='Resolve stretched pinned edges within the vertex travel envelope')
    parser.add_argument('--shell-boundary-carrier',action=argparse.BooleanOptionalAction,default=None,
                        help='Preserve immediate shell attachments with incremental prescribed edge kinematics')
    parser.add_argument('--shell-boundary-transition-rings', type=int, choices=range(1, 7),
                        help='Spread the attachment correction over this many mobile mesh rings')
    parser.add_argument('--shell-principal-stretch-limit',type=float,
                        help='Bound excess in-plane stretch of the learned shell triangles')
    parser.add_argument('--shell-principal-minimum-stretch', type=float,
                        help='Bound excessive compression independently of bending and triangle orientation')
    parser.add_argument('--shell-principal-stretch-sweeps',type=int,choices=range(1, 17),
                        help='Maximum bounded principal strain projection sweeps')
    parser.add_argument('--shell-principal-motion-envelope',action=argparse.BooleanOptionalAction,default=None,
                        help='Constrain corrected mobile shell points to the verified substep travel budget')
    parser.add_argument('--fuse-shell-principal-projection', action=argparse.BooleanOptionalAction, default=None,
                        help='Fuse the GPU triangle strain projection within each bounded sweep')
    parser.add_argument('--warp-shell-principal-projection', action='store_true',
                        help='Run bounded GPU strain projections without per-sweep host synchronization')
    parser.add_argument('--warp-shell-principal-graph', action='store_true',
                        help='Replay bounded Warp principal stretch sweeps as a CUDA graph')
    parser.add_argument('--warp-shell-single-corner-projection', action='store_true',
                        help='Keep strain repair for triangles with two prescribed vertices on CUDA')
    parser.add_argument('--warp-shell-edge-projection', action='store_true',
                        help='Fuse bounded edge projections in GPU incident-edge sweeps')
    parser.add_argument('--warp-local-self-contact-repair', action='store_true',
                        help='Project local contact repairs in resident CUDA sweeps')
    parser.add_argument('--shell-minimum-area-ratio', type=float,
                        help='Apply a bounded correction to extreme shell triangle collapse')
    parser.add_argument('--shell-admission-maximum-stretch', type=float,
                        help='Reject a final repaired proposal above the principal stretch limit')
    parser.add_argument('--shell-admission-minimum-area', type=float,
                        help='Reject a final repaired proposal below this triangle area ratio')
    parser.add_argument('--shell-admission-crossing-depth-m', type=float,
                        help='Reject nonadjacent triangle crossings deeper than this endpoint limit')
    parser.add_argument('--residual-crossing-transport-recovery', action='store_true',
                        help='Try shorter local transport on a crossed residual proposal before backtracking globally')
    parser.add_argument('--residual-self-path-transport-recovery', action='store_true',
                        help='Shorten motion around local VF/EE pairs with an uncertified path and recheck the complete proposal')
    parser.add_argument('--residual-coupled-shell-recovery', action='store_true',
                        help='Recheck local material and self-contact corrections together on rejected residual proposals')
    parser.add_argument('--residual-shell-boundary-carrier', action='store_true',
                        help='Try the clamped-edge carrier in the guarded residual warm start')
    parser.add_argument('--trace-residual-self-admission', action='store_true',
                        help='Save per-ray material, self-contact and merit checks for a rejected substep')
    parser.add_argument('--capture-shell-crossing-guard', action='store_true',
                        help='Replay triangle bounds, BVH refit and crossing tests as a CUDA graph')
    parser.add_argument('--cache-shell-crossing-queries', action='store_true',
                        help='Reuse checked crossings for identical immutable proposals')
    parser.add_argument('--pair-native-shell-crossing-queries', action='store_true',
                        help='Check internal and native-rounded cloth positions in one CUDA graph')
    parser.add_argument('--screen-known-shell-crossings', action='store_true',
                        help='Reject recovery proposals that retain an already measured triangle crossing')
    parser.add_argument('--screen-endpoint-shell-crossings', action='store_true',
                        help='Try the previous measured triangle crossings before querying a rejected endpoint again')
    parser.add_argument('--canonical-shell-crossing-peers', action=argparse.BooleanOptionalAction, default=None,
                        help='Use the same crossing repair witnesses after a collision-tree rebuild')
    parser.add_argument('--shell-crossing-transport-recovery', action=argparse.BooleanOptionalAction, default=None,
                        help='Shorten transport locally when exact triangle crossings reject a shell proposal')
    parser.add_argument('--shell-crossing-transport-extension-rings', type=int, choices=range(3),
                        help='Extend local transport recovery through up to two additional triangle rings')
    parser.add_argument('--shell-crossing-local-separation', action='store_true',
                        help='Try local contact impulses along previously separating triangle axes')
    parser.add_argument('--shell-crossing-separate-existing', action='store_true',
                        help='Recover from a shallow pre-existing overlap using its incoming contact side')
    parser.add_argument('--repair-oriented-crossing-separation', action='store_true',
                        help='Recheck both contact bounds after repairing oriented witnesses on a separated proposal')
    parser.add_argument('--damp-moving-shell-strain', action=argparse.BooleanOptionalAction, default=None,
                        help='Damp in-plane and bending strain rates using the actual prescribed pin motion')
    parser.add_argument('--project-self-contact-rates', action=argparse.BooleanOptionalAction, default=None,
                        help='Remove inward terminal motion at loaded self-contact witnesses')
    parser.add_argument('--preemptive-self-contact-rates', action='store_true',
                        help='Limit closing rates at witnesses that would reach contact in the next interval')
    parser.add_argument('--shell-retry-repair-sweeps', type=int, choices=range(1, 17),
                        help='Bound additional local self-contact repairs on the final conservative ray')
    parser.add_argument('--shell-retry-local-relaxation', action=argparse.BooleanOptionalAction, default=None,
                        help='Scale final self-contact projections by local rather than global contact counts')
    parser.add_argument('--shell-retry-sparse-finish', action=argparse.BooleanOptionalAction, default=None,
                        help='Resolve a bounded residual contact cluster after the final parallel sweeps')
    parser.add_argument('--shell-retry-coupled-domain', action=argparse.BooleanOptionalAction, default=None,
                        help='Recheck projected triangle area and contact after the final shell repair')
    parser.add_argument('--execution-policy',choices=POLICIES,default='assembly')
    parser.add_argument('--residual-iterations', type=int,
                        help='Set the number of shared residual updates at each physical step')
    parser.add_argument('--test-final',action='store_true',help='Run the original official terminal assertions after the requested timeline')
    parser.add_argument('--duty-cycle',type=float,default=.25);args=parser.parse_args()
    if args.frames<1 or not 0<args.duty_cycle<=1:parser.error('Positive frames and duty in(0,1] required')
    if args.residual_iterations is not None and args.residual_iterations < 2:
        parser.error('At least two shared residual iterations are required')
    if args.material_scales is not None:
        if any(not math.isfinite(value) or value <= 0. for value in args.material_scales):
            parser.error('Stretch, area and bend scales must be finite and positive')
        if args.resume_state is not None:
            parser.error('Start material variation recordings from the authored initial state')
    if args.simulation_substeps is not None and args.simulation_substeps<1:parser.error('Positive simulation substeps required')
    if args.state_interval<0:parser.error('Nonnegative saved-state interval required')
    if any(frame < 1 or frame > args.frames for frame in args.state_frame):
        parser.error('Saved-state frames must lie within the requested recording')
    if args.shell_edge_stretch_limit is not None and (
            not math.isfinite(args.shell_edge_stretch_limit) or args.shell_edge_stretch_limit <= 1.):
        parser.error('Shell edge stretch limit must be finite and exceed one')
    if args.shell_edge_stretch_sweeps is not None and not 1 <= args.shell_edge_stretch_sweeps <= 16:
        parser.error('Allow one to sixteen bounded shell edge sweeps')
    if args.shell_principal_stretch_limit is not None and (
            not math.isfinite(args.shell_principal_stretch_limit) or args.shell_principal_stretch_limit <= 1.):
        parser.error('The principal stretch limit must be finite and greater than one')
    if args.shell_minimum_area_ratio is not None and not 0. < args.shell_minimum_area_ratio <= 1.:
        parser.error('Use a shell area ratio in (0, 1]')
    if args.shell_admission_maximum_stretch is not None and (
            not math.isfinite(args.shell_admission_maximum_stretch) or args.shell_admission_maximum_stretch <= 1.):
        parser.error('Use a finite shell admission stretch greater than one')
    if args.shell_admission_minimum_area is not None and not 0. < args.shell_admission_minimum_area <= 1.:
        parser.error('Use a shell admission area ratio in (0, 1]')
    if args.shell_admission_crossing_depth_m is not None and (
            not math.isfinite(args.shell_admission_crossing_depth_m) or args.shell_admission_crossing_depth_m < 0.):
        parser.error('The shell crossing depth must be finite and nonnegative')
    if args.capture_shell_crossing_guard and (
            args.device != 'cuda:0' or args.shell_admission_crossing_depth_m is None):
        parser.error('Crossing graph replay requires CUDA physics and a crossing guard')
    if args.pair_native_shell_crossing_queries and not args.capture_shell_crossing_guard:
        parser.error('Paired native crossing queries require crossing graph replay')
    if ((args.screen_known_shell_crossings or args.screen_endpoint_shell_crossings or args.cache_shell_crossing_queries)
            and args.shell_admission_crossing_depth_m is None):
        parser.error('Crossing query reuse and screening require a shell crossing guard')
    if args.shell_crossing_local_separation and (
            args.shell_admission_crossing_depth_m is None or not args.shell_crossing_transport_recovery):
        parser.error('Local separation requires a crossing guard and crossing transport recovery')
    if args.shell_crossing_separate_existing and not args.shell_crossing_local_separation:
        parser.error('Existing shallow overlap separation requires local separation')
    if args.repair_oriented_crossing_separation and (
            not args.shell_crossing_local_separation or not args.shell_retry_coupled_domain):
        parser.error('Oriented crossing repair requires local separation and coupled-domain recovery')
    if not 0<=args.path_subdivision_depth<=8:parser.error('Path subdivision depth in [0,8] required')
    if bool(args.resume_state)!=bool(args.resume_recording):parser.error('Both own-state resume arguments required')
    if args.resume_interrupted_recording and not args.resume_state:
        parser.error('Interrupted-recording recovery requires an own state and its source recording')
    if args.resume_boundary_retry and (not args.resume_state or not args.split_rejected_cloth_intervals):
        parser.error('Boundary retry recovery requires a saved state and adaptive interval refinement')
    if args.resume_refine_shell and (not args.resume_state or not args.split_rejected_cloth_intervals):
        parser.error('Shell refinement requires a saved state and adaptive interval refinement')
    if args.adaptive_substeps and (args.simulation_substeps is not None or args.resume_smaller_timestep
                                  or args.resume_exact_search):
        parser.error('Adaptive frames require their original cadence and search options')
    if (args.match_native_pin_phase or args.reuse_adaptive_substep_count) and not args.adaptive_substeps:
        parser.error('Pin phase matching and adaptive count reuse require adaptive frames')
    if args.split_rejected_cloth_intervals and not args.match_native_pin_phase:
        parser.error('Local interval refinement requires native pin phase alignment')
    if args.compact_motion_budget and (not args.adaptive_substeps or
            any(not 0. < budget < args.self_motion_budget for budget in args.compact_motion_budget)):
        parser.error('Compact queries require adaptive frames and envelopes below the primary budget')
    if ((args.minimum_adaptive_substeps is not None or args.maximum_adaptive_substeps is not None)
            and not args.adaptive_substeps):
        parser.error('Adaptive substep counts require --adaptive-substeps')
    if args.resume_exact_search and (not args.resume_state or args.exhaustive_line_search or args.resume_smaller_timestep):
        parser.error('Exact-search continuation uses the same timestep and the shorter search')
    parent_raw=(args.resume_recording/'recording.json').read_bytes() if args.resume_recording else None
    parent=json.loads(parent_raw) if parent_raw is not None else None
    if args.compact_self_contact_history is None:
        args.compact_self_contact_history=parent.get('compact_self_contact_history',False) if parent else True
    recorded_local_guard = parent.get('local_self_contact_guard', False) if parent else False
    if args.local_self_contact_guard is None:
        args.local_self_contact_guard = recorded_local_guard
    if parent and args.local_self_contact_guard != recorded_local_guard:
        parser.error('A continuation must keep its recorded local self-contact guard')
    recorded_fused_geometry = parent.get('fused_self_contact_geometry', False) if parent else False
    if args.fused_self_contact_geometry is None:
        args.fused_self_contact_geometry = recorded_fused_geometry
    if parent and args.fused_self_contact_geometry != recorded_fused_geometry:
        parser.error('A continuation must keep its recorded self-contact geometry operator')
    for name, default in (('shell_edge_stretch_limit', None), ('shell_edge_stretch_sweeps', 3),
                          ('shell_edge_follow_pins', False), ('shell_boundary_carrier', False),
                          ('shell_boundary_transition_rings', 1),
                          ('shell_principal_stretch_limit', None),
                          ('shell_principal_minimum_stretch', None),
                          ('shell_principal_stretch_sweeps', 4), ('shell_principal_motion_envelope', False),
                          ('fuse_shell_principal_projection', False),
                          ('shell_minimum_area_ratio', None), ('shell_admission_maximum_stretch', None),
                          ('shell_admission_minimum_area', None), ('shell_admission_crossing_depth_m', None),
                          ('damp_moving_shell_strain', False),
                          ('project_self_contact_rates', False),
                          ('shell_retry_repair_sweeps', 0),
                          ('shell_retry_local_relaxation', False), ('shell_retry_sparse_finish', False),
                          ('shell_retry_coupled_domain', False), ('separated_self_contact_paths', False),
                          ('canonical_shell_crossing_peers', False),
                          ('shell_crossing_transport_recovery', False),
                          ('shell_crossing_transport_extension_rings', 0),
                          ('compact_self_contact_forces', False), ('compact_query_accepted_transport', False)):
        requested = getattr(args, name)
        saved = parent.get(name, default) if parent else default
        refined_limit = args.resume_refine_shell and name in ('shell_admission_maximum_stretch',
                                                              'shell_admission_minimum_area',
                                                              'shell_admission_crossing_depth_m')
        if args.resume_refine_shell and args.residual_shell_boundary_carrier and name == 'shell_boundary_transition_rings':
            refined_limit = True
        if parent and requested is not None and requested != saved and not refined_limit:
            parser.error('A continuation must keep its recorded shell constraints')
        if requested is None:
            setattr(args, name, saved)
    if args.residual_crossing_transport_recovery and args.shell_admission_crossing_depth_m is None:
        parser.error('Residual crossing recovery requires the triangle crossing guard')
    if args.residual_self_path_transport_recovery and not args.residual_crossing_transport_recovery:
        parser.error('Local path transport recovery requires residual crossing recovery')
    if args.residual_coupled_shell_recovery and not (args.residual_crossing_transport_recovery and (
            args.shell_admission_maximum_stretch is not None or args.shell_admission_minimum_area is not None)):
        parser.error('Coupled residual shell recovery requires crossing recovery and an endpoint material bound')
    if args.compact_query_accepted_transport and not args.compact_motion_budget:
        parser.error('Accepted-transport forecasting requires a complete compact collision query')
    if args.shell_principal_motion_envelope and args.shell_principal_stretch_limit is None:
        parser.error('The motion envelope requires an enabled principal strain projection')
    if args.fuse_shell_principal_projection and (
            not args.device.startswith('cuda') or args.physics_device == 'cpu'
            or args.shell_principal_stretch_limit is None or args.shell_principal_minimum_stretch is not None):
        parser.error('Fused principal projection requires CUDA physics and a maximum-only stretch limit')
    if (args.warp_shell_principal_graph or args.warp_shell_single_corner_projection) and (
            not args.warp_shell_principal_projection or args.physics_device == 'cpu'
            or args.device != 'cuda:0' or args.shell_principal_stretch_limit is None
            or args.shell_principal_minimum_stretch is not None):
        parser.error('Both principal stretch options require the CUDA maximum-stretch projection')
    if args.shell_principal_minimum_stretch is not None and (args.shell_principal_stretch_limit is None
            or not 0. < args.shell_principal_minimum_stretch <= 1.):
        parser.error('The minimum principal stretch requires a stretch limit and a ratio in (0, 1]')
    if args.shell_retry_repair_sweeps and not args.shell_boundary_carrier:
        parser.error('The conservative repair ray requires the shell boundary carrier')
    if args.shell_boundary_transition_rings > 1 and not (args.shell_boundary_carrier or args.residual_shell_boundary_carrier):
        parser.error('The boundary transition rings require the shell boundary carrier')
    if args.shell_retry_local_relaxation and not args.shell_retry_repair_sweeps:
        parser.error('Pair-local relaxation requires a final contact repair budget')
    if args.shell_retry_sparse_finish and not args.shell_retry_repair_sweeps:
        parser.error('Sparse contact finishing requires a final contact repair budget')
    if args.shell_retry_coupled_domain and not args.shell_retry_repair_sweeps:
        parser.error('Coupled domain repair requires a final contact repair budget')
    if args.separated_self_contact_paths and not (args.shell_retry_coupled_domain and args.compact_self_contact_history):
        parser.error('Refined self-contact paths require coupled repair with compact side history')
    if args.shell_crossing_transport_recovery and not (args.shell_retry_coupled_domain and args.shell_admission_crossing_depth_m):
        parser.error('Local crossing transport recovery requires coupled repair and an endpoint crossing limit')
    if args.canonical_shell_crossing_peers and args.shell_admission_crossing_depth_m is None:
        parser.error('Canonical crossing witnesses require a shell crossing guard')
    if args.shell_crossing_transport_extension_rings and not args.shell_crossing_transport_recovery:
        parser.error('Additional crossing transport rings require local recovery')
    if args.preemptive_self_contact_rates and not args.project_self_contact_rates:
        parser.error('Preemptive self-contact handling requires terminal rate projection')
    if args.exhaustive_line_search is None:
        args.exhaustive_line_search=parent.get('self_contact_exhaustive_search',True) if parent and not args.resume_exact_search else False
    recorded_backend=parent.get('self_contact_broad_phase','kdtree') if parent is not None else None
    owns_cuda_physics=args.device.startswith('cuda') and args.physics_device is None
    if args.gpu_finite_self_contact_check and not owns_cuda_physics:
        parser.error('The GPU finite self-contact check requires CUDA physical operators')
    if args.fused_self_contact_geometry and not owns_cuda_physics:
        parser.error('Fused self-contact geometry requires CUDA physical operators')
    if args.self_contact_broad_phase is None:
        args.self_contact_broad_phase=recorded_backend or ('gpu_bvh' if owns_cuda_physics else 'kdtree')
    if args.self_contact_broad_phase=='gpu_bvh' and not owns_cuda_physics:
        parser.error('CUDA BVH requires CUDA physical operators')
    if recorded_backend is not None and args.self_contact_broad_phase!=recorded_backend:
        parser.error('Own-state continuation must retain the recorded self-contact broad phase')
    if args.output.exists():raise FileExistsError(args.output)
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(args.device,ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model,authored_full_surface
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.neural_cuda_graph import BackboneReplay, enable_attention_replay, attention_replay_report
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    physical_device=args.physics_device or args.device
    if args.physics_device and not args.device.startswith('cuda'):parser.error('CPU physics routing requires a CUDA neural device')
    if args.backbone_graphs and (not physical_device.startswith('cuda') or args.neural_precision!='fp32'):
        parser.error('Backbone replay requires GPU physics and FP32 neural arithmetic')
    if args.surface_message_graph and (not physical_device.startswith('cuda') or args.neural_precision != 'fp32'):
        parser.error('Surface message graph replay requires GPU physics and FP32 neural arithmetic')
    if args.collision_graph and not physical_device.startswith('cuda'):
        parser.error('Collision graph replay requires GPU physics')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(physical_device)
    if physical_device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    from wp_vbd.inference_policy import configure
    model_config=stored['model_config'] if 'model_config' in stored else stored['config']['model']
    config=configure({**model_config,'particle_self_contact_v58':True},args.execution_policy)
    if args.residual_iterations is not None:
        if not config.get('residual_optimizer'):
            parser.error('Changing the residual iteration count requires a shared residual optimizer checkpoint')
        config['unroll'] = args.residual_iterations
    if args.residual_crossing_transport_recovery and not config.get('residual_optimizer'):
        parser.error('Residual crossing recovery requires a shared residual optimizer checkpoint')
    if args.residual_shell_boundary_carrier and not config.get('residual_optimizer'):
        parser.error('The residual boundary carrier requires a shared residual optimizer checkpoint')
    if args.kinematic_cache is not None:
        config['inference_kinematics_cache'] = args.kinematic_cache
    if args.persistent_self_sides is None:
        args.persistent_self_sides=bool(config.get('learned_contact_repair',False) and not config.get('self_contact_refresh_geometry',False))
    if args.local_self_contact_guard and not args.persistent_self_sides:
        parser.error('The local self-contact guard requires persistent accepted contact sides')
    network=MixedSolver(config).to(physical_device).eval();network.load_state_dict(stored['model'])
    if args.neural_graphs:enable_attention_replay(network)
    backbone_replay=None
    if args.backbone_graphs:
        backbone=network.protected_response.hierarchy
        backbone_replay=BackboneReplay(backbone,maximum_entries=3,row_bucket=128,allow_mixed=True)
        backbone._backbone_replay=backbone_replay
    surface_messages = None
    if args.surface_message_graph:
        from wp_vbd.neural_device_bridge import SurfaceMessageDeviceBridge

        surface = getattr(network.direct_response, 'surface_additive', None)
        if surface is None:
            parser.error('Surface message graph replay requires learned shell message layers')
        surface_messages = SurfaceMessageDeviceBridge(surface, physical_device, capture=True, resident_inputs=True)
        surface.message_device_bridge = surface_messages
    from wp_vbd.neural_precision import NeuralPrecision
    precision=NeuralPrecision(network.protected_response,args.neural_precision,args.device)
    bridge=None
    if args.physics_device:
        from wp_vbd.neural_device_bridge import NeuralDeviceBridge
        bridge=NeuralDeviceBridge(network.protected_response,args.device)
    viewer=newton.viewer.ViewerNull(num_frames=args.frames)
    example,configurations,_=make_example('cloth.example_cloth_twist',reference=False,viewer=viewer,preserve_defaults=True)
    assert len(configurations)==1
    preview_asset=None
    original_surface = None
    display_model = example.model
    if args.resolution is not None:
        from wp_vbd.cloth_twist_preview import resize_example
        original_model = example.model
        original_rest = original_model.particle_q.numpy() if args.certify_original_display_surface else None
        original_faces = example.faces if args.certify_original_display_surface else None
        original_pins = example.rot_point_indices.numpy() if args.certify_original_display_surface else None
        preview_asset=resize_example(example,args.resolution,wp,newton)
        display_model = example.model
    if args.material_scales is not None:
        stretch_scale, area_scale, bend_scale = args.material_scales
        membrane = example.model.tri_materials.numpy().copy()
        bending = example.model.edge_bending_properties.numpy().copy()
        membrane[:, 0] *= stretch_scale
        membrane[:, 1] *= area_scale
        bending[:, 0] *= bend_scale
        example.model.tri_materials.assign(membrane)
        example.model.edge_bending_properties.assign(bending)
    if args.certify_original_display_surface:
        if args.resolution is None or args.shell_admission_crossing_depth_m is None:
            parser.error('Set a reduced grid and an explicit endpoint crossing depth to check the original mesh')
        from wp_vbd.cloth_preview_surface import OriginalClothSurface

        display_model = original_model
        if args.conforming_display_surface:
            if 2 * args.resolution - 1 >= 50:
                parser.error('Conforming display subdivision requires a physical resolution below 26')
            display_example, _, _ = make_example('cloth.example_cloth_twist', reference=False,
                                                  viewer=viewer, preserve_defaults=True)
            resize_example(display_example, 2 * args.resolution - 1, wp, newton)
            display_model = display_example.model
            original_rest = display_model.particle_q.numpy()
            original_faces = display_example.faces
            original_pins = display_example.rot_point_indices.numpy()
        original_surface = OriginalClothSurface(
            rest=original_rest, faces=original_faces, pins=original_pins, resolution=args.resolution,
            maximum_depth=args.shell_admission_crossing_depth_m, frames=args.frames, output=args.output,
            device=physical_device, native=display_model.state() if args.window else None,
            linear_triangles=args.piecewise_linear_display or args.conforming_display_surface,
            conforming=args.conforming_display_surface)
    if (args.piecewise_linear_display or args.conforming_display_surface) and original_surface is None:
        parser.error('A reconstructed display requires --certify-original-display-surface')
    if args.guard_reconstructed_substeps and original_surface is None:
        parser.error('Substep display-surface contact requires --certify-original-display-surface')
    from wp_vbd.live_view import LiveView
    live=LiveView(display_model,enabled=args.window,position=(2.25,0.,0.),target=(0.,0.,0.))
    original_dt=example.sim_dt
    original_substeps = example.sim_substeps
    if args.adaptive_substeps:
        example.sim_substeps=3
        example.sim_dt=example.frame_dt/3
    elif args.simulation_substeps is not None:
        example.sim_substeps=args.simulation_substeps;example.sim_dt=example.frame_dt/example.sim_substeps
    controller_clock={'kind':'native_source_gpu_clock'}
    if physical_device=='cpu':
        from wp_vbd.cloth_twist_cpu_clock import install
        controller_clock=install(example)
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No full VBD during model recording')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No full VBD step during recording')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    scene=export_model(example.model,configurations[0][1],'cloth.example_cloth_twist',newton,example.sim_dt,physical_device,
        motion_budget=args.self_motion_budget,full_surface=authored_full_surface(example),broad_phase=args.self_contact_broad_phase,max_rows=args.maximum_self_contact_rows,
        path_subdivision_depth=args.path_subdivision_depth)
    if args.material_scales is not None:
        scene.metadata['twist_material_scales'] = args.material_scales
    scene.metadata.update(detection_motion_budget=args.self_motion_budget,bounded_motion_forecast_target_only=True,
        force_aware_material_anticipation=True,compact_numerical_diagnostics=True,
        compact_surface_terminal_rows=args.compact_terminal_rows,
        contract_particle_geometric_readout=args.contract_particle_geometric_readout,
        gpu_finite_self_contact_check=args.gpu_finite_self_contact_check,
        fused_self_contact_geometry=args.fused_self_contact_geometry,
        warp_local_self_contact_repair=args.warp_local_self_contact_repair,
        skip_consumed_self_contact_rays=not args.exhaustive_line_search,
        local_self_contact_guard=args.local_self_contact_guard,
        separated_self_contact_paths=args.separated_self_contact_paths,
        compact_self_contact_forces=args.compact_self_contact_forces,
        compact_query_accepted_transport=args.compact_query_accepted_transport,
        shell_edge_stretch_limit=args.shell_edge_stretch_limit,
        shell_edge_stretch_sweeps=args.shell_edge_stretch_sweeps,
        shell_edge_follow_pins=args.shell_edge_follow_pins,
        follow_shell_boundary_carrier=args.shell_boundary_carrier,
        shell_boundary_transition_rings=args.shell_boundary_transition_rings,
        shell_principal_stretch_limit=args.shell_principal_stretch_limit,
        shell_principal_minimum_stretch=args.shell_principal_minimum_stretch,
        shell_principal_stretch_sweeps=args.shell_principal_stretch_sweeps,
        shell_principal_motion_envelope=args.shell_principal_motion_envelope,
        fuse_shell_principal_projection=args.fuse_shell_principal_projection,
        warp_shell_principal_projection=args.warp_shell_principal_projection,
        warp_shell_principal_graph=args.warp_shell_principal_graph,
        warp_shell_single_corner_projection=args.warp_shell_single_corner_projection,
        warp_shell_edge_projection=args.warp_shell_edge_projection,
        damp_pinned_shell_material=args.damp_moving_shell_strain,
        damp_moving_shell_strain=args.damp_moving_shell_strain,
        project_self_contact_rates=args.project_self_contact_rates,
        preemptive_self_contact_rates=args.preemptive_self_contact_rates,
        shell_retry_repair_sweeps=args.shell_retry_repair_sweeps,
        shell_retry_local_relaxation=args.shell_retry_local_relaxation,
        shell_retry_sparse_finish=args.shell_retry_sparse_finish,
        shell_retry_coupled_domain=args.shell_retry_coupled_domain,
        shell_crossing_transport_recovery=args.shell_crossing_transport_recovery,
        residual_crossing_transport_recovery=args.residual_crossing_transport_recovery,
        residual_self_path_transport_recovery=args.residual_self_path_transport_recovery,
        residual_coupled_shell_recovery=args.residual_coupled_shell_recovery,
        residual_shell_boundary_carrier=args.residual_shell_boundary_carrier,
        trace_residual_self_admission=args.trace_residual_self_admission,
        shell_admission_maximum_stretch=args.shell_admission_maximum_stretch,
        shell_admission_minimum_area=args.shell_admission_minimum_area,
        shell_minimum_area_ratio=args.shell_minimum_area_ratio)
    if args.shell_admission_crossing_depth_m is not None:
        from wp_vbd.shell_crossing_guard import ShellCrossingGuard
        scene.shell_crossing_guard = ShellCrossingGuard(
            scene.triangles, args.shell_admission_crossing_depth_m,
            capture_cuda=args.capture_shell_crossing_guard,
            screen_known_crossings=args.screen_known_shell_crossings,
            screen_endpoint_crossings=args.screen_endpoint_shell_crossings,
            canonical_peer=args.canonical_shell_crossing_peers,
            transport_extension_rings=args.shell_crossing_transport_extension_rings,
            cache_checks=args.cache_shell_crossing_queries,
            paired_native_query=args.pair_native_shell_crossing_queries,
            local_separation=args.shell_crossing_local_separation,
            separate_existing_overlap=args.shell_crossing_separate_existing)
        if args.guard_reconstructed_substeps:
            original_surface.admission(scene.shell_crossing_guard)
    if args.repair_oriented_crossing_separation:
        scene.metadata.update(repair_oriented_crossing_separation=True, oriented_crossing_repair_attempts=0,
                              oriented_crossing_repair_cleared=0)
    if backbone_replay is not None:scene.metadata['reuse_neural_partition']=True
    if args.persistent_self_sides:
        if not config.get('learned_contact_repair',False):raise ValueError('Persistent sides require the finite-overlap contact policy')
        scene.metadata.update(persistent_self_contact_sides=True,self_side_history_capacity=args.maximum_self_contact_rows,
                              compact_self_contact_history=args.compact_self_contact_history)
    solver=SelfContactExampleSolver(network,scene,example.sim_dt,wp,newton,example.model,example.state_0,learned=True)
    if bind_boundary_motion is not None:
        bind_boundary_motion(example, scene, wp)
    if args.compact_motion_budget:
        solver.enable_compact_collision(*args.compact_motion_budget)
    oracles = (*getattr(solver, 'compact_oracles', ()), solver.oracle)
    if args.collision_graph:
        for oracle in oracles:
            oracle.enable_collision_graph()
    original_step=solver.step
    work={'analytic_predictor_rounds':0,'local_contact_repair_calls':0,'warp_local_contact_repair_calls':0,
          'reused_contact_repair_geometry':0, 'attempted_substeps':0}
    if args.residual_crossing_transport_recovery:
        work['residual_crossing_recovery_proposals'] = 0
    if args.residual_self_path_transport_recovery:
        work['residual_self_path_transport_recoveries'] = 0
    if args.residual_coupled_shell_recovery:
        work['residual_coupled_shell_recoveries'] = 0
    if args.residual_shell_boundary_carrier:
        work['residual_boundary_carrier_accepts'] = 0
    @functools.wraps(original_step)
    def physical_step(*a,**kw):
        precision.verify_physical_boundary()
        previous=solver.last_diagnostic
        work['attempted_substeps']+=1
        try:
            value=original_step(*a,**kw)
            precision.verify_physical_boundary()
        finally:
            info=solver.last_diagnostic
            if info is not None and info is not previous:
                if args.residual_crossing_transport_recovery:
                    work['residual_crossing_recovery_proposals'] += info.get('residual_crossing_transport_recoveries', 0)
                if args.residual_self_path_transport_recovery:
                    work['residual_self_path_transport_recoveries'] += info.get('residual_self_path_transport_recoveries', 0)
                if args.residual_coupled_shell_recovery:
                    work['residual_coupled_shell_recoveries'] += info.get('residual_coupled_shell_recoveries', 0)
                if args.residual_shell_boundary_carrier:
                    work['residual_boundary_carrier_accepts'] += int(info.get('residual_boundary_carrier_accepted',False))
                work['analytic_predictor_rounds']+=info.get('analytic_predictor_rounds_executed',0)
                work['local_contact_repair_calls']+=info.get('contact_repair_calls',0)
                work['warp_local_contact_repair_calls']+=sum(
                    row.get('warp_local_sweeps',False) for row in info.get('contact_repairs', ()))
                work['reused_contact_repair_geometry']+=sum(
                    row.get('reused_projection_geometry',False) for row in info.get('contact_repairs', ()))
        return value
    solver.step=physical_step
    example.solver=solver;neural={'calls':0,'seconds':0.};query={'calls':0,'seconds':0.};neural_begin=[]
    frame_stepper=None
    if args.adaptive_substeps:
        if not args.persistent_self_sides and not config.get('residual_optimizer', False):
            raise ValueError('Adaptive frames require accepted self-contact side memory')
        from wp_vbd.cloth_twist_frame_steps import ClothTwistFrameSteps
        native_pin_substeps = None
        if config.get('residual_optimizer', False) and args.match_native_pin_phase:
            native_pin_substeps = original_substeps if parent is None else parent.get('native_pin_substeps', example.sim_substeps)
        frame_stepper=ClothTwistFrameSteps(example,solver,wp,args.maximum_adaptive_substeps or 3,
                                           minimum_substeps=args.minimum_adaptive_substeps or 2,
                                           match_native_pin_phase=args.match_native_pin_phase,
                                           reuse_accepted_count=args.reuse_adaptive_substep_count,
                                           profile_rejections=args.profile,
                                           split_rejected_interval=args.split_rejected_cloth_intervals,
                                           native_pin_substeps=native_pin_substeps)
    def sync():
        if args.device.startswith('cuda'):torch.cuda.synchronize()
    def before(*unused):
        if args.profile:sync();neural_begin.append(time.perf_counter())
    def after(*unused):
        neural['calls']+=1
        if args.profile:sync();neural['seconds']+=time.perf_counter()-neural_begin.pop()
    neural_module=(network.learned_iteration_module if network.residual_optimizer is not None or config.get('direct_state_response',False)
                   else network.protected_response)
    neural_module.register_forward_pre_hook(before);neural_module.register_forward_hook(after)
    def measure_query(original_query):
        def measured_query(*a, **kw):
            began_query = time.perf_counter()
            result = original_query(*a, **kw)
            query['calls'] += 1
            if args.profile:
                sync()
            query['seconds'] += time.perf_counter() - began_query
            return result
        return measured_query

    for oracle in oracles:
        oracle.query = measure_query(oracle.query)
    positions=np.lib.format.open_memmap(args.output/'particle_position.npy',mode='w+',dtype=np.float32,
        shape=(args.frames+1,example.model.particle_count,3))
    positions[0]=example.state_0.particle_q.numpy();positions.flush()
    if original_surface is not None:
        original_surface.endpoint(0, example.state_0.particle_q, wp)
    np.savez_compressed(args.output/'static.npz',rest=example.model.particle_q.numpy(),faces=example.faces,
        pinned=scene.fixed_particle_ids.cpu().numpy())
    began=time.perf_counter();frames=0;failure=None;timings=[];prefix_neural_calls=0
    provenance_options = {
        name: value for name, value in vars(args).items()
        if name not in ('checkpoint', 'output', 'frames', 'window', 'state_interval', 'state_frame', 'resume_state',
                        'resume_recording', 'resume_interrupted_recording', 'resume_boundary_retry', 'resume_refine_shell',
                        'gpu_memory_gib', 'test_final', 'trace_residual_self_admission')
    }
    if not args.certify_original_display_surface:
        provenance_options.pop('certify_original_display_surface')
    if not args.guard_reconstructed_substeps:
        provenance_options.pop('guard_reconstructed_substeps')
    if not args.piecewise_linear_display:
        provenance_options.pop('piecewise_linear_display')
    if not args.residual_crossing_transport_recovery:
        provenance_options.pop('residual_crossing_transport_recovery')
    if not args.residual_self_path_transport_recovery:
        provenance_options.pop('residual_self_path_transport_recovery')
    if not args.residual_coupled_shell_recovery:
        provenance_options.pop('residual_coupled_shell_recovery')
    if not args.residual_shell_boundary_carrier:
        provenance_options.pop('residual_shell_boundary_carrier')
    if args.material_scales is None:
        provenance_options.pop('material_scales')
    if args.residual_iterations is None:
        provenance_options.pop('residual_iterations')
    provenance_options['compact_self_contact_history'] = args.persistent_self_sides and args.compact_self_contact_history
    continuation_contract = {'options': provenance_options, 'extension': extension_signature}
    result={'status':'RECORDING_INDEPENDENT_MODEL_STATES','demo':'cloth.example_cloth_twist','requested_frames':args.frames,
        'newton_source':source_record(),'execution_policy':args.execution_policy,'particle_count':example.model.particle_count,
        'maximum_self_contact_rows':args.maximum_self_contact_rows,
        'persistent_self_contact_sides':args.persistent_self_sides,
        'local_self_contact_guard':args.local_self_contact_guard,
        'shell_edge_stretch_limit':args.shell_edge_stretch_limit,
        'shell_edge_stretch_sweeps':args.shell_edge_stretch_sweeps,
        'shell_edge_follow_pins':args.shell_edge_follow_pins,
        'shell_boundary_carrier':args.shell_boundary_carrier,
        'shell_boundary_transition_rings':args.shell_boundary_transition_rings,
        'shell_principal_stretch_limit':args.shell_principal_stretch_limit,
        'shell_principal_minimum_stretch':args.shell_principal_minimum_stretch,
        'shell_principal_stretch_sweeps':args.shell_principal_stretch_sweeps,
        'shell_principal_motion_envelope':args.shell_principal_motion_envelope,
        'fuse_shell_principal_projection':args.fuse_shell_principal_projection,
        'warp_shell_principal_projection':args.warp_shell_principal_projection,
        'warp_shell_single_corner_projection':args.warp_shell_single_corner_projection,
        'warp_shell_edge_projection':args.warp_shell_edge_projection,
        'gpu_finite_self_contact_check':args.gpu_finite_self_contact_check,
        'fused_self_contact_geometry':args.fused_self_contact_geometry,
        'warp_local_self_contact_repair':args.warp_local_self_contact_repair,
        'compact_surface_terminal_rows':args.compact_terminal_rows,
        'contract_particle_geometric_readout':args.contract_particle_geometric_readout,
        'kinematic_cache':config.get('inference_kinematics_cache', False),
        'shell_minimum_area_ratio':args.shell_minimum_area_ratio,
        'shell_admission_maximum_stretch':args.shell_admission_maximum_stretch,
        'shell_admission_minimum_area':args.shell_admission_minimum_area,
        'shell_admission_crossing_depth_m':args.shell_admission_crossing_depth_m,
        'residual_crossing_transport_recovery':args.residual_crossing_transport_recovery,
        'residual_self_path_transport_recovery':args.residual_self_path_transport_recovery,
        'residual_coupled_shell_recovery':args.residual_coupled_shell_recovery,
        'residual_shell_boundary_carrier':args.residual_shell_boundary_carrier,
        'trace_residual_self_admission':args.trace_residual_self_admission,
        'damp_moving_shell_strain':args.damp_moving_shell_strain,
        'project_self_contact_rates':args.project_self_contact_rates,
        'preemptive_self_contact_rates':args.preemptive_self_contact_rates,
        'shell_retry_repair_sweeps':args.shell_retry_repair_sweeps,
        'shell_retry_local_relaxation':args.shell_retry_local_relaxation,
        'shell_retry_sparse_finish':args.shell_retry_sparse_finish,
        'shell_retry_coupled_domain':args.shell_retry_coupled_domain,
        'canonical_shell_crossing_peers':args.canonical_shell_crossing_peers,
        'shell_crossing_transport_recovery':args.shell_crossing_transport_recovery,
        'shell_crossing_transport_extension_rings':args.shell_crossing_transport_extension_rings,
        'separated_self_contact_paths':args.separated_self_contact_paths,
        'compact_self_contact_forces':args.compact_self_contact_forces,
        'compact_self_contact_history':args.persistent_self_sides and args.compact_self_contact_history,
        'neural_counter_scope':('residual_optimizer' if network.residual_optimizer is not None else
                                'protected_response.hierarchy' if config.get('direct_state_response',False) else 'protected_response'),
        'frames':0,'physical_seconds':0.,'physical_dt':None if frame_stepper else example.sim_dt,
        'physical_substeps_per_frame':None if frame_stepper else example.sim_substeps,
        'frame_dt':example.frame_dt,'source_fps':example.fps,'device':args.device,'physical_device':physical_device,'checkpoint_step':stored['step'],
        'original_physical_dt':original_dt,'explicit_numerical_preview':original_dt!=example.sim_dt,
        'preview_asset':preview_asset,'explicit_geometry_preview':preview_asset is not None,
        'rotation_angular_velocity_rad_s':example.rot_angular_velocity,'rotation_end_seconds':example.rot_end_time,
        'controller_clock':controller_clock,
        'match_native_pin_phase':args.match_native_pin_phase,
        'native_pin_substeps':frame_stepper.native_pin_substeps if frame_stepper and args.match_native_pin_phase else None,
        'reuse_adaptive_substep_count':args.reuse_adaptive_substep_count,
        'self_motion_budget_m':args.self_motion_budget,
        'compact_motion_budgets_m':args.compact_motion_budget,
        'compact_query_accepted_transport':args.compact_query_accepted_transport,
        'self_contact_broad_phase':args.self_contact_broad_phase,
        'self_contact_exhaustive_search':args.exhaustive_line_search,
        'self_path_subdivision_depth':args.path_subdivision_depth,
        'time_step_schedule':[] if frame_stepper else [
            {'first_frame':0,'physical_dt':example.sim_dt,'substeps_per_frame':example.sim_substeps}],
        'checkpoint_sha256':digest(args.checkpoint),'effective_model_configuration':config,'failure':None,
        'teacher_trajectory_reads':0,'new_optimizer_updates':0,'duty_cycle':args.duty_cycle,
        'source_git_commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual independent shared-model dynamics with original official asset/controller unless an explicit geometry preview is requested. Model numerical step count is recorded separately. No rendering during simulation, teacher input or default-asset quality certificate.'}
    if args.material_scales is not None:
        result['material_scales'] = args.material_scales
    if args.resume_state:
        refinement = {}
        saved=torch.load(args.resume_state,weights_only=True,map_location='cpu')
        if saved['checkpoint_sha256']!=result['checkpoint_sha256'] or saved['effective_model_configuration']!=config:
            raise ValueError('Own-state continuation must retain the exact checkpoint/configuration')
        if saved.get('persistent_self_contact_sides',False)!=args.persistent_self_sides:
            raise ValueError('Own-state continuation must retain its accepted contact-side policy')
        adaptive_source = saved.get('adaptive_substeps', False)
        if adaptive_source != (frame_stepper is not None):
            raise ValueError('Own-state continuation must retain its adaptive scheduling mode')
        if adaptive_source:
            saved_contract = saved.get('continuation_contract')
            if saved_contract is not None and not args.persistent_self_sides:
                saved_contract = {**saved_contract, 'options': {
                    **saved_contract['options'], 'compact_self_contact_history': False}}
            if saved_contract is not None and args.resume_refine_shell:
                before = saved_contract['options']
                after = continuation_contract['options']
                limits = ('minimum_adaptive_substeps', 'maximum_adaptive_substeps',
                          'shell_admission_maximum_stretch', 'shell_admission_minimum_area',
                          'path_subdivision_depth', 'shell_admission_crossing_depth_m')
                if args.residual_crossing_transport_recovery:
                    limits += ('residual_crossing_transport_recovery',)
                if args.residual_self_path_transport_recovery:
                    limits += ('residual_self_path_transport_recovery',)
                if args.residual_coupled_shell_recovery:
                    limits += ('residual_coupled_shell_recovery',)
                if args.residual_shell_boundary_carrier:
                    limits += ('residual_shell_boundary_carrier', 'shell_boundary_transition_rings')
                old_stretch = before.get(limits[2]) or math.inf
                old_area = before.get(limits[3]) or 0.
                before_crossing, after_crossing = before.get(limits[5]), after[limits[5]]
                if (after[limits[0]] is None or after[limits[1]] is None
                        or after[limits[0]] < (before.get(limits[0]) or 2)
                        or after[limits[1]] < (before.get(limits[1]) or 3)
                        or (after[limits[2]] or math.inf) > old_stretch
                        or (after[limits[3]] or 0.) < old_area
                        or after[limits[4]] < before.get(limits[4], 0)
                        or (before_crossing is not None
                            and (after_crossing is None or after_crossing > before_crossing))):
                    raise ValueError('Own-state refinement requires finer cadence or tighter shell admission')
                refinement = {key: {'before': before.get(key), 'after': after[key]}
                              for key in limits if before.get(key) != after[key]}
                if not refinement:
                    raise ValueError('No shell refinement was requested')
                saved_contract = {**saved_contract, 'options': {**before, **{key: after[key] for key in limits}}}
            if saved_contract != continuation_contract or 'adaptive_cadence' not in saved:
                raise ValueError('Resume adaptive frames from a saved state with the same controller and physics options')
            if saved.get('native_pin_substeps', result['native_pin_substeps']) != result['native_pin_substeps']:
                raise ValueError('Own-state continuation must retain the native pin sample count')
        if saved.get('compact_self_contact_history',False)!=result['compact_self_contact_history']:
            raise ValueError('Own-state continuation must retain its side-history layout')
        if any(saved[key]!=expected for key,expected in [('frame_dt',example.frame_dt),
            ('preview_asset',preview_asset),('self_motion_budget_m',args.self_motion_budget)]):
            raise ValueError('Own-state continuation must retain asset, timing and detection coverage')
        changed_dt=not adaptive_source and saved['physical_dt']!=example.sim_dt
        if changed_dt and (not args.resume_smaller_timestep or example.sim_dt>=saved['physical_dt']):
            raise ValueError('Explicitly declare a smaller continuation timestep')
        committed_interrupted = (args.resume_interrupted_recording
                                 and parent['status'] == 'RECORDING_INDEPENDENT_MODEL_STATES'
                                 and 'all_model_tensor_values_unchanged' not in parent
                                 and saved['script_sha256'] == parent['script_sha256'])
        if (not (parent.get('all_model_tensor_values_unchanged') or committed_interrupted)
                or parent['teacher_trajectory_reads'] or parent['new_optimizer_updates']
                or parent['full_vbd_prediction_calls'] != {'construct':0,'step':0}):
            raise ValueError('Only an actual unchanged-weight independent model recording may resume')
        if parent['checkpoint_sha256']!=saved['checkpoint_sha256'] or parent['module_sha256']!=saved['module_sha256']:
            raise ValueError('Saved own state must bind its source recording')
        if digest(args.resume_recording/'static.npz')!=saved['static_sha256']:raise ValueError('Saved source static archive changed')
        with np.load(args.resume_recording/'static.npz') as previous,np.load(args.output/'static.npz') as current:
            if any(not np.array_equal(previous[k],current[k]) for k in previous.files):raise ValueError('Native preview asset changed')
        implementation_changes={k for k in result['module_sha256'] if result['module_sha256'][k]!=saved['module_sha256'].get(k)}
        # The offline cached objective is outside rollout and restoration.
        inference_changes = implementation_changes - {'cached_dynamics.py'}
        allowed={'self_contact_geometry.py','self_contact_query.py','self_contact_runtime.py','self_contact_step.py','self_contact_scene.py'}
        if args.resume_exact_search:
            allowed={'rigid_contact_solver.py','direct_acceptance.py','self_contact_system.py'}
        if args.resume_boundary_retry:
            from wp_vbd.mixed_contact_runtime import MixedStepRejected
            from wp_vbd.self_contact_runtime import ImposedParticleMotionRejected
            expected_failure = "ValueError('Imposed particle input violates self-contact path or detection envelope')"
            if (parent.get('failure') != expected_failure or 'self_contact_runtime.py' not in inference_changes
                    or not issubclass(ImposedParticleMotionRejected, MixedStepRejected)):
                raise ValueError('Boundary retry requires an interrupted pin path and the isolated retry-handler change')
            allowed = {'self_contact_runtime.py'}
        if args.resume_refine_shell:
            if not args.resume_boundary_retry:
                allowed = set()
            allowed.add('cloth_twist_frame_steps.py')
            if 'residual_crossing_transport_recovery' in refinement:
                allowed.update(('rigid_contact_solver.py', 'self_contact_system.py'))
            if 'residual_self_path_transport_recovery' in refinement:
                allowed.update(('rigid_contact_solver.py', 'self_contact_system.py', 'self_contact_query.py', 'shell_crossing_guard.py'))
            if 'residual_coupled_shell_recovery' in refinement:
                allowed.update(('rigid_contact_solver.py', 'self_contact_system.py'))
            if 'residual_shell_boundary_carrier' in refinement:
                allowed.add('rigid_contact_solver.py')
        if args.trace_residual_self_admission:
            allowed.update(('rigid_contact_solver.py', 'self_contact_system.py'))
        if set(result['module_sha256'])!=set(saved['module_sha256']) or not inference_changes<=allowed:
            raise ValueError('Continuation has unexpected implementation changes')
        if (not (args.resume_exact_search or args.resume_boundary_retry or args.resume_refine_shell
                 or args.trace_residual_self_admission) and inference_changes and not args.path_subdivision_depth):
            raise ValueError('Declare the measured path refinement')
        previous_exhaustive=parent.get('self_contact_exhaustive_search',True)
        if args.exhaustive_line_search!=previous_exhaustive and not args.resume_exact_search:
            raise ValueError('Changing the search on continuation requires an exact-search comparison')
        if args.resume_exact_search and (changed_dt or not previous_exhaustive):
            raise ValueError('Exact-search continuation requires an exhaustive source at the same timestep')
        frames=saved['frames']
        schedule=saved.get('time_step_schedule',[{'first_frame':0,'physical_dt':saved['physical_dt'],
            'substeps_per_frame':round(saved['frame_dt']/saved['physical_dt'])}])
        expected_steps=sum((min(frames,schedule[i+1]['first_frame'] if i+1<len(schedule) else frames)-row['first_frame'])*row['substeps_per_frame']
            for i,row in enumerate(schedule) if row['first_frame']<frames)
        if not 0<frames<args.frames or frames>parent['frames'] or saved['physical_substeps']!=expected_steps:
            raise ValueError('A complete accepted source-frame boundary is required')
        if adaptive_source:
            frame_stepper.restore_accepted_state(saved['adaptive_cadence'], frames, refine_cadence=args.resume_refine_shell)
        prefix_neural_calls=saved.get('full_timeline_neural_calls')
        if prefix_neural_calls is None:
            parent_calls=parent.get('full_timeline_neural_calls',parent.get('neural_response',{}).get('calls'))
            if parent_calls==parent['physical_substeps']:
                prefix_neural_calls=saved['physical_substeps']
        previous=np.load(args.resume_recording/'particle_position.npy',mmap_mode='r')
        if not np.array_equal(previous[frames],saved['native']['0_particle_q'].numpy()):raise ValueError('Saved native pose differs from the source frame')
        if 'shell_admission_crossing_depth_m' in refinement and not bool(
                scene.shell_crossing_guard.valid(saved['native']['0_particle_q'].to(device=scene.device, dtype=torch.float64),
                                                 native_float32=True).all()):
            raise ValueError('Saved boundary already exceeds the refined shell crossing limit')
        positions[:frames+1]=previous[:frames+1];positions.flush()
        if original_surface is not None:
            prior = np.load(args.resume_recording/'refined_particle_position.npy', mmap_mode='r')
            original_surface.positions[:frames+1] = prior[:frames+1]
            original_surface.checked_frames = frames + 1
        native_buffers=(example.state_0,example.state_1)
        def restore_saved_frame():
            example.state_0,example.state_1=native_buffers
            for index,native in enumerate(native_buffers):
                for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                    if f'{index}_{name}' in saved['native']:
                        wp.to_torch(getattr(native,name)).copy_(saved['native'][f'{index}_{name}'])
            solver.history={k:v.to(physical_device).clone() for k,v in saved['history'].items()}
            solver.steps=saved['physical_substeps'];solver.physical_time=saved['sim_time']
            solver.previous_dt=saved.get('solver_previous_dt', saved['physical_dt'])
            solver.last_diagnostic=None;solver.invalidate_resident_state()
            example.sim_time=saved['sim_time'];wp.to_torch(example.t).copy_(saved['controller_time'])
            if adaptive_source:
                example.sim_dt = solver.dt = saved['physical_dt']
                example.sim_substeps = saved['last_sim_substeps']
        restore_saved_frame()
        if args.resume_exact_search:
            def projected_frame(exhaustive):
                scene.metadata['skip_consumed_self_contact_rays']=not exhaustive
                restore_saved_frame()
                example.step();sync()
                values={name:wp.to_torch(getattr(example.state_0,name)).clone()
                        for name in ('particle_q','particle_qd')}
                return {**values,**{k:v.clone() for k,v in solver.history.items()},
                        'controller_time':wp.to_torch(example.t).clone()}
            reference=projected_frame(True)
            optimized=projected_frame(False)
            if reference.keys()!=optimized.keys() or any(not torch.equal(value,optimized[k])
                                                         for k,value in reference.items()):
                raise ValueError('Shorter search changed accepted pose, velocity, history or controller state')
            result['resume_search_equivalence']={'physical_substeps_per_trial':example.sim_substeps,
                                                  'positions_velocities_history_and_clock_bitwise_equal':True}
            restore_saved_frame()
            neural.update(calls=0,seconds=0.);query.update(calls=0,seconds=0.)
            work.update(analytic_predictor_rounds=0,local_contact_repair_calls=0,warp_local_contact_repair_calls=0,
                        attempted_substeps=0)
            solver.oracle.queries=0
            if hasattr(solver.oracle.self_query,'side_orientation_holds'):
                solver.oracle.self_query.side_orientation_holds.zero_()
            began=time.perf_counter()
        if changed_dt:
            # Preserve the last accepted command phase and its angular rate:
            # next target = previous target + new h, rather than retaining a
            # large old-h target jump in a smaller physical interval.
            wp.to_torch(example.t).add_(example.sim_dt-saved['physical_dt'])
            schedule=[*schedule,{'first_frame':frames,'physical_dt':example.sim_dt,'substeps_per_frame':example.sim_substeps}]
        result['time_step_schedule']=schedule
        result['explicit_numerical_preview'] = any(
            any(value != original_dt for value in row.get('physical_intervals_s', [row.get('physical_dt')]))
            for row in schedule)
        result['resume']={'own_state':str(args.resume_state.resolve()),'own_state_sha256':digest(args.resume_state),
            'source_recording':str(args.resume_recording.resolve()),'source_recording_sha256':hashlib.sha256(parent_raw).hexdigest(),
            'starting_frame':frames,'starting_physical_seconds':frames*example.frame_dt,
            'interrupted_source':committed_interrupted,
            'source_module_changes':{k:{'before':saved['module_sha256'][k],'after':result['module_sha256'][k]} for k in sorted(implementation_changes)},
            'weights_asset_history_and_native_buffers_preserved':True,'physical_dt_preserved':not changed_dt,
            'controller_phase_adjustment_seconds':example.sim_dt-saved['physical_dt'] if changed_dt else 0.,'teacher_state_reads':0}
        if adaptive_source:
            result['resume']['accepted_adaptive_cadence_restored'] = True
        if args.resume_boundary_retry:
            result['resume']['adaptive_pin_path_retry_enabled'] = True
        if refinement:
            result['resume']['shell_refinement'] = refinement
    session_start_frame=frames
    from wp_vbd.frame_timing import FrameTiming
    timing=FrameTiming(args.device,live=args.window)
    def persist():
        result.update(frames=frames,physical_substeps=solver.steps,physical_seconds=frames*example.frame_dt,
            accepted_physical_seconds=solver.physical_time,
            session_start_frame=session_start_frame,
            wall_seconds=time.perf_counter()-began,neural_response=neural,geometry_query=query,
            collision_queries=sum(oracle.queries for oracle in oracles),full_vbd_prediction_calls=calls,
            frame_timing=timing.report(),
            gpu_resource_budget=budget.report(),neural_graph_replay=attention_replay_report(network),
            backbone_graph_replay=backbone_replay.report() if backbone_replay else None,
            neural_precision=precision.report())
        result['session_physical_work']=work
        if original_surface is not None:
            result['original_display_surface'] = original_surface.scalar_report()
        if args.compact_motion_budget:
            result['geometry_queries_by_motion_budget'] = {str(oracle.motion_budget): oracle.queries for oracle in oracles}
        if args.compact_query_accepted_transport:
            result['accepted_transport_compact_queries'] = {
                'attempted': scene.metadata.get('accepted_transport_compact_query_attempts', 0),
                'full_motion_proposals': scene.metadata.get('accepted_transport_compact_queries', 0),
                'expanded_despite_admission': scene.metadata.get('accepted_transport_compact_query_retries', 0),
            }
        if frame_stepper is not None:
            result['adaptive_substeps']={'frames_by_substeps':frame_stepper.frames_by_substeps,
                                        'minimum_substeps':frame_stepper.minimum_substeps,
                                        'maximum_substeps':frame_stepper.maximum_substeps,
                                         'two_step_retries':frame_stepper.retries}
            if frame_stepper.split_rejected_interval:
                result['adaptive_substeps'].update(local_refinements=frame_stepper.local_refinements,
                                                   uniform_fallbacks=frame_stepper.uniform_fallbacks)
            if frame_stepper.rejected_frame_checks is not None:
                result['adaptive_substeps']['failed_ray_checks_in_rejected_frames'] = dict(
                    frame_stepper.rejected_frame_checks)
        result['full_timeline_neural_calls']=None if prefix_neural_calls is None else prefix_neural_calls+neural['calls']
        broad_phase=solver.oracle.self_query.gpu_broad_phase
        result['collision_graph_captured'] = solver.oracle.collision_graph is not None
        crossing_guard = getattr(scene, 'shell_crossing_guard', None)
        if args.capture_shell_crossing_guard:
            result['shell_crossing_graph'] = {
                'replays': crossing_guard.graph_replays, 'capture_error': crossing_guard.capture_error,
                'paired_native_query': crossing_guard.paired_native_query}
        if args.cache_shell_crossing_queries:
            result['shell_crossing_query_cache'] = {
                'checked_proposals': crossing_guard.checked_query_calls,
                'reused_proposals': crossing_guard.checked_query_hits}
        if args.shell_crossing_local_separation:
            result['shell_crossing_local_separation'] = {
                'attempts': crossing_guard.local_separation_attempts,
                'geometrically_clear': crossing_guard.local_separation_cleared}
        if args.shell_crossing_separate_existing:
            result['shell_crossing_existing_overlap_separation'] = {
                'attempts': crossing_guard.existing_overlap_separation_attempts,
                'geometrically_clear': crossing_guard.existing_overlap_separation_cleared}
        if args.repair_oriented_crossing_separation:
            result['repair_oriented_crossing_separation'] = {
                'attempts': scene.metadata['oriented_crossing_repair_attempts'],
                'admissible_proposals': scene.metadata['oriented_crossing_repair_cleared']}
        if args.warp_shell_principal_graph:
            result['warp_shell_principal_graph'] = {
                'replays': getattr(scene, 'warp_shell_principal_graph_replays', 0),
                'capture_error': getattr(scene, 'warp_shell_principal_graph_error', None)}
        if args.screen_known_shell_crossings:
            result['known_shell_crossing_screen'] = {
                'checked_proposals': crossing_guard.known_crossing_checks,
                'rejected_proposals': crossing_guard.known_crossing_rejections}
        if args.screen_endpoint_shell_crossings:
            result['endpoint_shell_crossing_screen'] = {
                'checked_proposals': crossing_guard.endpoint_crossing_checks,
                'rejected_proposals': crossing_guard.endpoint_crossing_rejections}
        if broad_phase is not None:result['self_contact_gpu_bvh_fallbacks']=broad_phase.fallbacks
        if bridge is not None:result['neural_device_bridge']=bridge.report()
        if surface_messages is not None:result['surface_message_graph_replay'] = surface_messages.report()
        temporary=args.output/'recording.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(args.output/'recording.json')
    def save_state():
        source={}
        for index,native in enumerate((example.state_0,example.state_1)):
            for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                value=getattr(native,name,None)
                if value is not None:source[f'{index}_{name}']=wp.to_torch(value).detach().cpu().clone()
        saved={'frames':frames,'physical_substeps':solver.steps,'frame_dt':example.frame_dt,'physical_dt':example.sim_dt,
            'sim_time':example.sim_time,'controller_time':wp.to_torch(example.t).detach().cpu().clone(),'native':source,
            'history':{k:v.detach().cpu().clone() for k,v in solver.history.items()},
            'checkpoint_sha256':result['checkpoint_sha256'],'script_sha256':result['script_sha256'],
            'module_sha256':result['module_sha256'],'effective_model_configuration':config,'preview_asset':preview_asset,
            'self_motion_budget_m':args.self_motion_budget,'static_sha256':digest(args.output/'static.npz'),
            'persistent_self_contact_sides':args.persistent_self_sides,
            'compact_self_contact_history':result['compact_self_contact_history'],
            'adaptive_substeps':frame_stepper is not None,
            'native_pin_substeps':result['native_pin_substeps'],
            'time_step_schedule':result['time_step_schedule'],
            'full_timeline_neural_calls':result['full_timeline_neural_calls'],
            'scope':'Own independent model accepted state at a complete video-frame boundary, including both native buffers and causal history. No teacher state or model weights included.'}
        if frame_stepper is not None:
            saved.update(adaptive_cadence=frame_stepper.accepted_state(), continuation_contract=continuation_contract,
                         solver_previous_dt=solver.previous_dt, last_sim_substeps=example.sim_substeps)
        target=args.output/f'state_frame_{frames:06d}.pt';temporary=target.with_suffix('.tmp')
        torch.save(saved,temporary);temporary.replace(target)
    persist()
    try:
        while frames<args.frames and not (args.output/'STOP').exists():
            start=timing.begin()
            if frame_stepper is None:
                example.step()
            else:
                count=frame_stepper.advance()
                schedule=result['time_step_schedule']
                if frame_stepper.split_rejected_interval:
                    intervals = list(frame_stepper.accepted_intervals)
                    if not schedule or schedule[-1].get('physical_intervals_s') != intervals:
                        schedule.append({'first_frame':frames, 'substeps_per_frame':count,
                                         'physical_intervals_s':intervals})
                elif not schedule or schedule[-1]['substeps_per_frame']!=count:
                    schedule.append({'first_frame':frames,'physical_dt':example.sim_dt,'substeps_per_frame':count})
            if original_surface is not None:
                original_surface.endpoint(frames + 1, example.state_0.particle_q, wp)
            positions[frames + 1] = example.state_0.particle_q.numpy()
            frames += 1
            timings.append(time.perf_counter() - start)
            display_state = original_surface.native if args.window and original_surface is not None else example.state_0
            running=live.present(display_state,example.sim_time)
            timing.complete(start)
            budget.observe()
            save_checkpoint = frames in args.state_frame or (args.state_interval and frames % args.state_interval == 0)
            if frames % 10 == 0 or save_checkpoint:
                positions.flush()
                persist()
            print(json.dumps({'frames':frames,'physical_seconds':frames*example.frame_dt,
                              'frame_compute_seconds':timings[-1],'wall_seconds':time.perf_counter()-began}),flush=True)
            if not running:
                if frames<args.frames:failure='Viewer closed before the requested timeline completed'
                break
            if save_checkpoint:save_state()
            if args.device.startswith('cuda'):
                remaining=(time.perf_counter()-start)*(1/args.duty_cycle-1)
                while remaining>0:delay=min(.25,remaining);time.sleep(delay);remaining-=delay
        if args.test_final and frames==args.frames:
            result['authored_final_check']='RUNNING'
            example.test_final();result['authored_final_check']='PASS'
    except KeyboardInterrupt:failure='Interrupted owned recording; saved prefix is not a complete-task qualification'
    except (RuntimeError,ValueError,AssertionError) as error:failure=repr(error)
    finally:
        positions.flush()
        if original_surface is not None:
            original_surface.positions.flush()
        live.close();viewer.close();precision.close()
        if bridge is not None:bridge.close()
    unchanged=all(torch.equal(v,network.state_dict()[k].detach().cpu()) for k,v in stored['model'].items())
    assert unchanged and calls=={'construct':0,'step':0}
    np.save(args.output/'final_particle_velocity.npy',example.state_0.particle_qd.numpy())
    if original_surface is not None:
        velocity = original_surface.reconstruct(example.state_0.particle_qd, wp)
        np.save(args.output/'refined_final_particle_velocity.npy', velocity.detach().cpu().numpy())
    result['final_controller_time']=float(example.t.numpy()[0])
    result['side_orientation_holds']=int(solver.oracle.self_query.side_orientation_holds) if hasattr(solver.oracle.self_query,'side_orientation_holds') else 0
    result.update(status='MODEL_RECORDING_COMPLETE' if frames==args.frames and failure is None else 'MODEL_RECORDING_INCOMPLETE',
        failure=failure,all_model_tensor_values_unchanged=unchanged,frame_compute_seconds=timings,
        static_sha256=digest(args.output/'static.npz'))
    terminal_diagnostic = frame_stepper.last_rejected_diagnostic if frame_stepper is not None else None
    if terminal_diagnostic is None:
        terminal_diagnostic = solver.last_diagnostic
    if failure and terminal_diagnostic is not None:
        def serial(value):
            if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
            if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [serial(v) for v in value]
            return value
        diagnostic_path=args.output/'terminal_solver_diagnostic.json'
        diagnostic_path.write_text(json.dumps(serial(terminal_diagnostic),indent=2)+'\n')
        result['terminal_solver_diagnostic']=str(diagnostic_path)
    persist();print(json.dumps({k:result[k] for k in ['status','frames','physical_seconds','failure','wall_seconds']},indent=2),flush=True)
    if failure or frames!=args.frames:raise SystemExit(1)


if __name__=='__main__':main()

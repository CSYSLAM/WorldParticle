"""Frozen shared-model Franka pinches and lifts one free cloth corner."""
import argparse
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
from wp_vbd.inference_policy import CLI_POLICIES,resolve_policy
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'model_releases/shared_vbd_v56_panel_flow/model.pt')
    p.add_argument('--execution-policy',choices=CLI_POLICIES,default='auto')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    p.add_argument('--neural-device', choices=('cuda:0',),
                   help='Run the shared backbone on CUDA with CPU collision and constraints')
    p.add_argument('--resident-neural-temporal', action='store_true',
                   help='Keep the shared latent and accepted temporal state on CUDA until the material readout')
    p.add_argument('--cpu-threads', type=int, default=1, help='Number of Torch intra-operation CPU threads')
    p.add_argument('--surface-witness-cpu-kernel', action='store_true',
                   help='Evaluate surface witness points and levers with the Warp CPU kernel')
    p.add_argument('--surface-witness-gpu-kernel', action='store_true',
                   help='Fuse surface witness point and lever evaluation in a CUDA kernel')
    p.add_argument('--articulated-pose-cpu-kernel', action='store_true',
                   help='Evaluate the driven pose chart and rigid witnesses with Warp CPU kernels')
    p.add_argument('--articulated-pose-graph', action='store_true',
                   help='Replay the learned proposal forward kinematics on CUDA')
    p.add_argument('--cpu-finite-self-contact-check', action='store_true',
                   help='Evaluate finite self-contact bounds with the Warp CPU kernel')
    p.add_argument('--frames', type=int, help='Defaults to the full control timeline')
    p.add_argument('--release-at',type=float,help='Optional motor-only opening phase after the lifted hold')
    p.add_argument('--release-duration',type=float,default=.3)
    p.add_argument('--grasp-style',choices=('overhead','side'),default='overhead')
    p.add_argument('--fold-profile',choices=('corner','edge'),default='edge')
    p.add_argument('--substeps', type=int, default=3)
    p.add_argument('--residual-constraint-coarse', action='store_true',
                   help='Apply the coupled joint constraint solve around each shared residual update')
    p.add_argument('--residual-rigid-curvature', action=argparse.BooleanOptionalAction, default=None,
                   help='Override the rotational contact curvature used by the residual solver')
    p.add_argument('--friction', type=float, default=2.)
    p.add_argument('--table-friction',type=float,help='Effective cloth/table coefficient; defaults to --friction')
    p.add_argument('--cloth-resolution',type=int,choices=(8,16,24,32),default=8)
    p.add_argument('--membrane-stiffness',type=float,default=300.)
    p.add_argument('--bending-stiffness',type=float,default=.0015)
    p.add_argument('--directional-bending',type=float,nargs=2,metavar=('AXIS_DEG','STIFFNESS'),
                   help='Set a bending stiffness along an axis of the flat rest sheet')
    p.add_argument('--membrane-damping',type=float,default=.03)
    p.add_argument('--bending-damping',type=float,default=.0002)
    p.add_argument('--rest-shape',choices=('folded','flat'),default='folded')
    p.add_argument('--geometry-only', action='store_true')
    p.add_argument('--window',action='store_true',help='Display accepted states while inference advances')
    p.add_argument('--batched-frame-readback',action='store_true',
                   help='Transfer saved frame fields together before the frame completes')
    p.add_argument('--controller-graph', action='store_true', help='Replay the authored target-only IK on CUDA')
    p.add_argument('--collision-graph', action='store_true', help='Replay the fixed native collision query on CUDA')
    p.add_argument('--compact-motion-budget', action='append', type=float, default=[],
                   help='Use a smaller collision envelope when forecast travel fits inside it')
    p.add_argument('--resident-static-structure', action='store_true',
                   help='Reuse versioned immutable scene fields across solver calls')
    p.add_argument('--compact-terminal-rows', action='store_true',
                   help='Calculate only terminal contact data needed to accept and report the step')
    p.add_argument('--backbone-graphs', action='store_true', help='Replay the shared neural backbone on CUDA')
    p.add_argument('--backbone-graph-capacity', type=int, default=3,
                   help='Maximum number of resident CUDA backbone graphs')
    p.add_argument('--kinematic-cache', action=argparse.BooleanOptionalAction, default=None,
                   help='Reuse pure contact and joint geometry within each accepted-step attempt')
    p.add_argument('--articulated-pose-cuda-kernel', action='store_true',
                   help='Evaluate the driven-tree pose chart in one CUDA launch')
    p.add_argument('--damp-shell-strain-rates', action='store_true',
                   help='Apply the configured material damping to the predicted shell motion')
    p.add_argument('--gpu-self-contact', action='store_true', help='Query self-contact candidates with the CUDA BVH')
    p.add_argument('--fused-self-contact-geometry', action='store_true',
                   help='Evaluate particle self-contact witnesses with fused CUDA kernels')
    p.add_argument('--gpu-finite-self-contact-check', action='store_true',
                   help='Check all finite-overlap self-contact rows with the CUDA witness kernel')
    p.add_argument('--reactive-contact', action='store_true',
                   help='Compose local robot and cloth contact repair with finite articulated reaction')
    p.add_argument('--reactive-cloth-prismatic-drives',action='store_true',
                   help='Apply measured cloth normal loads to the finger drives')
    p.add_argument('--soft-jaw-drive-overlap-m', type=float,
                   help='Apply cloth pressure beyond this depth to its two prismatic finger drives')
    p.add_argument('--balance-shell-jaw-pressure-m', type=float,
                   help='Limit material patch motion when balancing pressure between the two finger pads')
    p.add_argument('--inertial-port-all-phases',action='store_true',
                   help='Apply the learned response at eligible moving cloth contacts')
    p.add_argument('--reactive-articulated-surface-load',action='store_true',
                   help='Apply measured cloth normal loads through the full driven chain')
    p.add_argument('--coupled-shell-contact-load', action='store_true',
                   help='Apply normal contact compliance jointly to the shell and articulated drives')
    p.add_argument('--couple-shell-drive-repair', action='store_true',
                   help='Resolve shallow cloth overlap using coupled joint and particle motion')
    p.add_argument('--swept-table-contact',action='store_true',
                   help='Project cloth motion against the first hit on the fixed table box')
    p.add_argument('--project-passive-shell-momentum',action='store_true',
                   help='Limit unsupported bulk cloth acceleration during approach')
    p.add_argument('--stationary-shell-friction',action='store_true',
                   help='Apply the stationary contact friction bound to passive cloth momentum')
    p.add_argument('--bound-stationary-shell-support-load', action='store_true',
                   help='Limit stationary support momentum by measured compressive load')
    p.add_argument('--project-passive-shell-spin',action='store_true',
                   help='Limit unsupported changes in cloth angular momentum')
    p.add_argument('--bound-passive-shell-energy',action='store_true',
                   help='Limit unforced membrane and kinetic energy growth')
    p.add_argument('--step-scaled-shell-energy-tolerance', action='store_true',
                   help='Scale the shell energy allowance with the actual physical interval')
    p.add_argument('--bound-loaded-shell-energy',action='store_true',
                   help='Limit cloth energy growth by moving contact work')
    p.add_argument('--bound-shell-drive-work', action='store_true',
                   help='Limit cloth contact work by motor work and moving-body energy release')
    p.add_argument('--physical-shell-contact-work', action='store_true',
                   help='Use physical compression and net patch energy release in the shell work budget')
    p.add_argument('--bound-loaded-shell-vertical-transport', action='store_true',
                   help='Bound upward bulk motion by loaded lateral robot witnesses')
    p.add_argument('--bound-shell-endpoint-rates', action='store_true',
                   help='Allow energetically valid cloth poses and limit excess endpoint motion')
    p.add_argument('--dissipate-blocked-shell-deformation', action='store_true',
                   help='Damp internal endpoint rates if the shell energy guard blocks their transport')
    p.add_argument('--zero-unloaded-drive-bias', action='store_true',
                   help='Suppress learned drive drift when descendants have no measured contact')
    p.add_argument('--cloth-only-overlap-projection',action='store_true',
                   help='Resolve residual contacts using local cloth mobility after joint retraction')
    p.add_argument('--contact-repair-approach',type=float,default=5e-5,
                   help='Residual depth in metres eligible for additional local contact projection')
    p.add_argument('--learned-overlap-limit-m', type=float,
                   help='Bound additional overlap on each accepted learned contact ray')
    p.add_argument('--project-shell-contact-rates', action='store_true',
                   help='Damp closing motion at loaded cloth and robot contacts')
    p.add_argument('--project-shell-contact-friction', action='store_true',
                   help='Limit relative cloth slip at opposing loaded contacts')
    p.add_argument('--use-shell-grasp-normal-impulse', action='store_true',
                   help='Include the solved closing impulse in friction at opposing loaded cloth contacts')
    p.add_argument('--project-shell-contact-transport', action='store_true',
                   help='Apply loaded cloth friction to actual transport as well as terminal rates')
    p.add_argument('--shell-tangent-transport-spread', type=float, default=0.,
                   help='Share friction transport mobility with adjacent free cloth particles')
    p.add_argument('--paired-shell-tangent-traction', type=float, default=0.,
                   help='Share traction between opposing loaded jaws on the same stretched patch')
    p.add_argument('--predict-shell-grasp-transport', action='store_true',
                   help='Project cloth grasp transport before the energy and geometry checks')
    p.add_argument('--integrate-shell-grasp-friction', action='store_true',
                   help='Use the measured compression at both ends of a near-contact interval')
    p.add_argument('--swept-shell-grasp-friction', action='store_true',
                   help='Integrate the initial pinch load until separation during transport')
    p.add_argument('--shell-admission-crossing-depth-m', type=float,
                   help='Reject shell endpoints with deep nonadjacent triangle crossings')
    p.add_argument('--shell-crossing-transport-recovery', action='store_true',
                   help='Try local separation and shorter transport at a rejected crossing')
    p.add_argument('--final-self-contact-sweeps', type=int, choices=range(1, 17), default=0,
                   help='Reserve a bounded local projection for oriented self-overlap on the last ray')
    p.add_argument('--project-self-contact-rates', action='store_true',
                   help='Remove closing endpoint velocity at loaded cloth self-contacts')
    p.add_argument('--skip-consumed-self-contact-rays', action='store_true',
                   help='Skip remaining geometric trials after a self-contact proposal passes')
    p.add_argument('--initial-cloth-overlap-limit-m', type=float,
                   help='Reduce preexisting robot and cloth overlap before the first simulated step')
    p.add_argument('--overhead-pregrasp-opening-m', type=float, default=.0015,
                   help='Set the initial overhead finger opening before the authored close ramp')
    p.add_argument('--retry-near-shell-overlap-m', type=float,
                   help='Retry the closest admissible material pose with local cloth mobility')
    p.add_argument('--maximum-direct-substeps', type=int, default=2,
                   help='Bound the learned substeps per adaptive interval')
    p.add_argument('--finer-shell-grasp-travel-m', type=float,
                   help='Subdivide a coarse step when the grasp contacts are approaching quickly')
    p.add_argument('--coarse-held-cloth', action='store_true',
                   help='Allow one guarded frame step when the raised cloth and its jaws are moving slowly')
    p.add_argument('--shell-minimum-area-ratio', type=float,
                   help='Apply a bounded correction to extreme shell triangle collapse')
    p.add_argument('--shell-principal-stretch-limit',type=float,
                   help='Apply a bounded correction to excessive in-plane stretch')
    p.add_argument('--warp-shell-principal-projection', action='store_true',
                   help='Run principal-strain projections without per-sweep host synchronization')
    p.add_argument('--warp-shell-principal-graph', action='store_true',
                   help='Replay bounded Warp principal stretch sweeps as a CUDA graph')
    p.add_argument('--warp-local-self-contact-repair', action='store_true',
                   help='Project local contact repairs in resident CUDA sweeps')
    p.add_argument('--shell-admission-maximum-stretch', type=float,
                   help='Reject accepted-state candidates that exceed this principal stretch')
    p.add_argument('--couple-shell-strain-repair', action='store_true',
                   help='Recheck and limit in-plane strain during local jaw overlap repair')
    p.add_argument('--surface-tangent-gpu-search', action='store_true',
                   help='Use the CUDA search for accepted surface contact history')
    p.add_argument('--record-substeps',action='store_true',help='Diagnostic GPU buffer of each requested substep; transferred once when saving')
    p.add_argument('--compact-surface-tangent-history', action='store_true',
                   help='Match loaded rows and retain only nonzero tangential forces')
    p.add_argument('--surface-tangent-history-capacity', type=int, default=8192,
                   help='Reserve accepted tangent witnesses for dense robot and cloth contacts')
    p.add_argument('--deterministic-algorithms',action=argparse.BooleanOptionalAction,default=None,
                   help='Explicit Torch reduction arithmetic for reproducibility comparisons')
    p.add_argument('--self-contact',action='store_true',help='Enable the composed cloth self-contact and ideal gripper mimic path')
    p.add_argument('--self-contact-topology-rings',type=int,choices=(1,2,3),default=2,
                   help='Self-contact exclusion rings; 1 retains only shared-vertex exclusion, 2 preserves the original Newton default')
    p.add_argument('--local-self-contact-guard',action='store_true',
                   help='Restore local candidates only for bounded repair/path checks; preserve original forces and neural relations')
    p.add_argument('--persistent-self-sides',action=argparse.BooleanOptionalAction,default=False,
                   help='Retain accepted interior self-contact sides across finite overlap; same mechanism as the original twist recorder')
    p.add_argument('--disable-learning',action='store_true',
                   help='Matched physical-round ablation; never labeled or rendered as neural inference')
    p.add_argument('--shared-material-correction',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--omit-final-material-correction',action='store_true',help='Ablation: omit only the final learned-stage material correction')
    p.add_argument('--analytic-predictor-rounds',type=int,choices=(0,1,2,3),help='Override analytic prefix budget for controlled experiments')
    p.add_argument('--tangent-support-scale', type=float, default=64.)
    p.add_argument('--terminal-velocity', action=argparse.BooleanOptionalAction, default=True,
                   help='Use the frozen endpoint-velocity readout; disable for matched diagnosis')
    a = p.parse_args()
    if a.cpu_threads < 1:
        p.error('Use a positive CPU thread count')
    if ((a.surface_witness_cpu_kernel or a.articulated_pose_cpu_kernel)
            and (a.device != 'cpu' or a.geometry_only)):
        p.error('The witness and pose CPU kernels require learned inference with CPU physics')
    if a.surface_witness_gpu_kernel and (a.device != 'cuda:0' or a.geometry_only):
        p.error('The CUDA surface witness kernel requires learned inference with CUDA physics')
    if not 0. < a.contact_repair_approach <= .001:
        p.error('The contact projection approach must lie in (0, 0.001] m')
    if a.initial_cloth_overlap_limit_m is not None and not 0. < a.initial_cloth_overlap_limit_m <= .002:
        p.error('Use an initial overlap limit in (0, 0.002] m')
    if a.retry_near_shell_overlap_m is not None and (
            not a.reactive_contact or not 0. < a.retry_near_shell_overlap_m <= .001):
        p.error('A shell retry requires reactive contact and a residual depth in (0, 0.001] m')
    if a.project_shell_contact_rates and not a.reactive_contact:
        p.error('Shell contact rate projection requires reactive contact inference')
    if a.project_shell_contact_friction and not a.project_shell_contact_rates:
        p.error('Shell friction projection requires the normal contact rate projection')
    if a.use_shell_grasp_normal_impulse and not a.project_shell_contact_friction:
        p.error('The solved normal impulse is used by the shell friction projection')
    if a.project_shell_contact_transport and not a.project_shell_contact_friction:
        p.error('Shell transport projection requires loaded contact friction')
    if not 0. <= a.shell_tangent_transport_spread <= .5 or (
            a.shell_tangent_transport_spread and not a.project_shell_contact_transport):
        p.error('Shell tangent spread must be between zero and one half and requires transport projection')
    if not 0. <= a.paired_shell_tangent_traction <= .5 or (a.paired_shell_tangent_traction and (
            not a.project_shell_contact_transport or a.shell_tangent_transport_spread)):
        p.error('Paired traction requires shell transport projection and an exclusive blend between zero and one half')
    if a.predict_shell_grasp_transport and not a.project_shell_contact_transport:
        p.error('Proposal-time grasp transport requires the cloth transport projection')
    if a.integrate_shell_grasp_friction and not a.project_shell_contact_friction:
        p.error('Integrated shell friction requires loaded shell contact friction')
    if a.swept_shell_grasp_friction and (not a.project_shell_contact_transport or a.integrate_shell_grasp_friction):
        p.error('Swept pinch friction requires transport projection and uses its own load integration')
    if a.shell_admission_crossing_depth_m is not None and (
            not a.self_contact or not 0. <= a.shell_admission_crossing_depth_m <= .004):
        p.error('Shell crossing admission requires self-contact and a depth between 0 and 0.004 m')
    if a.shell_crossing_transport_recovery and a.shell_admission_crossing_depth_m is None:
        p.error('Shell crossing recovery requires a crossing depth limit')
    if a.final_self_contact_sweeps and a.shell_admission_crossing_depth_m is None:
        p.error('Final self-contact repair requires a crossing depth limit')
    if (a.project_self_contact_rates or a.skip_consumed_self_contact_rays) and not a.self_contact:
        p.error('These execution options require cloth self-contact')
    if a.bound_shell_endpoint_rates and not a.bound_passive_shell_energy:
        p.error('Shell endpoint rate bounds require passive energy bounds')
    if a.dissipate_blocked_shell_deformation and not a.bound_passive_shell_energy:
        p.error('Blocked shell deformation requires the passive shell energy guard')
    if a.soft_jaw_drive_overlap_m is not None and (
            not a.reactive_contact or not 0. < a.soft_jaw_drive_overlap_m < .005):
        p.error('Cloth jaw reaction needs reactive contact and a depth in (0, 0.005) m')
    if a.balance_shell_jaw_pressure_m is not None and (
            not a.project_shell_contact_transport or not 0. < a.balance_shell_jaw_pressure_m < .001):
        p.error('Jaw pressure balance requires cloth transport projection and a shift below 0.001 m')
    if a.stationary_shell_friction and not a.project_passive_shell_momentum:
        p.error('Stationary shell friction requires passive shell momentum support')
    if a.project_passive_shell_spin and not a.project_passive_shell_momentum:
        p.error('Shell spin projection requires passive shell momentum support')
    if a.bound_passive_shell_energy and not a.project_passive_shell_momentum:
        p.error('The passive energy bound requires passive shell momentum support')
    if a.bound_stationary_shell_support_load and not a.project_passive_shell_momentum:
        p.error('The stationary load bound requires passive shell momentum support')
    if a.step_scaled_shell_energy_tolerance and not a.bound_passive_shell_energy:
        p.error('The step-scaled tolerance requires the passive shell energy bound')
    if a.bound_loaded_shell_energy and not a.bound_passive_shell_energy:
        p.error('The loaded energy bound requires the passive shell energy bound')
    if a.bound_shell_drive_work and not (a.bound_loaded_shell_energy and a.reactive_articulated_surface_load):
        p.error('The drive work bound requires loaded shell energy and reactive articulated surface loads')
    if a.physical_shell_contact_work and not a.bound_shell_drive_work:
        p.error('Physical compression work requires the shell drive work budget')
    if a.coupled_shell_contact_load and not a.reactive_articulated_surface_load:
        p.error('Coupled shell contact load requires reactive articulated surface loads')
    if a.bound_loaded_shell_vertical_transport and not a.bound_loaded_shell_energy:
        p.error('Loaded vertical transport requires the loaded shell energy path')
    if a.maximum_direct_substeps < 2:
        p.error('Allow at least two direct substeps')
    if a.surface_tangent_history_capacity < 1:
        p.error('Surface tangent history needs a positive capacity')
    if a.shell_minimum_area_ratio is not None and not 0. < a.shell_minimum_area_ratio <= 1.:
        p.error('Use a shell area ratio in (0, 1]')
    if a.shell_principal_stretch_limit is not None and not 1. < a.shell_principal_stretch_limit < float('inf'):
        p.error('Use a finite principal stretch limit greater than one')
    if a.shell_admission_maximum_stretch is not None and not 1. < a.shell_admission_maximum_stretch < float('inf'):
        p.error('Use a finite terminal principal stretch limit greater than one')
    if a.couple_shell_strain_repair and (not a.reactive_contact or a.shell_principal_stretch_limit is None):
        p.error('Coupled strain repair requires reactive contact and a principal stretch limit')
    if a.neural_device and (a.device != 'cpu' or a.geometry_only or a.disable_learning):
        p.error('A separate neural device requires CPU physics and learned inference')
    if a.resident_neural_temporal and not a.neural_device:
        p.error('Resident temporal state requires a separate CUDA neural device')
    if a.couple_shell_drive_repair and (not a.reactive_contact or not a.reactive_articulated_surface_load
                                       or a.retry_near_shell_overlap_m is None):
        p.error('Coupled shell and drive repair needs reactive contact and a shallow overlap margin')
    inference_device = a.neural_device or ('cpu' if a.geometry_only else a.device)
    if ((a.controller_graph or a.collision_graph or a.articulated_pose_graph or a.articulated_pose_cuda_kernel
         or a.gpu_self_contact or a.surface_tangent_gpu_search
         or a.fused_self_contact_geometry or a.gpu_finite_self_contact_check or a.warp_shell_principal_projection
         or a.warp_local_self_contact_repair)
            and (a.geometry_only or a.device != 'cuda:0')):
        p.error('Device graph replay and shell geometry optimizations require CUDA physics')
    if a.warp_shell_principal_graph and (not a.warp_shell_principal_projection
                                        or a.shell_principal_stretch_limit is None):
        p.error('Principal stretch graph replay requires the CUDA maximum-stretch projection')
    if a.backbone_graphs and inference_device != 'cuda:0':
        p.error('Backbone graphs require CUDA inference')
    if not 1 <= a.backbone_graph_capacity <= 16:
        p.error('Backbone graph capacity must be between 1 and 16')
    if (a.gpu_self_contact or a.fused_self_contact_geometry or a.gpu_finite_self_contact_check) and not a.self_contact:
        p.error('Device self-contact requires the self-contact model path')
    if a.cpu_finite_self_contact_check and (a.device != 'cpu' or a.geometry_only or not a.self_contact):
        p.error('CPU Warp self-contact checks require a CPU physics rollout with self-contact')
    a.execution_policy=resolve_policy(a.execution_policy,scene='cloth',device='cpu' if a.geometry_only else a.device)
    if (a.frames is not None and a.frames < 1) or a.substeps < 1:
        p.error('Positive frames and substeps required')
    motion_budget = .012
    if any(not 0. < budget < motion_budget for budget in a.compact_motion_budget):
        p.error('Compact collision envelopes must lie inside the primary motion budget')
    if a.finer_shell_grasp_travel_m is not None and (
            a.substeps != 1 or not a.reactive_contact or not 0. < a.finer_shell_grasp_travel_m < motion_budget):
        p.error('Grasp step refinement requires reactive contact and one nominal step per frame')
    if a.coarse_held_cloth and (a.substeps != 2 or not a.reactive_contact or a.geometry_only
                               or a.release_at is not None or a.soft_jaw_drive_overlap_m is None):
        p.error('Coarse hold requires a reactive two-step grasp with measured jaw loads and a continuous hold')
    if a.learned_overlap_limit_m is not None and not 0. < a.learned_overlap_limit_m < motion_budget:
        p.error('Use a positive overlap limit smaller than the collision motion budget')
    if a.release_at is not None and (not math.isfinite(a.release_at) or a.release_at<2
            or not math.isfinite(a.release_duration) or a.release_duration<=0
            or a.frames is None or a.frames/60<=a.release_at+a.release_duration+.2):
        p.error('Release requires explicit frames covering a lifted hold, opening and at least0.2seconds after opening')
    if a.persistent_self_sides and not a.self_contact:p.error('Persistent self sides require --self-contact')
    if a.self_contact_topology_rings!=2 and not a.self_contact:p.error('Self-contact topology requires --self-contact')
    if a.local_self_contact_guard and not a.self_contact:p.error('Local self-contact guard requires --self-contact')
    if a.local_self_contact_guard and not a.persistent_self_sides:p.error('Local self-contact guard requires --persistent-self-sides')
    a.output = a.output.expanduser().resolve()
    if (a.output / 'run.json').exists():
        raise FileExistsError(a.output)
    from wp_vbd.newton_source import activate_newton_source, source_record
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(inference_device, ROOT)
    a.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.franka_cloth_corner_scene import build, controller, command, DURATION, TABLE_TOP, TABLE_BOUNDS, TOOL_OFFSET
    from wp_vbd.w1_table_clearance import TableClearance
    torch.set_num_threads(a.cpu_threads)
    torch.use_deterministic_algorithms(True if a.deterministic_algorithms is None else a.deterministic_algorithms)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    device = 'cpu' if a.geometry_only else a.device
    wp.set_device(device)
    if device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    options = dict(iterations=10, integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=a.self_contact, rigid_joint_linear_ke=1e5,
        rigid_joint_angular_ke=1e5, rigid_joint_linear_kd=0., rigid_joint_angular_kd=0.,
        rigid_body_contact_buffer_size=64, rigid_body_particle_contact_buffer_size=256)
    if a.self_contact:options.update(particle_self_contact_margin=.002,particle_self_contact_gap=.0015,
        particle_topological_contact_filter_threshold=a.self_contact_topology_rings,
        particle_vertex_contact_buffer_size=64,particle_edge_contact_buffer_size=128)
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
    e = build(wp, newton, device=device, substeps=a.substeps, friction=a.friction,
        grasp_style=a.grasp_style,fold_profile=a.fold_profile,resolution=a.cloth_resolution,
        rest_shape=a.rest_shape,membrane=a.membrane_stiffness,bending=a.bending_stiffness,
        table_friction=a.table_friction,membrane_damping=a.membrane_damping,bending_damping=a.bending_damping,
        directional_bending=a.directional_bending,overhead_opening=a.overhead_pregrasp_opening_m)
    if a.controller_graph:
        from wp_vbd.franka_vbd_scene import enable_controller_graph
        enable_controller_graph(e, wp)
    if a.frames is None:a.frames=round(e.duration*60)
    clearance = TableClearance(e.model, payload_id=-999, bounds=TABLE_BOUNDS, top=TABLE_TOP)
    positions, velocities, bodies, body_velocities, times, targets, phases, gaps = [], [], [], [], [], [], [], []
    substep_x,substep_v,substep_time=[],[],[]
    def record_substep(now):
        if a.record_substeps:
            substep_x.append(wp.to_torch(e.state_0.particle_q).detach().clone())
            substep_v.append(wp.to_torch(e.state_0.particle_qd).detach().clone())
            substep_time.append(float(now))
    nn_calls = 0
    network = solver = scene = None
    backbone_replay = None
    neural_bridge = None
    temporal_bridge = None
    completed = 0
    coarse_hold_frames = 0
    initial_overlap_repair = None
    begin = time.perf_counter()
    from wp_vbd.frame_timing import FrameTiming
    from wp_vbd.frame_readback import FrameReadback
    timing=FrameTiming(inference_device,live=a.window)
    readback = FrameReadback(wp, device if a.batched_frame_readback else 'cpu')
    def record(now):
        x, v, pose, rate, target = readback(e.state_0.particle_q, e.state_0.particle_qd,
                                            e.state_0.body_q, e.state_0.body_qd, e.control.joint_target_q)
        positions.append(x)
        velocities.append(v)
        bodies.append(pose)
        body_velocities.append(rate)
        times.append(float(now))
        targets.append(target)
    def save():
        tmp = a.output / 'trajectory.tmp'
        diagnostic={}
        if substep_x:
            diagnostic=dict(substep_particle_position=torch.stack(substep_x).cpu().numpy(),
                substep_particle_velocity=torch.stack(substep_v).cpu().numpy(),substep_physical_time=substep_time)
        with tmp.open('wb') as file:
            np.savez_compressed(file, particle_position=positions, particle_velocity=velocities,
                body_pose=bodies, body_velocity=body_velocities, physical_time=times,
                motor_target=targets, phase=phases, faces=e.model.tri_indices.numpy(),
                particle_rest=e.model.particle_q.numpy(), particle_material_rest=e.material_rest,
                corner_id=e.corner_id, patch_ids=e.patch_ids,particle_mass=e.model.particle_mass.numpy(),**diagnostic)
        tmp.replace(a.output / 'trajectory.npz')
    def plain(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, np.generic):
            return value.item()
        return str(value)
    def report(status, failure=None):
        # Clearance uses only copied poses for the audit. All state copies
        # required by the recorder stay inside each measured frame.
        gaps.extend(dict(time=times[i], **clearance.measure(bodies[i])) for i in range(len(gaps), len(times)))
        result = dict(execution_policy=a.execution_policy,status=status, scene='research.franka_cloth_corner',
            mode='asset_geometry_preview' if a.geometry_only else ('physical_only_diagnostic' if a.disable_learning else 'shared_network_inference'),
            learning_enabled=bool(not a.disable_learning and not a.geometry_only),
            robot_asset='franka_emika_panda/fr3_franka_hand.urdf',
            grasp_style=a.grasp_style,authored_duration_s=e.duration,
            fold_profile=a.fold_profile,
            terminal_velocity_enabled=bool(a.terminal_velocity and not a.geometry_only and not a.disable_learning),
            diagnostic_substep_recording=a.record_substeps,
            newton_source=source_record(), device=device,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            checkpoint=None if a.geometry_only else str(a.checkpoint.resolve()),
            checkpoint_sha256=None if a.geometry_only else checkpoint_sha,
            checkpoint_step=None if a.geometry_only else stored['step'],
            model_architecture=None if network is None else network.architecture_id,
            residual_constraint_coarse=bool(network is not None and network.config.get('residual_constraint_coarse', False)),
            residual_rigid_geometric_metric=bool(network is not None and network.config.get('residual_rigid_geometric_metric')),
            frames_completed=completed, frames_requested=a.frames, physical_seconds=times[-1] if times else 0.,
            release_control=None if a.release_at is None else dict(start_time_s=a.release_at,
                duration_s=a.release_duration,closed_motor_target_m=.0003,open_motor_target_m=.025,
                physical_motor_targets_only=True),
            physical_dt=e.sim_dt, substeps=a.substeps,
            coarse_held_cloth=a.coarse_held_cloth, coarse_hold_frames=coarse_hold_frames,
            coarse_grasp_subdivisions=0 if solver is None else solver.scene.metadata.get('coarse_grasp_subdivisions', 0),
            finer_shell_grasp_travel_m=a.finer_shell_grasp_travel_m,
            physical_substeps=0 if solver is None else solver.steps, nn_backbone_calls=nn_calls,
            wall_seconds=time.perf_counter()-begin, frame_timing=timing.report(), forbidden_solver_calls=forbidden_calls,
            controller_graph_replay=a.controller_graph,
            kinematic_cache=getattr(network, 'last_kinematics_cache', None) if solver is not None else None,
            batched_frame_readback=a.batched_frame_readback,
            collision_graph_captured=bool(solver is not None and solver.oracle.collision_graph is not None),
            backbone_graph_replay=backbone_replay.report() if backbone_replay is not None else None,
            neural_device_bridge=neural_bridge.report() if neural_bridge is not None else None,
            temporal_device_bridge=temporal_bridge.report() if temporal_bridge is not None else None,
            surface_tangent_gpu_search=a.surface_tangent_gpu_search,
            surface_witness_cpu_kernel=a.surface_witness_cpu_kernel,
            surface_witness_gpu_kernel=a.surface_witness_gpu_kernel,
            articulated_pose_cpu_kernel=a.articulated_pose_cpu_kernel,
            articulated_pose_graph=a.articulated_pose_graph,
            articulated_pose_cuda_kernel=a.articulated_pose_cuda_kernel,
            damp_shell_strain_rates=a.damp_shell_strain_rates,
            articulated_pose_graphs_captured=len(
                (getattr(getattr(solver, 'scene', None), '_direct_drive_tree', None) or {}).get('pose_replay', {})),
            cpu_threads=a.cpu_threads,
            surface_tangent_history_capacity=a.surface_tangent_history_capacity,
            compact_surface_tangent_history=a.compact_surface_tangent_history,
            compact_motion_budgets_m=a.compact_motion_budget,
            resident_static_structure=a.resident_static_structure,
            compact_surface_terminal_rows=a.compact_terminal_rows,
            self_contact_broad_phase=('gpu_bvh' if a.gpu_self_contact else 'kdtree') if a.self_contact else None,
            fused_self_contact_geometry=a.fused_self_contact_geometry,
            gpu_finite_self_contact_check=a.gpu_finite_self_contact_check,
            cpu_finite_self_contact_check=a.cpu_finite_self_contact_check,
            teacher_trajectory_reads=0, new_optimizer_updates=0,
            analytic_predictor_rounds=(None if network is None else 0 if network.config.get('direct_inertial_prediction')
                                       else network.config.get('analytic_predictor_rounds', 0)),
            model_unroll=None if network is None else network.config.get('unroll'),
            analytic_elastic_postsolve=False if network is None else network.config.get('analytic_elastic_postsolve', False),
            persistent_self_contact_sides=a.persistent_self_sides,
            local_self_contact_guard=a.local_self_contact_guard,
            reactive_contact=a.reactive_contact,
            reactive_cloth_prismatic_drives=a.reactive_cloth_prismatic_drives,
            soft_jaw_drive_overlap_m=a.soft_jaw_drive_overlap_m,
            balance_shell_jaw_pressure_m=a.balance_shell_jaw_pressure_m,
            inertial_port_all_phases=a.inertial_port_all_phases,
            reactive_articulated_surface_load=a.reactive_articulated_surface_load,
            coupled_shell_contact_load=a.coupled_shell_contact_load,
            couple_shell_drive_repair=a.couple_shell_drive_repair,
            swept_table_contact=a.swept_table_contact,
            project_passive_shell_momentum=a.project_passive_shell_momentum,
            stationary_shell_friction=a.stationary_shell_friction,
            bound_stationary_shell_support_load=a.bound_stationary_shell_support_load,
            project_passive_shell_spin=a.project_passive_shell_spin,
            bound_passive_shell_energy=a.bound_passive_shell_energy,
            step_scaled_shell_energy_tolerance=a.step_scaled_shell_energy_tolerance,
            bound_loaded_shell_energy=a.bound_loaded_shell_energy,
            bound_shell_drive_work=a.bound_shell_drive_work,
            physical_shell_contact_work=a.physical_shell_contact_work,
            bound_loaded_shell_vertical_transport=a.bound_loaded_shell_vertical_transport,
            bound_shell_endpoint_rates=a.bound_shell_endpoint_rates,
            dissipate_blocked_shell_deformation=a.dissipate_blocked_shell_deformation,
            zero_unloaded_drive_bias=a.zero_unloaded_drive_bias,
            cloth_only_overlap_projection=a.cloth_only_overlap_projection,
            contact_repair_approach_m=a.contact_repair_approach,
            learned_overlap_limit_m=a.learned_overlap_limit_m,
            project_shell_contact_rates=a.project_shell_contact_rates,
            project_shell_contact_friction=a.project_shell_contact_friction,
            project_shell_contact_transport=a.project_shell_contact_transport,
            shell_tangent_transport_spread=a.shell_tangent_transport_spread,
            paired_shell_tangent_traction=a.paired_shell_tangent_traction,
            predict_shell_grasp_transport=a.predict_shell_grasp_transport,
            integrate_shell_grasp_friction=a.integrate_shell_grasp_friction,
            swept_shell_grasp_friction=a.swept_shell_grasp_friction,
            use_shell_grasp_normal_impulse=a.use_shell_grasp_normal_impulse,
            shell_admission_crossing_depth_m=a.shell_admission_crossing_depth_m,
            shell_crossing_transport_recovery=a.shell_crossing_transport_recovery,
            final_self_contact_sweeps=a.final_self_contact_sweeps,
            project_self_contact_rates=a.project_self_contact_rates,
            skip_consumed_self_contact_rays=a.skip_consumed_self_contact_rays,
            initial_overlap_repair=initial_overlap_repair,
            retry_near_shell_overlap_m=a.retry_near_shell_overlap_m,
            maximum_direct_substeps=a.maximum_direct_substeps,
            shell_minimum_area_ratio=a.shell_minimum_area_ratio,
            shell_principal_stretch_limit=a.shell_principal_stretch_limit,
            warp_shell_principal_projection=a.warp_shell_principal_projection,
            warp_shell_principal_graph=(
                {'replays': getattr(scene, 'warp_shell_principal_graph_replays', 0),
                 'capture_error': getattr(scene, 'warp_shell_principal_graph_error', None)}
                if a.warp_shell_principal_graph else None),
            warp_local_self_contact_repair=a.warp_local_self_contact_repair,
            shell_admission_maximum_stretch=a.shell_admission_maximum_stretch,
            couple_shell_strain_repair=a.couple_shell_strain_repair,
            surface_legacy_scale=getattr(getattr(network, 'direct_response', None), 'surface_legacy_scale', None),
            surface_residual_contact_mode=getattr(getattr(network, 'direct_response', None), 'surface_residual_contact_mode', None),
            adaptive_retries=0 if solver is None else solver.adaptive_retries,
            adaptive_recovery_modes={} if solver is None else solver.adaptive_recovery_counts,
            adaptive_response_rounds=0 if solver is None else solver.adaptive_network_rounds,
            adaptive_min_accepted_dt_s=None if solver is None else solver.adaptive_min_accepted_dt,
            full_authored_timeline_recorded=bool(not a.geometry_only and times and times[-1]>=e.duration-1e-8),
            particle_count=e.model.particle_count, triangle_count=e.model.tri_count,
            corner_id=e.corner_id, grasp_patch_ids=e.patch_ids.tolist(),
            minimum_robot_visual_table_clearance_m=min((g['minimum_robot_visual_table_clearance_m'] for g in gaps if g['minimum_robot_visual_table_clearance_m'] is not None), default=None),
            physical_parameters=dict(friction=a.friction, membrane_stiffness=a.membrane_stiffness,
                membrane_damping=a.membrane_damping,bending_damping=a.bending_damping,
                bending_stiffness=a.bending_stiffness,cloth_resolution=a.cloth_resolution,rest_shape=a.rest_shape,
                directional_bending=a.directional_bending,
                table_contact_friction=a.friction if a.table_friction is None else a.table_friction,
                total_cloth_mass_kg=float(e.model.particle_mass.numpy().sum()),
                soft_tangent_support_scale=a.tangent_support_scale, cloth_fixed_particles=0,
                initial_edge_fold_width_m=.0225 if a.grasp_style=='overhead' else 0.,
                overhead_pregrasp_opening_m=a.overhead_pregrasp_opening_m,
                robot_motor_targets_only=True, cloth_attachments=0, cloth_self_contact=a.self_contact, table_height_m=TABLE_TOP),
            solver_configuration=configuration,
            scope=('Dynamic FR3, free square cloth, frictional single-corner pinch. No pins, attachments, native dynamics, teacher trajectory or runtime cloth pose override. particle_rest is the initial pose; particle_material_rest stores the stress-free sheet geometry. '
                   +('Cloth self-contact is enabled.' if a.self_contact else 'Cloth self-contact is disabled.')),
            failure=failure)
        from wp_vbd.shared_material_correction import statistics as material_statistics
        result['material_correction']=material_statistics(network)
        if scene is not None and a.paired_shell_tangent_traction:
            result['paired_shell_traction_intervals'] = scene.metadata.get('paired_shell_traction_intervals', 0)
        tmp = a.output / 'run.tmp'
        cache=getattr(scene,'_response_index_workspace',None)
        if cache is not None:result['response_index_cache']=cache.report()
        from wp_vbd.diagnostic_io import to_plain
        tmp.write_text(json.dumps(to_plain(result), ensure_ascii=False, indent=2, default=plain)+'\n')
        tmp.replace(a.output / 'run.json')
    record(0.)
    record_substep(0.)
    if a.geometry_only:
        for now in np.linspace(0., e.duration, 105)[1:]:
            controller(e, float(now), wp,release_at=a.release_at,release_duration=a.release_duration)
            q=e.model.joint_q.numpy()
            q[:9]=e.control.joint_target_q.numpy()[:9]
            newton.eval_fk(e.model, wp.array(q, dtype=wp.float32, device='cpu'), e.model.joint_qd, e.state_0)
            record(now)
        completed=len(times)-1
        save()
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
            p.error('The coupled joint constraint solve requires a shared residual optimizer checkpoint')
        config['residual_constraint_coarse'] = True
    if a.residual_rigid_curvature is not None:
        if not config.get('residual_optimizer'):
            p.error('A rotational curvature override requires a shared residual optimizer checkpoint')
        config['residual_rigid_geometric_metric'] = a.residual_rigid_curvature
    config.update(mimic_metric_tangent=True, contact_aware_warm_start=True, periodic_bending=True)
    from wp_vbd.inference_policy import configure
    from wp_vbd.shared_material_correction import apply_override
    apply_override(config,a.shared_material_correction,omit=a.omit_final_material_correction)
    if a.analytic_predictor_rounds is not None:config['analytic_predictor_rounds']=a.analytic_predictor_rounds
    config=configure(config,a.execution_policy)
    if a.kinematic_cache is not None:
        config['inference_kinematics_cache'] = a.kinematic_cache
    if a.resident_static_structure:
        config['resident_static_structure'] = True
    if a.inertial_port_all_phases:
        if not (config.get('direct_inertial_prediction') and config.get('inertial_contact_port_readout')):
            p.error('Moving cloth port response requires a trained inertial contact readout')
        config['inertial_contact_port_all_phases'] = True
    if a.reactive_contact and not (config.get('direct_inertial_prediction') and config.get('inertial_coupled_readout')):
        p.error('Reactive contact repair requires coupled inertial dynamics')
    network=MixedSolver(config).to(device).eval()
    network.load_state_dict(stored['model'], strict=True)
    if a.neural_device:
        from wp_vbd.neural_device_bridge import BackboneDeviceBridge
        backbone = network.protected_response.hierarchy
        neural_bridge = BackboneDeviceBridge(
            backbone, inference_device, capture=a.backbone_graphs, graph_capacity=a.backbone_graph_capacity)
        backbone._backbone_replay = neural_bridge
        if a.resident_neural_temporal:
            from wp_vbd.neural_device_bridge import TemporalDeviceBridge

            temporal = network.direct_response.temporal if network.direct_response is not None else None
            if temporal is None:
                p.error('Resident temporal state requires a checkpoint with the temporal readout')
            temporal_bridge = TemporalDeviceBridge(temporal, inference_device, capture=a.backbone_graphs,
                                                   resident_history=True)
            temporal.cuda_replay = temporal_bridge
            temporal.retain_spatial_latent = True
    elif a.backbone_graphs:
        from wp_vbd.neural_cuda_graph import BackboneReplay
        backbone = network.protected_response.hierarchy
        backbone_replay = BackboneReplay(
            backbone, maximum_entries=a.backbone_graph_capacity, row_bucket=64, allow_mixed=True)
        backbone._backbone_replay = backbone_replay
    if not a.terminal_velocity or a.disable_learning:network.terminal_velocity=None
    if a.self_contact:
        from wp_vbd.self_contact_scene import export_model as export_self
        from wp_vbd.self_contact_runtime import SelfContactExampleSolver
        scene=export_self(e.model,configuration,'research.franka_cloth_corner',newton,e.sim_dt,device,
            motion_budget=motion_budget,full_surface=True,allow_mimic=True,
            broad_phase='gpu_bvh' if a.gpu_self_contact else 'kdtree',max_rows=200000)
    else:scene=export_model(e.model, configuration, 'research.franka_cloth_corner', newton, e.sim_dt, device)
    scene.metadata.update(detection_motion_budget=motion_budget, bounded_motion_forecast_target_only=True,
        local_self_contact_guard=a.local_self_contact_guard,
        fused_self_contact_geometry=a.fused_self_contact_geometry,
        gpu_finite_self_contact_check=a.gpu_finite_self_contact_check,
        cpu_finite_self_contact_check=a.cpu_finite_self_contact_check,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',
        articulation_material_motion_modes=True, independent_object_motion_modes=True,
        soft_tangent_support_scale=a.tangent_support_scale, force_aware_material_anticipation=True,
        compact_numerical_diagnostics=True, repair_native_mimic_roundoff=True,
        surface_tangent_memory=True, surface_tangent_history_capacity=a.surface_tangent_history_capacity,
        record_grasp_forces=True)
    scene.metadata['surface_tangent_gpu_search']=a.surface_tangent_gpu_search
    scene.metadata['compact_surface_tangent_history']=a.compact_surface_tangent_history
    scene.metadata['surface_witness_cpu_kernel']=a.surface_witness_cpu_kernel
    scene.metadata['surface_witness_gpu_kernel']=a.surface_witness_gpu_kernel
    scene.metadata['articulated_pose_cpu_kernel']=a.articulated_pose_cpu_kernel
    scene.metadata['articulated_pose_cuda_kernel']=a.articulated_pose_cuda_kernel
    scene.metadata['damp_shell_strain_rates']=a.damp_shell_strain_rates
    scene.metadata['articulated_pose_graph']=a.articulated_pose_graph
    if a.compact_terminal_rows:
        scene.metadata['compact_surface_terminal_rows'] = True
    scene.metadata['coupled_surface_overlap_repair']=a.reactive_contact
    scene.metadata['contact_repair_approach_m']=a.contact_repair_approach
    scene.metadata['retry_near_shell_overlap_m']=a.retry_near_shell_overlap_m
    scene.metadata['repair_articulated_contact']=a.reactive_contact
    scene.metadata['reactive_surface_load']=a.reactive_cloth_prismatic_drives or a.reactive_articulated_surface_load
    scene.metadata['reactive_articulated_surface_load']=a.reactive_articulated_surface_load
    scene.metadata['coupled_shell_contact_load']=a.coupled_shell_contact_load
    if (a.soft_jaw_drive_overlap_m is not None or a.balance_shell_jaw_pressure_m is not None
            or a.paired_shell_tangent_traction):
        fingers = [i for i, label in enumerate(e.model.body_label) if 'finger' in label]
        if len(fingers) != 2:
            raise ValueError('Expected two finger drivers in the authored cloth scene')
        scene.soft_jaw_drive_owners = torch.tensor(fingers, device=scene.device) + e.model.particle_count
        scene.metadata['soft_jaw_drive_overlap_m'] = a.soft_jaw_drive_overlap_m
        scene.metadata['balance_shell_jaw_pressure_m'] = a.balance_shell_jaw_pressure_m
    scene.metadata['use_explicit_prismatic_reaction']=a.coupled_shell_contact_load
    scene.metadata['couple_shell_drive_repair']=a.couple_shell_drive_repair
    scene.metadata['project_passive_shell_momentum']=a.project_passive_shell_momentum
    scene.metadata['stationary_shell_friction']=a.stationary_shell_friction
    scene.metadata['bound_stationary_shell_support_load'] = a.bound_stationary_shell_support_load
    scene.metadata['project_passive_shell_spin']=a.project_passive_shell_spin
    scene.metadata['bound_passive_shell_energy']=a.bound_passive_shell_energy
    scene.metadata['step_scaled_shell_energy_tolerance']=a.step_scaled_shell_energy_tolerance
    scene.metadata['bound_loaded_shell_energy']=a.bound_loaded_shell_energy
    scene.metadata['bound_shell_drive_work']=a.bound_shell_drive_work
    scene.metadata['physical_shell_contact_work']=a.physical_shell_contact_work
    scene.metadata['bound_loaded_shell_vertical_transport']=a.bound_loaded_shell_vertical_transport
    scene.metadata['bound_shell_endpoint_rates']=a.bound_shell_endpoint_rates
    scene.metadata['dissipate_blocked_shell_deformation']=a.dissipate_blocked_shell_deformation
    scene.metadata['zero_unloaded_drive_bias']=a.zero_unloaded_drive_bias
    if a.swept_table_contact:
        table = e.model.shape_label.index('table')
        pose = wp.to_torch(e.model.shape_transform)[table].to(scene.rest_x)
        extent = wp.to_torch(e.model.shape_scale)[table].to(scene.rest_x)
        radius = wp.to_torch(e.model.particle_radius).to(scene.rest_x)
        scene.shell_static_box = (pose[:3], pose[3:], extent, radius)
    scene.metadata['cloth_only_overlap_projection']=a.cloth_only_overlap_projection
    scene.metadata['project_shell_contact_rates'] = a.project_shell_contact_rates
    scene.metadata['project_shell_contact_friction'] = a.project_shell_contact_friction
    scene.metadata['project_shell_contact_transport'] = a.project_shell_contact_transport
    scene.metadata['shell_tangent_transport_spread'] = a.shell_tangent_transport_spread
    scene.metadata['paired_shell_tangent_traction'] = a.paired_shell_tangent_traction
    scene.metadata['preserve_coarse_shell_grasp'] = a.coarse_held_cloth
    scene.metadata['predict_shell_grasp_transport'] = a.predict_shell_grasp_transport
    scene.metadata['finer_shell_grasp_travel_m'] = a.finer_shell_grasp_travel_m
    scene.metadata['integrate_shell_grasp_friction'] = a.integrate_shell_grasp_friction
    scene.metadata['swept_shell_grasp_friction'] = a.swept_shell_grasp_friction
    scene.metadata['use_shell_grasp_normal_impulse'] = a.use_shell_grasp_normal_impulse
    scene.metadata['couple_shell_strain_repair'] = a.couple_shell_strain_repair
    if a.learned_overlap_limit_m is not None:
        scene.metadata['learned_overlap_limit_m'] = a.learned_overlap_limit_m
    scene.metadata['shell_minimum_area_ratio']=a.shell_minimum_area_ratio
    scene.metadata['shell_principal_stretch_limit']=a.shell_principal_stretch_limit
    scene.metadata['warp_shell_principal_projection'] = a.warp_shell_principal_projection
    scene.metadata['warp_shell_principal_graph'] = a.warp_shell_principal_graph
    scene.metadata['warp_local_self_contact_repair'] = a.warp_local_self_contact_repair
    scene.metadata['shell_admission_maximum_stretch'] = a.shell_admission_maximum_stretch
    scene.metadata.update(project_self_contact_rates=a.project_self_contact_rates,
                          skip_consumed_self_contact_rays=a.skip_consumed_self_contact_rays)
    if a.shell_admission_crossing_depth_m is not None:
        from wp_vbd.shell_crossing_guard import ShellCrossingGuard
        scene.shell_crossing_guard = ShellCrossingGuard(scene.triangles, a.shell_admission_crossing_depth_m)
        scene.metadata['shell_crossing_transport_recovery'] = a.shell_crossing_transport_recovery
        scene.metadata['final_self_contact_sweeps'] = a.final_self_contact_sweeps
    if a.persistent_self_sides:
        if not config.get('learned_contact_repair',False) or config.get('self_contact_refresh_geometry',False):
            raise ValueError('Persistent sides require the existing finite-overlap contact policy')
        scene.metadata.update(persistent_self_contact_sides=True,self_side_history_capacity=200000)
    solver=(SelfContactExampleSolver if a.self_contact else SurfaceJointExampleSolver)(network, scene, e.sim_dt, wp, newton, e.model, e.state_0)
    if a.compact_motion_budget:
        solver.enable_compact_collision(*a.compact_motion_budget)
    if a.collision_graph:
        solver.oracle.enable_collision_graph()
        for oracle in getattr(solver, 'compact_oracles', ()):
            oracle.enable_collision_graph()
    if a.backbone_graphs:
        scene.metadata['reuse_neural_partition'] = True
    solver.learned=not a.disable_learning
    maximum_dt = e.frame_dt if a.coarse_held_cloth else e.sim_dt
    solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=maximum_dt, minimum_dt=min(1/600, maximum_dt),
        maximum_attempts=256, maximum_substeps=128, motion_safety=.8, relative_update_limit=.15),
        maximum_direct_substeps=a.maximum_direct_substeps)
    def count(module, args, result):
        nonlocal nn_calls
        nn_calls+=1
    hook=network.learned_iteration_module.register_forward_hook(count)
    source_hashes={}
    for source in [Path(__file__).resolve(), *sorted((ROOT/'src/wp_vbd').glob('*.py'))]:
        relative=source.relative_to(ROOT)
        payload=source.read_bytes()
        source_hashes[str(relative)]=hashlib.sha256(payload).hexdigest()
        target=a.output/'implementation_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(source_hashes, indent=2)+'\n')
    begin=time.perf_counter()
    from wp_vbd.live_view import LiveView
    live=LiveView(e.model,enabled=a.window,position=(.65,-1.0,.8),target=(-.07,-.57,.32))
    report('RUNNING')
    failure=None
    try:
        with torch.no_grad():
            while completed<a.frames:
                frame_start=timing.begin()
                if completed == 0 and a.initial_cloth_overlap_limit_m is not None:
                    from wp_vbd.shell_contact_stability import clear_initial_robot_shell_overlap
                    initial = solver.read(e.state_0)
                    prepared, initial_overlap_repair = clear_initial_robot_shell_overlap(
                        scene, initial, a.initial_cloth_overlap_limit_m)
                    if prepared is not initial:
                        count = e.model.particle_count
                        wp.to_torch(e.state_0.particle_q).copy_(prepared.x[0, :count])
                        wp.to_torch(e.state_1.particle_q).copy_(prepared.x[0, :count])
                        solver.invalidate_resident_state()
                        for entries in (positions, velocities, bodies, body_velocities, times, targets):
                            entries.pop()
                        record(0.)
                        if a.record_substeps:
                            substep_x.pop()
                            substep_v.pop()
                            substep_time.pop()
                            record_substep(0.)
                name=controller(e, completed*e.frame_dt, wp,release_at=a.release_at,release_duration=a.release_duration)
                interval, count = e.sim_dt, e.sim_substeps
                if a.coarse_held_cloth and name == 'hold / free cloth drape':
                    cloth_clearance = positions[-1][:, 2].min() - TABLE_TOP
                    cloth_speed = np.linalg.norm(velocities[-1], axis=-1).max()
                    jaw_speed = np.linalg.norm(body_velocities[-1][fingers, :3], axis=-1).max()
                    jaw_spin = np.linalg.norm(body_velocities[-1][fingers, 3:], axis=-1).max()
                    if cloth_clearance > .03 and cloth_speed <= .15 and jaw_speed + .025 * jaw_spin <= .01:
                        interval, count = e.frame_dt, 1
                        coarse_hold_frames += 1
                for _ in range(count):
                    e.state_0.clear_forces()
                    e.state_1.clear_forces()
                    solver.step(e.state_0, e.state_1, e.control, None, interval)
                    e.state_0, e.state_1=e.state_1, e.state_0
                    record_substep(solver.physical_time)
                completed+=1
                phases.append(name)
                record(solver.physical_time)
                running=live.present(e.state_0,solver.physical_time)
                timing.complete(frame_start)
                if not running:break
                if completed%10==0 or completed==1:
                    report('RUNNING')
                    print(json.dumps(dict(frame=completed,time=times[-1],phase=name,
                        cloth_com=np.mean(positions[-1],axis=0).tolist(),
                        corner=positions[-1][e.corner_id].tolist(),
                        minimum_cloth_z=float(positions[-1][:,2].min()),nn=nn_calls,
                        wall_seconds=time.perf_counter()-begin)),flush=True)
                    budget.observe()
                if completed%30==0:
                    save()
            if config.get('resident_static_structure', False):
                solver.validate_static_source(force=True)
    except Exception:
        failure=traceback.format_exc()
        print(failure, flush=True)
        (a.output/'failure_diagnostic.json').write_text(json.dumps(solver.last_diagnostic, default=plain, indent=2)+'\n')
    finally:
        live.close()
        save()
        report('FAILED' if failure else 'COMPLETE' if completed==a.frames else 'INTERRUPTED', failure)
        final=solver.read(e.state_0)
        torch.save({'state':{k:getattr(final,k).detach().cpu() for k in ('x','q','v','omega')},
            'history':{k:v.detach().cpu() for k,v in (final.history or {}).items()},
            'physical_time':solver.physical_time,'model_config':dict(network.config)}, a.output/'final_runtime_state.pt')
        (a.output/'table_visual_clearance.json').write_text(json.dumps(gaps, indent=2)+'\n')
        hook.remove()
    if failure:
        raise RuntimeError('Franka cloth model run did not complete; see failure_diagnostic.json')
    print('Complete:',a.output,flush=True)


if __name__=='__main__':
    main()

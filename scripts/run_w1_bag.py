"""Run the shared model on a simplified W1 bag-and-cube packing task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from wp_vbd.inference_policy import CLI_POLICIES,resolve_policy
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    repo_asset = ROOT / 'assets/robot_assets/w1-030/robot.urdf'
    bundled_asset = ROOT / '.local/replay_robot_assets/w1-030/robot.urdf'
    default_asset = repo_asset if repo_asset.is_file() else (
        bundled_asset if bundled_asset.is_file() else Path.home() / '下载/assets/w1-030/robot.urdf'
    )
    parser.add_argument('--asset', type=Path, default=default_asset)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'model_releases/shared_vbd_v56_panel_flow/model.pt')
    parser.add_argument('--execution-policy',choices=CLI_POLICIES,default='auto')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=288)
    parser.add_argument('--substeps',type=int,default=3)
    parser.add_argument('--window',action='store_true',help='Display accepted states while inference advances')
    parser.add_argument('--motion-budget',type=float,default=.012,help='Collision detection travel envelope per substep, in meters')
    parser.add_argument('--adaptive',action='store_true',help='Advance each frame with bounded variable physical steps')
    parser.add_argument('--settle-substeps', type=int,
                        help='Use a finer physical cadence after the right hand has withdrawn')
    parser.add_argument('--forecast-shell-transport', action='store_true',
                        help='Propose a larger step from measured shell transport and validate it against the full envelope')
    parser.add_argument('--forecast-loaded-shell-transport', action='store_true',
                        help='Also use accepted shell travel when a released payload is supported by the bag')
    parser.add_argument('--request-dt',type=float,default=1/60,help='Physical duration per adaptive request, e.g. 0.03333333333333333 for 30 Hz')
    parser.add_argument('--maximum-dt',type=float,default=1/30)
    parser.add_argument('--minimum-dt',type=float,default=1/600)
    parser.add_argument('--maximum-direct-substeps',type=int,default=2,
                       help='Bound the learned substeps needed to complete one requested adaptive interval')
    parser.add_argument('--shell-impact-travel', type=float,
                        help='Subdivide rapid cube impacts after this much projected travel in metres')
    parser.add_argument('--finer-shell-grasp-travel-m', type=float,
                        help='Use finer steps when a driven link approaches the shell by this distance')
    parser.add_argument('--finer-rigid-payload-approach-m', type=float,
                        help='Retain the fine cadence while a driven pad is near the rigid payload')
    parser.add_argument('--finer-rigid-payload-realized-travel-m', type=float,
                        help='Allow a coarse bilateral grip step within this measured witness travel')
    parser.add_argument('--coarse-separating-rigid-payload', action='store_true',
                        help='Allow coarse proposals when all nearby rigid payload witnesses are separating')
    parser.add_argument('--coarse-clear-rigid-payload', action='store_true',
                        help='Allow coarse proposals for clear rigid payload witnesses with a swept travel check')
    parser.add_argument('--coarse-protected-rigid-grasp', action='store_true',
                        help='Allow coarse rigid grips while both pad loads and actual slip are verified')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    parser.add_argument('--neural-device',choices=('cuda:0',),
                        help='Run the shared backbone on CUDA with CPU collision and constraints')
    parser.add_argument('--temporal-on-neural-device', action='store_true',
                        help='Also evaluate the causal temporal readout on the separate neural device')
    parser.add_argument('--resident-temporal-history', action='store_true',
                        help='Keep accepted learned history on the CUDA neural device')
    parser.add_argument('--packed-temporal-feature-upload', action='store_true',
                        help='Upload the CPU features of the CUDA temporal readout as one pinned packet per dtype')
    parser.add_argument('--bound-shell-endpoint-rates', action='store_true',
                        help='Apply the existing passive shell energy limit separately to endpoint rates')
    parser.add_argument('--step-scaled-quiet-shell-grasp-energy', action='store_true',
                        help='Use the gravity step budget when only the two quiet bag jaws bear load')
    parser.add_argument('--protect-loaded-shell-area', action='store_true',
                        help='Preserve currently driven contact vertices during local paper area correction')
    parser.add_argument('--protected-shell-area-rings', type=int, choices=(0, 1, 2), default=0,
                        help='Leave neighboring material around the driven contact witnesses out of the area correction')
    parser.add_argument('--expand-rejected-collision-envelope', action='store_true',
                        help='Retry an out-of-envelope compact proposal against the full collision query')
    parser.add_argument('--surface-messages-on-neural-device', action='store_true',
                        help='Evaluate the existing surface message layers on the CUDA neural device')
    parser.add_argument('--damp-stalled-shell-rates', action='store_true',
                        help='Dissipate unsupported shell shape rates when the energy guard blocks all movement')
    parser.add_argument('--reconcile-blocked-shell-rates', type=float, nargs='?', const=1., metavar='FRACTION',
                        help='Reduce rejected shell motion toward the admissible transport rate by this fraction')
    parser.add_argument('--neural-precision', choices=('fp32', 'bf16'), default='fp32',
                        help='Set the arithmetic precision of the shared backbone')
    parser.add_argument('--cpu-threads', type=int, default=1,
                        help='Number of Torch intra-operation CPU threads')
    parser.add_argument('--surface-witness-cpu-kernel', action='store_true',
                        help='Evaluate surface witness points and levers with the Warp CPU kernel')
    parser.add_argument('--articulated-pose-cpu-kernel', action='store_true',
                        help='Evaluate the driven pose chart and rigid witnesses with Warp CPU kernels')
    parser.add_argument('--reuse-satisfied-mimic-constraints', action='store_true',
                        help='Keep articulated poses that already meet the mimic residual limit')
    parser.add_argument('--friction',type=float,default=2.5)
    parser.add_argument('--bag-profile',choices=('stiff','flexible'),default='flexible')
    parser.add_argument('--self-contact', action='store_true', help='Include reciprocal self-contact between nonadjacent paper panels')
    parser.add_argument('--residual-constraint-coarse', action='store_true', help='Resolve the coupled joint constraints in each residual iteration')
    parser.add_argument('--residual-constraint-complete-tree', action='store_true',
                        help='Include the complete joint tree in the residual constraint correction')
    parser.add_argument('--residual-iterations', type=int,
                        help='Number of shared residual updates per physical step')
    parser.add_argument('--residual-fixed-friction-potential', action='store_true',
                        help='Keep the accepted tangential history fixed during each residual solve')
    parser.add_argument('--surface-tangent-witness-transport', action='store_true',
                        help='Carry accepted tangent history across a change of active mesh witness')
    parser.add_argument('--record-table-traction', action='store_true',
                        help='Record the final accepted tabletop contact forces for each displayed frame')
    parser.add_argument('--disable-learning', action='store_true',
                        help='Use the same residual solve budget with learned updates disabled')
    parser.add_argument('--bag-material', type=float, nargs=8, metavar='COEFFICIENT',
                        help='Membrane stiffness/damping, bend stiffness/damping, rim stiffness/damping and crease stiffness/damping')
    parser.add_argument('--bag-grip',choices=('horizontal','oblique'),default='oblique')
    parser.add_argument('--track-bag-rim-during-grasp', action='store_true',
                        help='Correct the left arm target from the observed rim before closing')
    parser.add_argument('--track-bag-mouth-for-release', action='store_true',
                        help='Correct the right arm release target from the observed bag opening')
    parser.add_argument('--soft-tangent-support-scale',type=float,default=512.)
    parser.add_argument('--static-soft-tangent-support-scale', type=float,
                        help='Use this numerical tangential support scale for static surfaces')
    parser.add_argument('--free-soft-tangent-support-scale', type=float,
                        help='Set the numerical tangential support of free rigid bodies independently of the driven arm')
    parser.add_argument('--elastic-shape-response',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--analytic-elastic-postsolve',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--shared-material-correction',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--omit-final-material-correction',action='store_true',help='Ablation: omit only the final learned-stage material correction')
    parser.add_argument('--analytic-predictor-rounds',type=int,choices=(0,1,2,3))
    parser.add_argument('--inertial-port-all-phases', action='store_true',
                        help='Use the trained port response throughout the learned bag and cube motion')
    parser.add_argument('--project-passive-shell-momentum', action='store_true',
                        help='Constrain the ungrasped shell center of mass by gravity, forces and support contacts')
    parser.add_argument('--swept-table-contact', action='store_true',
                        help='Resolve shell motion at the first hit on the stationary packing table')
    parser.add_argument('--stationary-shell-friction',action='store_true',
                        help='Apply the stationary contact friction bound to passive shell momentum')
    parser.add_argument('--project-passive-shell-spin',action='store_true',
                        help='Limit unsupported changes in the shell angular momentum')
    parser.add_argument('--bound-passive-shell-energy',action='store_true',
                        help='Limit unforced membrane and kinetic energy growth')
    parser.add_argument('--step-scaled-shell-energy-tolerance', action='store_true',
                        help='Scale the shell energy allowance with the actual physical interval')
    parser.add_argument('--damp-shell-strain-rates', action='store_true',
                        help='Apply the paper material damping to unresolved strain rates')
    parser.add_argument('--bound-loaded-shell-energy',action='store_true',
                        help='Limit membrane and kinetic energy growth by measured moving contact work')
    parser.add_argument('--bound-single-sided-shell-momentum', action='store_true',
                        help='Balance measured one-sided normal load while the bag is supported')
    parser.add_argument('--bound-shell-drive-work',action='store_true',
                        help='Limit energy transferred through the shell contacts by available motor work')
    parser.add_argument('--physical-shell-contact-work', action='store_true',
                        help='Use physical compression and net patch energy release in the shell work budget')
    parser.add_argument('--project-rigid-grasp-friction', action='store_true',
                        help='Constrain tangential slip at the opposing cube grasp contacts')
    parser.add_argument('--project-rigid-grasp-normal',action='store_true',
                        help='Apply the measured normal pressure at the cube grasp contacts')
    parser.add_argument('--project-rigid-grasp-terminal-normal', action='store_true',
                        help='Limit closing rates across the loaded cube grasp')
    parser.add_argument('--project-rigid-grasp-spin', action='store_true',
                        help='Use the grasp friction budget to limit cube rotation')
    parser.add_argument('--project-rigid-grasp-torsion', action='store_true',
                        help='Apply the available torsional friction of the measured grasp patch')
    parser.add_argument('--coupled-rigid-grasp-load',action='store_true',
                        help='Resolve the cube and finger loads in one local contact update')
    parser.add_argument('--balance-passive-rigid-momentum',action='store_true',
                        help='Bound unsupported cube acceleration on the stationary pickup surface')
    parser.add_argument('--passive-rigid-flat-patch',action='store_true',
                        help='Use the resting cube face as a stationary support patch')
    parser.add_argument('--bound-free-rigid-momentum',action='store_true',
                        help='Limit unsupported momentum change while the cube has no contact')
    parser.add_argument('--bound-rigid-shell-rebound',action='store_true',
                        help='Limit cube recoil by actual paper contact compression')
    parser.add_argument('--dissipate-shell-cube-contact', action='store_true',
                        help='Apply authored damping and friction at loaded cube and paper witnesses')
    parser.add_argument('--dissipate-shell-cube-side-contact', action='store_true',
                        help='Apply the authored damping and friction separately on all loaded cube faces')
    parser.add_argument('--swept-shell-payload-compression', action='store_true',
                        help='Integrate cube and paper compression only for the time a witness is loaded')
    parser.add_argument('--resolve-shell-payload-friction-patch', nargs='?', const='both',
                        choices=('transport', 'terminal', 'both'),
                        help='Solve Coulomb friction jointly at individual loaded cube and paper witnesses')
    parser.add_argument('--balance-free-shell-payload',action='store_true',
                        help='Conserve total momentum of the bag and cube when their contact is free of other supports')
    parser.add_argument('--reactive-rigid-prismatic-drives',action='store_true',
                        help='Apply measured cube loads to the compliant finger drives')
    parser.add_argument('--rigid-grasp-fallback-checkpoint',type=Path,
                        help='Use the analytic-seed model during cube contact acquisition or retention failure')
    parser.add_argument('--reactive-contact', action='store_true',
                        help='Allow finite articulated reaction during local geometry repair')
    parser.add_argument('--soft-jaw-drive-overlap-m', type=float,
                        help='Apply paper pressure beyond this depth to the bag-side finger drives')
    parser.add_argument('--balance-shell-jaw-pressure-m', type=float,
                        help='Limit material patch motion when balancing pressure at the bag-side fingers')
    parser.add_argument('--quiet-shell-jaw-pressure-search-m', type=float,
                        help='Use this opposing-witness range when both bag jaws are nearly stationary')
    parser.add_argument('--quiet-shell-jaw-pressure-receiving-only', action='store_true',
                        help='Require a measured load from the released cube before widening the jaw witness range')
    parser.add_argument('--zero-unloaded-drive-bias', action='store_true',
                        help='Suppress learned drive drift when descendants have no measured contact')
    parser.add_argument('--project-shell-contact-rates', action='store_true',
                        help='Damp closing motion at loaded shell and robot contacts')
    parser.add_argument('--project-shell-contact-friction', action='store_true',
                        help='Limit relative shell slip at opposing loaded contacts')
    parser.add_argument('--project-shell-contact-transport', action='store_true',
                        help='Apply loaded paper friction to actual transport as well as terminal rates')
    parser.add_argument('--integrate-shell-grasp-friction', action='store_true',
                        help='Use the measured compression at both ends of a near-contact interval')
    parser.add_argument('--contact-repair-approach',type=float,default=5e-5,
                        help='Residual depth eligible for additional local contact projection')
    parser.add_argument('--cloth-only-overlap-projection',action='store_true',
                        help='Resolve residual bag overlaps with cloth mobility after articulated retraction')
    parser.add_argument('--retry-near-shell-overlap-m',type=float,
                        help='Retry a near-feasible shell contact endpoint after the usual rays fail')
    parser.add_argument('--reactive-articulated-surface-load',action='store_true',
                        help='Apply measured shell loads through the full driven chain')
    parser.add_argument('--coupled-shell-contact-load', action='store_true',
                        help='Apply normal contact compliance jointly to the shell and articulated drives')
    parser.add_argument('--couple-shell-drive-repair', action='store_true',
                        help='Resolve shallow shell overlap using coupled joint and particle motion')
    parser.add_argument('--shell-minimum-area-ratio', type=float,
                        help='Apply a bounded correction to extreme shell triangle collapse')
    parser.add_argument('--loaded-shell-minimum-area-ratio', type=float,
                        help='Use this shell area limit when the released cube loads the paper')
    parser.add_argument('--receiving-shell-rigid-readout', type=Path,
                        help='Fit checkpoint for the released payload while it compresses the shell')
    parser.add_argument('--shell-principal-stretch-limit',type=float,
                        help='Bound excess in-plane stretch of the learned shell triangles')
    parser.add_argument('--backbone-graphs', action='store_true', help='Replay the shared neural backbone on CUDA')
    parser.add_argument('--backbone-graph-capacity', type=int, default=3,
                        help='Maximum number of resident CUDA backbone graphs')
    parser.add_argument('--collision-graph', action='store_true', help='Replay the bounded native geometric query on CUDA')
    parser.add_argument('--compact-motion-budget', action='append', type=float, default=[],
                        help='Use a smaller collision envelope when forecast travel fits inside it')
    parser.add_argument('--articulated-pose-graph', action='store_true', help='Replay the learned proposal forward kinematics on CUDA')
    parser.add_argument('--batched-frame-readback', action='store_true',
                        help='Read the saved state and motor fields in one CUDA transfer')
    parser.add_argument('--resident-static-structure', action='store_true',
                        help='Reuse versioned immutable scene fields across solver calls')
    parser.add_argument('--kinematic-cache', action=argparse.BooleanOptionalAction, default=None,
                        help='Reuse matching pose geometry inside each physical substep')
    parser.add_argument('--static-world-contact-compliance', action='store_true',
                        help='Evaluate fixed world surface mobility directly from the particle contact weights')
    parser.add_argument('--compact-terminal-rows', action='store_true',
                        help='Compute only the terminal contact data used for commit and diagnostics')
    parser.add_argument('--surface-tangent-gpu-search', action='store_true',
                        help='Search previous surface witnesses on the GPU')
    parser.add_argument('--surface-tangent-cpu-search', action='store_true',
                        help='Search previous surface witnesses with the Warp CPU kernel')
    parser.add_argument('--mimic-metric-tangent',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--contact-aware-warm-start',action=argparse.BooleanOptionalAction,default=False,
                        help='Override the validated W1 warm-start policy')
    parser.add_argument('--surface-tangent-history',action=argparse.BooleanOptionalAction,default=True,
                        help='Carry accepted Coulomb-bounded contact forces across physical steps')
    parser.add_argument('--compact-surface-tangent-history', action='store_true',
                        help='Match loaded rows and retain only nonzero tangential forces')
    parser.add_argument('--periodic-bending',action=argparse.BooleanOptionalAction,default=True,
                        help='Use local hinge angle differences across the atan2 branch cut in force, damping, features and merit')
    parser.add_argument('--analytic-elastic-shape-response',action='store_true',help='A/B diagnostic: keep checkpoint weights but use the analytic elastic direction module')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--resume-frame',type=int)
    parser.add_argument('--geometry-only',action='store_true')
    parser.add_argument('--full-diagnostics',action='store_true',help='Record physical ray values and inverse validity for numerical diagnosis')
    args=parser.parse_args()
    if args.cpu_threads < 1:
        parser.error('Use a positive CPU thread count')
    if (args.surface_witness_cpu_kernel or args.articulated_pose_cpu_kernel) and args.device != 'cpu':
        parser.error('The witness and pose CPU kernels require CPU physics')
    if args.static_world_contact_compliance and (args.device != 'cpu' or args.geometry_only or args.resume):
        parser.error('Use direct world contact compliance in a fresh CPU-physics rollout')
    if (args.track_bag_rim_during_grasp or args.track_bag_mouth_for_release) and (args.geometry_only or args.resume):
        parser.error('Observed bag tracking requires a fresh dynamics recording')
    if args.receiving_shell_rigid_readout is not None and (
            args.geometry_only or args.resume or args.rigid_grasp_fallback_checkpoint):
        parser.error('A receiving-shell readout requires a fresh shared-model rollout')
    args.execution_policy=resolve_policy(args.execution_policy,scene='w1',device='cpu' if args.geometry_only else args.device)
    if args.frames<1 or args.substeps<1:parser.error('Positive frames and substeps required')
    if args.maximum_direct_substeps<2:parser.error('Allow at least two direct substeps')
    if args.forecast_shell_transport and not args.adaptive:
        parser.error('The shell transport forecast requires adaptive inference')
    if args.forecast_loaded_shell_transport and (
            not args.forecast_shell_transport or not args.balance_passive_rigid_momentum):
        parser.error('The loaded-shell forecast requires adaptive shell transport and free payload tracking')
    if args.shell_impact_travel is not None and (
            args.geometry_only or not 0. < args.shell_impact_travel <= args.motion_budget):
        parser.error('Shell impact refinement requires dynamics and travel within the motion budget')
    if args.finer_shell_grasp_travel_m is not None and (
            not args.adaptive or not 0. < args.finer_shell_grasp_travel_m <= args.motion_budget):
        parser.error('Shell grasp refinement requires adaptive dynamics and travel within the motion budget')
    if args.finer_rigid_payload_approach_m is not None and (
            not args.adaptive or not (args.project_rigid_grasp_normal or args.project_rigid_grasp_friction)
            or not 0. < args.finer_rigid_payload_approach_m <= args.motion_budget):
        parser.error('Rigid grasp refinement requires adaptive grasp dynamics and a margin within the motion budget')
    if args.finer_rigid_payload_realized_travel_m is not None and (
            args.finer_rigid_payload_approach_m is None or
            not 0. < args.finer_rigid_payload_realized_travel_m <= args.finer_rigid_payload_approach_m):
        parser.error('Measured grasp travel requires a positive limit within the rigid approach margin')
    if args.finer_rigid_payload_approach_m is None and (
            args.coarse_separating_rigid_payload or args.coarse_clear_rigid_payload or args.coarse_protected_rigid_grasp):
        parser.error('Coarse rigid-payload intervals require a rigid payload approach margin')
    if args.shell_minimum_area_ratio is not None and not 0. < args.shell_minimum_area_ratio <= 1.:
        parser.error('Use a shell area ratio in (0, 1]')
    if args.protect_loaded_shell_area and args.shell_minimum_area_ratio is None:
        parser.error('Protecting driven contact vertices requires a shell area ratio')
    if args.protected_shell_area_rings and not args.protect_loaded_shell_area:
        parser.error('A protected area neighborhood requires driven contact protection')
    if args.expand_rejected_collision_envelope and not args.compact_motion_budget:
        parser.error('Expanding a rejected collision envelope requires compact collision queries')
    if args.loaded_shell_minimum_area_ratio is not None and (
            not args.balance_passive_rigid_momentum
            or not (args.shell_minimum_area_ratio or 0.) < args.loaded_shell_minimum_area_ratio <= 1.):
        parser.error('The loaded shell area limit requires passive rigid momentum and a larger area ratio')
    if args.reactive_articulated_surface_load and not args.reactive_contact:
        parser.error('Articulated surface loads require reactive contact inference')
    if args.coupled_shell_contact_load and not args.reactive_articulated_surface_load:
        parser.error('Coupled shell contact load requires reactive articulated surface loads')
    if args.zero_unloaded_drive_bias and not args.reactive_articulated_surface_load:
        parser.error('Unloaded drive filtering requires articulated load detection')
    if args.project_shell_contact_rates and not args.reactive_contact:
        parser.error('Shell contact rate projection requires reactive contact inference')
    if args.project_shell_contact_friction and not args.project_shell_contact_rates:
        parser.error('Shell friction projection requires the normal contact rate projection')
    if args.project_shell_contact_transport and not args.project_shell_contact_friction:
        parser.error('Shell transport projection requires loaded contact friction')
    if args.integrate_shell_grasp_friction and not args.project_shell_contact_friction:
        parser.error('Integrated shell friction requires loaded shell contact friction')
    if args.couple_shell_drive_repair and (not args.reactive_contact or not args.reactive_articulated_surface_load
                                          or args.retry_near_shell_overlap_m is None):
        parser.error('Coupled shell and drive repair needs reactive contact and a shallow overlap margin')
    if not 0. < args.contact_repair_approach <= .001:
        parser.error('The contact projection approach must lie in (0, 0.001] m')
    if args.cloth_only_overlap_projection and not args.reactive_contact:
        parser.error('Cloth-only projection requires reactive contact inference')
    if args.retry_near_shell_overlap_m is not None and (
            not args.reactive_contact or not 0. < args.retry_near_shell_overlap_m <= .001):
        parser.error('A shell retry requires reactive contact and a residual depth in (0, 0.001] m')
    if args.stationary_shell_friction and not args.project_passive_shell_momentum:
        parser.error('Stationary shell friction requires passive shell momentum support')
    if args.project_passive_shell_spin and not args.project_passive_shell_momentum:
        parser.error('Shell spin projection requires passive shell momentum support')
    if args.bound_passive_shell_energy and not args.project_passive_shell_momentum:
        parser.error('The passive energy bound requires passive shell momentum support')
    if args.step_scaled_shell_energy_tolerance and not args.bound_passive_shell_energy:
        parser.error('The step-scaled tolerance requires the passive shell energy bound')
    if args.bound_loaded_shell_energy and not args.bound_passive_shell_energy:
        parser.error('The loaded energy bound requires the passive shell energy bound')
    if args.bound_shell_endpoint_rates and not args.bound_passive_shell_energy:
        parser.error('The endpoint rate bound requires the passive shell energy bound')
    if args.step_scaled_quiet_shell_grasp_energy and (
            not args.bound_loaded_shell_energy or args.balance_shell_jaw_pressure_m is None or
            not args.physical_shell_contact_work or args.step_scaled_shell_energy_tolerance):
        parser.error('The quiet grasp budget requires the loaded energy bound and physical jaw contact work')
    if args.damp_stalled_shell_rates and not args.bound_loaded_shell_energy:
        parser.error('Damping stalled shell rates requires the loaded shell energy bound')
    if args.reconcile_blocked_shell_rates is not None and (
            not args.bound_passive_shell_energy or not 0. < args.reconcile_blocked_shell_rates <= 1.):
        parser.error('Reconciling blocked shell rates requires the passive energy bound and a fraction in (0, 1]')
    if args.bound_shell_drive_work and not (args.bound_loaded_shell_energy and args.reactive_articulated_surface_load):
        parser.error('The drive work bound requires loaded shell energy and articulated contact response')
    if args.physical_shell_contact_work and not args.bound_shell_drive_work:
        parser.error('Physical compression work requires the shell drive work budget')
    if args.rigid_grasp_fallback_checkpoint and not args.adaptive:
        parser.error('Rigid contact fallback requires adaptive inference')
    if args.compact_motion_budget and (not args.adaptive or
            any(not 0. < budget < args.motion_budget for budget in args.compact_motion_budget)):
        parser.error('Compact collision envelopes require adaptive inference and must fit inside the primary envelope')
    if args.project_rigid_grasp_normal and not args.project_rigid_grasp_friction:
        parser.error('The rigid normal load projection requires the grasp contact route')
    if args.project_rigid_grasp_terminal_normal and not args.project_rigid_grasp_normal:
        parser.error('Terminal rate projection requires the grasp normal load projection')
    if args.project_rigid_grasp_spin and not args.project_rigid_grasp_friction:
        parser.error('Grasp spin projection requires the grasp friction projection')
    if args.project_rigid_grasp_torsion and not args.project_rigid_grasp_spin:
        parser.error('Grasp torsion requires the grasp spin projection')
    if args.coupled_rigid_grasp_load and not (args.reactive_rigid_prismatic_drives and args.project_rigid_grasp_normal):
        parser.error('Coupled grasp load requires reactive finger drives and the rigid normal projection')
    if args.passive_rigid_flat_patch and not args.balance_passive_rigid_momentum:
        parser.error('The flat support patch requires passive momentum')
    if args.bound_free_rigid_momentum and not args.balance_passive_rigid_momentum:
        parser.error('The free-flight momentum bound requires passive rigid momentum support')
    if args.bound_rigid_shell_rebound and not args.balance_passive_rigid_momentum:
        parser.error('The shell recoil bound requires passive rigid momentum support')
    if args.dissipate_shell_cube_contact and not args.balance_passive_rigid_momentum:
        parser.error('Cube and shell dissipation requires passive rigid momentum support')
    if args.dissipate_shell_cube_side_contact and not args.dissipate_shell_cube_contact:
        parser.error('Cube side contact requires the loaded shell dissipation path')
    if args.swept_shell_payload_compression and not args.dissipate_shell_cube_contact:
        parser.error('Swept compression requires the loaded shell dissipation path')
    if args.resolve_shell_payload_friction_patch and not args.dissipate_shell_cube_contact:
        parser.error('Individual friction witnesses require the loaded shell dissipation path')
    if args.balance_free_shell_payload and not args.balance_passive_rigid_momentum:
        parser.error('The coupled momentum bound requires passive rigid momentum support')
    if args.soft_jaw_drive_overlap_m is not None and (
            args.geometry_only or not args.reactive_contact or not 0. < args.soft_jaw_drive_overlap_m < .005):
        parser.error('Paper jaw pressure requires reactive contact and an overlap between 0 and 0.005 m')
    if args.quiet_shell_jaw_pressure_search_m is not None and (
            args.balance_shell_jaw_pressure_m is None or not .001 <= args.quiet_shell_jaw_pressure_search_m <= .002):
        parser.error('A stationary jaw search requires pressure balancing and a range of 1 to 2 mm')
    if args.quiet_shell_jaw_pressure_receiving_only and (
            args.quiet_shell_jaw_pressure_search_m is None or not args.balance_passive_rigid_momentum):
        parser.error('Receiving-only jaw search requires the stationary witness range and passive cube momentum')
    if args.balance_shell_jaw_pressure_m is not None and (
            args.geometry_only or not args.reactive_contact
            or not 0. < args.balance_shell_jaw_pressure_m < .001):
        parser.error('Paper pressure balance requires reactive contact and a shift below 0.001 m')
    if args.neural_device and (args.device != 'cpu' or args.geometry_only
                               or args.rigid_grasp_fallback_checkpoint):
        parser.error('A separate neural device requires CPU physics and one checkpoint')
    inference_device = args.neural_device or ('cpu' if args.geometry_only else args.device)
    if (args.collision_graph or args.articulated_pose_graph) and (
            args.geometry_only or args.device != 'cuda:0'):
        parser.error('Physical graph replay requires CUDA physics')
    if args.backbone_graphs and inference_device != 'cuda:0':
        parser.error('Backbone graphs require CUDA inference')
    if not 1 <= args.backbone_graph_capacity <= 16:
        parser.error('Backbone graph capacity must be between 1 and 16')
    if args.temporal_on_neural_device and (not args.neural_device or args.rigid_grasp_fallback_checkpoint):
        parser.error('Temporal CUDA routing requires the shared neural device without an alternate solver')
    if args.resident_temporal_history and not args.temporal_on_neural_device:
        parser.error('CUDA-resident temporal history requires temporal CUDA routing')
    if args.packed_temporal_feature_upload and not args.temporal_on_neural_device:
        parser.error('Packed temporal feature uploads require temporal CUDA routing')
    if args.surface_messages_on_neural_device and (not args.neural_device or args.rigid_grasp_fallback_checkpoint):
        parser.error('Surface message routing requires split-device inference and one checkpoint')
    if args.adaptive and args.resume:
        parser.error('Adaptive continuation requires a new recording with its own time-step history')
    if args.settle_substeps is not None and (args.adaptive or args.resume or args.geometry_only
                                            or not args.substeps < args.settle_substeps <= 10):
        parser.error('Settling refinement requires a fresh fixed-cadence run and a finer cadence of at most ten substeps')
    if args.settle_substeps is not None and not 0 < args.minimum_dt <= (1 / 60) / args.settle_substeps:
        parser.error('Minimum dt must admit the requested settling cadence')
    args.output=args.output.expanduser().resolve();args.asset=args.asset.expanduser().resolve()
    if args.asset.is_dir():args.asset=args.asset/'robot.urdf'
    if (args.output/'run.json').exists():raise FileExistsError(args.output)
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(inference_device,ROOT)
    args.output.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from scipy.spatial.transform import Rotation
    from wp_vbd.w1_bag_scene import build,controller,DURATION,TABLE_TOP,TABLE_BOUNDS,assess_recording,BAG_PROFILES,deformation_metrics,solver_configuration,refresh_bag_feedback
    from wp_vbd.w1_table_clearance import TableClearance
    from wp_vbd.gpu_budget import GpuBudget
    if not np.isfinite(args.soft_tangent_support_scale) or args.soft_tangent_support_scale<=0:
        parser.error('Positive finite soft tangential support required')
    if (args.static_soft_tangent_support_scale is not None
            and (not np.isfinite(args.static_soft_tangent_support_scale) or args.static_soft_tangent_support_scale <= 0.)):
        parser.error('Positive finite static soft tangential support required')
    if (args.free_soft_tangent_support_scale is not None
            and (not np.isfinite(args.free_soft_tangent_support_scale) or args.free_soft_tangent_support_scale <= 0.)):
        parser.error('Positive finite free rigid body tangential support required')
    if not np.isfinite(args.motion_budget) or args.motion_budget<=0:
        parser.error('Positive finite motion budget required')
    if args.shell_principal_stretch_limit is not None and (
            not np.isfinite(args.shell_principal_stretch_limit) or args.shell_principal_stretch_limit <= 1.):
        parser.error('The principal stretch limit must be finite and greater than one')
    if not np.isfinite(args.request_dt) or args.request_dt<=0:
        parser.error('Positive finite request duration required')
    if not args.adaptive and args.request_dt!=1/60:
        parser.error('--request-dt requires --adaptive')
    if args.compact_surface_tangent_history and not args.surface_tangent_history:
        parser.error('Compact surface history requires surface tangent history')
    if args.surface_tangent_gpu_search and (args.geometry_only or args.device != 'cuda:0'
                                            or not args.surface_tangent_history):
        parser.error('GPU surface witness search requires CUDA inference and surface tangent history')
    if args.surface_tangent_cpu_search and (args.geometry_only or args.device != 'cpu' or not args.surface_tangent_history):
        parser.error('CPU surface witness search requires CPU physics and surface tangent history')
    if args.bound_single_sided_shell_momentum and not (args.project_passive_shell_momentum
                                                       and args.bound_loaded_shell_energy):
        parser.error('Single-sided shell momentum requires passive momentum and measured contact work')
    torch.set_num_threads(args.cpu_threads);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu' if args.geometry_only else args.device)
    if not args.geometry_only and args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    configuration=solver_configuration(newton)
    calls={'vbd_construct':0,'vbd_step':0,'featherstone_construct':0,'featherstone_step':0}
    def forbidden(key):
        def fail(*args,**kwargs):calls[key]+=1;raise AssertionError('Forbidden native solver: '+key)
        return fail
    for cls,prefix in ((newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')):
        cls.__init__=forbidden(prefix+'_construct');cls.step=forbidden(prefix+'_step')
    e=build(wp,newton,asset=args.asset,output=args.output,device='cpu' if args.geometry_only else args.device,
            substeps=args.substeps,friction=args.friction,bag_profile=args.bag_profile,bag_grip=args.bag_grip,
            bag_material=dict(zip(BAG_PROFILES[args.bag_profile], args.bag_material)) if args.bag_material is not None else None,
            track_rim=args.track_bag_rim_during_grasp, track_mouth=args.track_bag_mouth_for_release)
    if args.self_contact:
        radii = e.model.particle_radius.numpy()
        if not len(radii) or not np.all(radii == radii[0]) or not radii[0] > 0:
            raise ValueError('Paper self-contact requires uniform positive material particle radii')
        radius = float(radii[0])
        configuration.update(particle_enable_self_contact=True, particle_self_contact_margin=2 * radius,
                             particle_self_contact_gap=radius, particle_topological_contact_filter_threshold=2)
    from wp_vbd.frame_readback import FrameReadback
    readback = FrameReadback(wp, args.device if args.batched_frame_readback and not args.geometry_only else 'cpu')
    audit=TableClearance(e.model,payload_id=e.payload_id,bounds=TABLE_BOUNDS,top=TABLE_TOP)
    positions=[];bodies=[];times=[];velocities=[];body_velocities=[];tools=[];targets=[];phases=[];clearances=[];forces=[]
    frame=0;step=0;nn_calls=0;failure=None;continuation=None;begin=time.perf_counter();minimum_area=1.;maximum_area=1.
    def record():
        state = e.state_0
        particle, body, particle_rate, body_rate, motor = readback(
            state.particle_q, state.body_q, state.particle_qd, state.body_qd, e.control.joint_target_q)
        positions.append(particle);bodies.append(body)
        times.append(solver.physical_time if args.adaptive and not args.geometry_only else frame*e.frame_dt)
        velocities.append(particle_rate);body_velocities.append(body_rate)
        tools.append(np.asarray([bodies[-1][i,:3]+Rotation.from_quat(bodies[-1][i,3:]).apply(offset) for i,offset in e.tools]))
        targets.append(motor)
    def measure_saved_clearance():
        clearances.extend({'time':float(t),**audit.measure(pose)} for t, pose in zip(times,bodies,strict=True))
    def save(name='trajectory.npz'):
        temporary=args.output/(name+'.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f,particle_position=positions,body_pose=bodies,physical_time=times,particle_velocity=velocities,
                body_velocity=body_velocities,tool_position=tools,motor_target=targets,phase=phases,faces=e.bag_faces)
        temporary.replace(args.output/name)
    provenance=source_record();asset_sha=hashlib.sha256(args.asset.read_bytes()).hexdigest()
    if args.geometry_only:
        for frame,time_value in enumerate(np.linspace(0.,DURATION,97)):
            controller(e,float(time_value),wp);q=e.model.joint_q.numpy();q[:e.robot_coordinates]=e.control.joint_target_q.numpy()[:e.robot_coordinates]
            newton.eval_fk(e.model,wp.array(q,dtype=wp.float32,device='cpu'),e.model.joint_qd,e.state_0)
            record();times[-1]=float(time_value)
        measure_saved_clearance()
        minimum=min(row['minimum_robot_visual_table_clearance_m'] for row in clearances if row['minimum_robot_visual_table_clearance_m'] is not None)
        save();(args.output/'table_visual_clearance.json').write_text(json.dumps(clearances,indent=2)+'\n')
        report=dict(mode='asset_geometry_preview',scene='research.w1_bag',asset=str(args.asset),asset_sha256=asset_sha,
                    friction=args.friction,bag_profile=args.bag_profile,bag_grip=args.bag_grip,full_authored_timeline_recorded=False,minimum_planned_visual_table_clearance_m=minimum,
                    status='PASS' if minimum>.002 else 'FAIL',newton_source=provenance)
        (args.output/'run.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    budget=GpuBudget(inference_device,12.)
    stored=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    stored_model_config = stored.get('model_config') or stored['config']['model']
    config=dict(stored_model_config)
    if args.disable_learning and (not config.get('residual_optimizer') or args.rigid_grasp_fallback_checkpoint):
        parser.error('--disable-learning requires a shared residual checkpoint without a grasp fallback')
    if args.residual_iterations is not None:
        if not config.get('residual_optimizer') or args.residual_iterations < 2:
            parser.error('--residual-iterations requires a shared residual checkpoint and at least two iterations')
        config['unroll'] = args.residual_iterations
    if args.residual_fixed_friction_potential:
        if not config.get('residual_optimizer'):
            parser.error('Fixed friction potential requires a shared residual checkpoint')
        config['residual_fixed_friction_potential'] = True
    if args.surface_tangent_witness_transport and not (args.surface_tangent_history
            and config.get('residual_optimizer') and config.get('residual_fixed_friction_potential')):
        parser.error('Mesh witness transport requires fixed residual friction and surface tangent history')
    if args.residual_constraint_coarse:
        if not config.get('residual_optimizer'):
            parser.error('Coupled residual constraints require a shared residual optimizer checkpoint')
        config['residual_constraint_coarse'] = True
    if args.residual_constraint_complete_tree:
        if not config.get('residual_constraint_coarse'):
            parser.error('Complete-tree correction requires coupled residual constraints')
        config['residual_constraint_complete_tree'] = True
    if args.analytic_elastic_postsolve is not None:config['analytic_elastic_postsolve']=args.analytic_elastic_postsolve
    if args.analytic_predictor_rounds is not None:config['analytic_predictor_rounds']=args.analytic_predictor_rounds
    if args.inertial_port_all_phases:
        if not config.get('inertial_contact_port_readout'):
            parser.error('Use a checkpoint with the learned contact port response')
        config['inertial_contact_port_all_phases'] = True
    if ((args.project_passive_shell_momentum or args.project_rigid_grasp_friction or args.reactive_contact)
            and not (config.get('direct_inertial_prediction') and config.get('inertial_coupled_readout'))):
        parser.error('Contact momentum projections require coupled inertial dynamics')
    if args.mimic_metric_tangent is not None:config['mimic_metric_tangent']=args.mimic_metric_tangent
    config['periodic_bending']=args.periodic_bending
    if args.contact_aware_warm_start is not None:config['contact_aware_warm_start']=args.contact_aware_warm_start
    if args.analytic_elastic_shape_response:
        if not args.elastic_shape_response:parser.error('--analytic-elastic-shape-response requires --elastic-shape-response')
        config['learned_elastic_shape_direction']=False
    from wp_vbd.inference_policy import configure
    from wp_vbd.shared_material_correction import apply_override
    apply_override(config,args.shared_material_correction,omit=args.omit_final_material_correction)
    config=configure(config,args.execution_policy)
    if args.resident_static_structure:
        config['resident_static_structure'] = True
    if args.kinematic_cache is not None:
        config['inference_kinematics_cache'] = args.kinematic_cache
    network=MixedSolver(config).to(args.device).eval()
    missing,unexpected=network.load_state_dict(stored['model'],strict=False)
    expected_extra=({key for key in stored['model'] if key.startswith('elastic_shape_head.')}
                    if args.analytic_elastic_shape_response else set())
    if unexpected and set(unexpected)!=expected_extra:raise ValueError('Unexpected checkpoint fields: '+str(unexpected))
    if missing:raise ValueError('Checkpoint is missing required model fields: '+str(missing))
    if network.residual_optimizer is None:
        network.config['line_search']=[2.**(-i) for i in range(13)]
    from wp_vbd.neural_precision import NeuralPrecision
    backbone = network.learned_iteration_module
    precision = NeuralPrecision(backbone, args.neural_precision, inference_device)
    if args.self_contact:
        from wp_vbd.self_contact_scene import export_model as export_self
        from wp_vbd.self_contact_runtime import SelfContactExampleSolver
        scene = export_self(e.model, configuration, 'research.w1_bag', newton, e.sim_dt, args.device,
                            motion_budget=args.motion_budget, full_surface=True, allow_mimic=True,
                            broad_phase='gpu_bvh' if args.device.startswith('cuda') else 'kdtree')
        solver_type = SelfContactExampleSolver
    else:
        scene=export_model(e.model,configuration,'research.w1_bag',newton,e.sim_dt,args.device)
        solver_type = SurfaceJointExampleSolver
    receiving_shell_readout = None
    if args.receiving_shell_rigid_readout is not None:
        from wp_vbd.geometry_readout_bank import install_receiving_shell_readout

        receiving_shell_readout = install_receiving_shell_readout(network.direct_response, args.receiving_shell_rigid_readout)
        scene.metadata['receiving_shell_readout_owner'] = e.model.particle_count + e.payload_id
    backbone_replay = None
    neural_bridge = None
    temporal_bridge = None
    surface_message_bridge = None
    if args.neural_device:
        from wp_vbd.neural_device_bridge import BackboneDeviceBridge
        neural_bridge = BackboneDeviceBridge(
            backbone, inference_device, capture=args.backbone_graphs,
            allow_autocast=args.neural_precision == 'bf16', graph_capacity=args.backbone_graph_capacity)
        backbone._backbone_replay = neural_bridge
    elif args.backbone_graphs:
        from wp_vbd.neural_cuda_graph import BackboneReplay
        backbone_replay = BackboneReplay(backbone, maximum_entries=args.backbone_graph_capacity, row_bucket=64, allow_mixed=True,
                                         allow_autocast=args.neural_precision == 'bf16')
        backbone._backbone_replay = backbone_replay
    if args.temporal_on_neural_device:
        from wp_vbd.neural_device_bridge import TemporalDeviceBridge

        temporal = network.direct_response.temporal
        if temporal is None:
            parser.error('Temporal CUDA routing requires a checkpoint with accepted-state temporal memory')
        temporal_bridge = TemporalDeviceBridge(temporal, inference_device, capture=args.backbone_graphs,
                                               resident_history=args.resident_temporal_history,
                                               pinned_features=args.packed_temporal_feature_upload)
        temporal.cuda_replay = temporal_bridge
        temporal.retain_spatial_latent = True
        alignment = getattr(network.direct_response, 'spatial_alignment', None)
        if alignment is not None:
            alignment.to(inference_device)
    if args.surface_messages_on_neural_device:
        from wp_vbd.neural_device_bridge import SurfaceMessageDeviceBridge

        surface = network.direct_response.surface_additive
        if surface is None:
            parser.error('CUDA surface messages require an existing surface additive decoder')
        surface_message_bridge = SurfaceMessageDeviceBridge(surface, inference_device, capture=args.backbone_graphs)
        surface.message_device_bridge = surface_message_bridge
    if args.backbone_graphs:
        scene.metadata['reuse_neural_partition'] = True
    if args.compact_terminal_rows:
        scene.metadata['compact_surface_terminal_rows'] = True
    scene.metadata.update(detection_motion_budget=args.motion_budget,bounded_motion_forecast_target_only=True,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',independent_object_motion_modes=True,joint_tree_extra_columns=8,
        separate_coarse_ray_step=True,soft_tangent_support_scale=args.soft_tangent_support_scale,rigid_tangent_support_scale=64.,
        force_aware_material_anticipation=True,compact_numerical_diagnostics=bool(config.get('resident_static_structure',False)) and not args.full_diagnostics,
        repair_native_mimic_roundoff=True,repair_metric_ray_roundoff=True,elastic_shape_response=args.elastic_shape_response)
    scene.metadata['articulated_pose_graph'] = args.articulated_pose_graph
    scene.metadata['articulated_pose_cpu_kernel'] = args.articulated_pose_cpu_kernel
    scene.metadata['surface_witness_cpu_kernel'] = args.surface_witness_cpu_kernel
    scene.metadata['static_world_contact_compliance'] = args.static_world_contact_compliance
    scene.metadata['static_soft_tangent_support_scale'] = args.static_soft_tangent_support_scale
    scene.metadata['free_soft_tangent_support_scale'] = args.free_soft_tangent_support_scale
    scene.metadata['articulated_pose_trace'] = args.device == 'cpu' and args.resident_static_structure
    scene.metadata['prismatic_mimic_rows'] = args.execution_policy == 'assembly'
    scene.metadata['reuse_satisfied_mimic_constraints'] = args.reuse_satisfied_mimic_constraints
    scene.metadata['single_axis_joint_rows'] = args.execution_policy == 'assembly'
    scene.metadata['project_passive_shell_momentum'] = args.project_passive_shell_momentum
    scene.metadata['stationary_shell_friction'] = args.stationary_shell_friction
    scene.metadata['project_passive_shell_spin'] = args.project_passive_shell_spin
    scene.metadata['bound_passive_shell_energy'] = args.bound_passive_shell_energy
    scene.metadata['bound_shell_endpoint_rates'] = args.bound_shell_endpoint_rates
    scene.metadata['step_scaled_quiet_shell_grasp_energy'] = args.step_scaled_quiet_shell_grasp_energy
    scene.metadata['quiet_shell_step_energy_intervals'] = 0
    scene.metadata['damp_stalled_shell_rates'] = args.damp_stalled_shell_rates
    scene.metadata['reconcile_blocked_shell_rates'] = args.reconcile_blocked_shell_rates
    scene.metadata['forecast_shell_transport'] = args.forecast_shell_transport
    scene.metadata['forecast_loaded_shell_transport'] = args.forecast_loaded_shell_transport
    scene.metadata['step_scaled_shell_energy_tolerance'] = args.step_scaled_shell_energy_tolerance
    scene.metadata['damp_shell_strain_rates'] = args.damp_shell_strain_rates
    scene.metadata['bound_loaded_shell_energy'] = args.bound_loaded_shell_energy
    scene.metadata['bound_single_sided_shell_momentum'] = args.bound_single_sided_shell_momentum
    scene.metadata['bound_shell_drive_work'] = args.bound_shell_drive_work
    scene.metadata['physical_shell_contact_work'] = args.physical_shell_contact_work
    scene.metadata['coupled_surface_overlap_repair'] = args.reactive_contact
    scene.metadata['contact_repair_approach_m'] = args.contact_repair_approach
    scene.metadata['cloth_only_overlap_projection'] = args.cloth_only_overlap_projection
    scene.metadata['retry_near_shell_overlap_m'] = args.retry_near_shell_overlap_m
    scene.metadata['repair_articulated_contact'] = args.reactive_contact
    scene.metadata['reactive_surface_load'] = args.reactive_articulated_surface_load
    scene.metadata['reactive_articulated_surface_load'] = args.reactive_articulated_surface_load
    if args.soft_jaw_drive_overlap_m is not None or args.balance_shell_jaw_pressure_m is not None:
        if args.soft_jaw_drive_overlap_m is not None and (
                network.direct_response is None or network.direct_response.joint_drive is None):
            parser.error('Paper jaw pressure requires the shared joint-coordinate readout')
        labels = {name.rsplit('/', 1)[-1]: i for i, name in enumerate(e.model.joint_label)}
        children = e.model.joint_child.numpy()
        fingers = [int(children[labels[f'LEFT_FINGER{i}_JOINT']]) for i in (1, 2)]
        scene.soft_jaw_drive_owners = torch.tensor(fingers, device=scene.device) + e.model.particle_count
        scene.metadata['soft_jaw_drive_overlap_m'] = args.soft_jaw_drive_overlap_m
        scene.metadata['balance_shell_jaw_pressure_m'] = args.balance_shell_jaw_pressure_m
        scene.metadata['quiet_shell_jaw_pressure_search_m'] = args.quiet_shell_jaw_pressure_search_m
        scene.metadata['quiet_shell_jaw_pressure_receiving_only'] = args.quiet_shell_jaw_pressure_receiving_only
    scene.metadata['coupled_shell_contact_load'] = args.coupled_shell_contact_load
    if args.finer_shell_grasp_travel_m is not None:
        scene.metadata['finer_shell_grasp_travel_m'] = args.finer_shell_grasp_travel_m
    if args.finer_rigid_payload_approach_m is not None:
        scene.metadata['finer_rigid_payload_approach_m'] = args.finer_rigid_payload_approach_m
    if args.finer_rigid_payload_realized_travel_m is not None:
        scene.metadata['finer_rigid_payload_realized_travel_m'] = args.finer_rigid_payload_realized_travel_m
        scene.metadata['record_finer_material_transport'] = True
    scene.metadata['coarse_separating_rigid_payload'] = args.coarse_separating_rigid_payload
    scene.metadata['coarse_clear_rigid_payload'] = args.coarse_clear_rigid_payload
    scene.metadata['coarse_protected_rigid_grasp'] = args.coarse_protected_rigid_grasp
    scene.metadata['loaded_shell_minimum_area_ratio'] = args.loaded_shell_minimum_area_ratio
    scene.metadata['couple_shell_drive_repair'] = args.couple_shell_drive_repair
    scene.metadata['zero_unloaded_drive_bias'] = args.zero_unloaded_drive_bias
    scene.metadata['project_shell_contact_rates'] = args.project_shell_contact_rates
    scene.metadata['project_shell_contact_friction'] = args.project_shell_contact_friction
    scene.metadata['project_shell_contact_transport'] = args.project_shell_contact_transport
    scene.metadata['integrate_shell_grasp_friction'] = args.integrate_shell_grasp_friction
    if args.shell_impact_travel is not None:
        scene.metadata.update(shell_impact_travel_m=args.shell_impact_travel,
                              shell_impact_minimum_dt=args.minimum_dt,
                              shell_impact_payload_owner=e.model.particle_count + e.payload_id)
    if args.swept_table_contact:
        table = e.model.shape_label.index('packing_table')
        pose = wp.to_torch(e.model.shape_transform)[table].to(scene.rest_x)
        size = wp.to_torch(e.model.shape_scale)[table].to(scene.rest_x)
        radius = wp.to_torch(e.model.particle_radius).to(scene.rest_x)
        scene.shell_static_box = (pose[:3], pose[3:], size, radius)
    scene.metadata['shell_minimum_area_ratio'] = args.shell_minimum_area_ratio
    scene.metadata['protect_loaded_shell_area'] = args.protect_loaded_shell_area
    scene.metadata['protected_shell_area_rings'] = args.protected_shell_area_rings
    scene.metadata['expand_rejected_collision_envelope'] = args.expand_rejected_collision_envelope
    scene.metadata['shell_principal_stretch_limit'] = args.shell_principal_stretch_limit
    if args.project_rigid_grasp_friction:
        scene.metadata['rigid_grasp_contact_owner'] = e.model.particle_count + e.payload_id
        scene.metadata['project_rigid_grasp_normal'] = args.project_rigid_grasp_normal
        scene.metadata['project_rigid_grasp_terminal_normal'] = args.project_rigid_grasp_terminal_normal
        scene.metadata['project_rigid_grasp_spin'] = args.project_rigid_grasp_spin
        scene.metadata['project_rigid_grasp_torsion'] = args.project_rigid_grasp_torsion
    if args.balance_passive_rigid_momentum:
        if not config.get('inertial_coupled_readout'):
            parser.error('Passive rigid momentum balance requires coupled inertial inference')
        scene.metadata.update(passive_support_momentum_owner=e.model.particle_count + e.payload_id,
                              project_passive_ground_rates=True,
                              bound_free_rigid_momentum=args.bound_free_rigid_momentum,
                              bound_rigid_shell_rebound=args.bound_rigid_shell_rebound,
                              dissipate_pinned_shell_contact=args.dissipate_shell_cube_contact,
                              dissipate_shell_cube_side_contact=args.dissipate_shell_cube_side_contact,
                              swept_shell_payload_compression=args.swept_shell_payload_compression,
                              resolve_shell_payload_friction_patch=args.resolve_shell_payload_friction_patch,
                              balance_free_shell_payload=args.balance_free_shell_payload)
    if args.passive_rigid_flat_patch:
        from wp_vbd.rigid_support_readout import install_flat_patch

        install_flat_patch(scene, e.model, e.payload_id, newton)
    if args.reactive_rigid_prismatic_drives:
        if not config.get('inertial_joint_coordinates'):
            parser.error('Reactive rigid prismatic drives require the shared joint-coordinate readout')
        scene.metadata['prismatic_contact_payload'] = e.model.particle_count + e.payload_id
        if args.coupled_rigid_grasp_load:
            scene.metadata.update(couple_rigid_grasp_load=True, use_explicit_prismatic_reaction=True,
                                  rigid_grasp_normal_sweeps=3)
    if args.surface_tangent_history:
        scene.metadata.update(surface_tangent_memory=True,surface_tangent_history_capacity=8192,
                              surface_tangent_gpu_search=args.surface_tangent_gpu_search,
                              surface_tangent_cpu_search=args.surface_tangent_cpu_search,
                              surface_tangent_witness_transport=args.surface_tangent_witness_transport,
                              compact_surface_tangent_history=args.compact_surface_tangent_history)
    if args.self_contact:
        import wp_vbd.self_contact_system as physics
    else:
        import wp_vbd.surface_joint_system as physics
    original_diagnostics=physics.diagnostics
    force_owners = scene.joint_spec.owners.new_tensor([16, 17, 7, 8]) + e.model.particle_count
    table_shape = e.model.shape_label.index('packing_table') if args.record_table_traction else None
    def diagnostics(scene,result):
        value=original_diagnostics(scene,result)
        owners=scene.candidates.soft.ports.owners[:,0]
        load=result['soft_rows']['normal_load'][0]
        loads=torch.where(force_owners[:, None] == owners, load, 0.).sum(-1)
        value['left_finger_normal_load_N'] = loads[:2]
        value['right_finger_normal_load_N'] = loads[2:]
        if table_shape is not None:
            contacts = scene.candidates.soft
            rows = result['soft_rows']
            support = (contacts.shape == table_shape) & (contacts.normal[:, 2] > .7) & rows['active'][0]
            tangent = torch.where(support[:, None], rows['tangent_force'][0], 0.)
            normal = torch.where(support, load, 0.)
            capacity = normal * scene.candidates.soft_material.friction
            value['table_traction'] = torch.cat((tangent.sum(dim=0), torch.stack((
                (normal * contacts.normal[:, 2]).sum(), capacity.sum(), tangent.norm(dim=-1).sum(),
                support.sum().to(normal.dtype)))))
        return value
    physics.diagnostics=diagnostics
    solver=solver_type(network,scene,e.sim_dt,wp,newton,e.model,e.state_0)
    solver.learned = not args.disable_learning
    if args.compact_motion_budget:
        solver.enable_compact_collision(*args.compact_motion_budget)
    fallback = None
    if args.rigid_grasp_fallback_checkpoint:
        from wp_vbd.inertial_fallback import InertialFallback

        weight_path = args.rigid_grasp_fallback_checkpoint
        stored_fallback = torch.load(weight_path, weights_only=True, map_location='cpu')
        fallback_config = configure(stored_fallback['model_config'], args.execution_policy)
        fallback_config.update(mimic_metric_tangent=args.mimic_metric_tangent,
                               contact_aware_warm_start=args.contact_aware_warm_start,
                               periodic_bending=args.periodic_bending)
        fallback = MixedSolver(fallback_config).to(args.device).eval()
        fallback.load_state_dict(stored_fallback['model'], strict=True)
        solver.inertial_fallback = InertialFallback(network,fallback,maximum_analytic_dt=min(e.sim_dt,1/120),
            support_approach_margin=.005,rigid_grasp_owner=e.model.particle_count+e.payload_id)
        fallback_sha = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    if args.collision_graph:
        solver.oracle.enable_collision_graph()
        for oracle in getattr(solver, 'compact_oracles', ()):
            oracle.enable_collision_graph()
    if (config.get('analytic_predictor_rounds',0) or args.shell_impact_travel is not None) and not args.adaptive:
        from wp_vbd.adaptive_step import AdaptiveStepConfig
        minimum_dt = args.minimum_dt if args.shell_impact_travel is not None else 1/600
        solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=e.sim_dt,minimum_dt=minimum_dt,
            maximum_attempts=256,maximum_substeps=128),maximum_direct_substeps=args.maximum_direct_substeps)
    adaptive_phase=['initial']
    if args.adaptive:
        from wp_vbd.adaptive_step import AdaptiveStepConfig
        solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=args.maximum_dt,minimum_dt=args.minimum_dt),
                                     maximum_direct_substeps=args.maximum_direct_substeps)
        def update_adaptive_control(time_value):
            adaptive_phase[0]=controller(e,time_value,wp)
        solver.adaptive_control_callback=update_adaptive_control
        solver.adaptive_control_only_updates_motor_targets = True
        solver.adaptive_event_times=tuple(float(point[0]) for _,_,_,points in e.waypoints for point in points)
    if len(scene.fixed_particle_ids) or e.model.attachment_particle_body_count:raise AssertionError('The paper bag must be unpinned and unattached')
    def count(*args):
        nonlocal nn_calls
        nn_calls+=1
    network.learned_iteration_module.register_forward_hook(count)
    if fallback is not None:
        fallback.protected_response.hierarchy.register_forward_hook(count)
    checkpoint_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    record();save('initial_state.npz')
    def areas(x):
        p=x[e.bag_faces].astype(np.float64);return np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=-1)
    reference=areas(positions[0]);prefix=None
    if args.resume:
        source=args.resume.expanduser().resolve();parent=json.loads((source/'run.json').read_text())
        previous_static_scale=parent.get('static_soft_tangent_support_scale')
        if args.static_soft_tangent_support_scale is None:
            args.static_soft_tangent_support_scale=previous_static_scale
            scene.metadata['static_soft_tangent_support_scale']=previous_static_scale
        elif previous_static_scale != args.static_soft_tangent_support_scale:
            raise ValueError('Static soft tangential support changed across continuation')
        previous_free_scale = parent.get('free_soft_tangent_support_scale')
        if args.free_soft_tangent_support_scale is None:
            args.free_soft_tangent_support_scale = previous_free_scale
            scene.metadata['free_soft_tangent_support_scale'] = previous_free_scale
        elif previous_free_scale != args.free_soft_tangent_support_scale:
            raise ValueError('Free rigid body tangential support changed across continuation')
        if parent.get('model_unroll', stored_model_config.get('unroll')) != config.get('unroll'):
            raise ValueError('Residual update count changed across continuation')
        if parent.get('learning_enabled', True) != solver.learned:
            raise ValueError('Learned update policy changed across continuation')
        if (parent.get('mimic_metric_tangent',False)!=config.get('mimic_metric_tangent',False) or
                parent.get('surface_tangent_history',False)!=args.surface_tangent_history or
                parent.get('surface_tangent_witness_transport',False)!=args.surface_tangent_witness_transport or
                parent.get('persistent_rigid_friction',False)!=bool(config.get('persistent_rigid_friction',False)) or
                parent.get('periodic_bending',False)!=args.periodic_bending or
                parent.get('residual_constraint_coarse',False)!=bool(config.get('residual_constraint_coarse',False)) or
                parent.get('residual_fixed_friction_potential',bool(stored_model_config.get('residual_fixed_friction_potential')))
                !=bool(config.get('residual_fixed_friction_potential')) or
                parent.get('residual_constraint_complete_tree',bool(stored_model_config.get('residual_constraint_complete_tree')))
                !=bool(config.get('residual_constraint_complete_tree'))):
            raise ValueError('Continuation must preserve the recorded projection/contact policy; use explicit legacy flags or start a fresh recording')
        for key,expected in [('checkpoint_sha256',checkpoint_sha),('asset_sha256',asset_sha),('newton_source',provenance),
                             ('physical_dt',e.sim_dt),('friction',args.friction),('mode','shared_network_inference'),('scene','research.w1_bag')]:
            if parent.get(key)!=expected:raise ValueError('Incompatible own-model record: '+key)
        if parent.get('bag_profile','stiff')!=args.bag_profile:raise ValueError('Paper material profile changed across continuation')
        if parent.get('self_contact', False) != args.self_contact:
            raise ValueError('Paper self-contact changed across continuation')
        if parent.get('bag_grip','horizontal')!=args.bag_grip:raise ValueError('Bag grip changed across continuation')
        if parent.get('detection_motion_budget_m',.003)!=args.motion_budget:
            raise ValueError('Detection motion budget changed across continuation')
        if parent.get('finer_shell_grasp_travel_m') != args.finer_shell_grasp_travel_m:
            raise ValueError('Shell grasp refinement changed across continuation')
        if parent.get('swept_shell_payload_compression', False) != args.swept_shell_payload_compression:
            raise ValueError('Shell payload compression changed across continuation')
        if parent.get('coarse_clear_rigid_payload', False) != args.coarse_clear_rigid_payload:
            parser.error('A continuation must preserve the certified rigid-payload clearance cadence')
        if parent.get('coarse_protected_rigid_grasp', False) != args.coarse_protected_rigid_grasp:
            parser.error('A continuation must preserve the rigid grasp cadence')
        if parent.get('quiet_shell_jaw_pressure_search_m') != args.quiet_shell_jaw_pressure_search_m:
            parser.error('A continuation must preserve the quiet jaw witness search')
        if parent.get('quiet_shell_jaw_pressure_receiving_only', False) != args.quiet_shell_jaw_pressure_receiving_only:
            parser.error('A continuation must preserve receiving-only jaw correction')
        if parent.get('forecast_loaded_shell_transport', False) != args.forecast_loaded_shell_transport:
            raise ValueError('Loaded-shell forecasting changed across continuation')
        if parent.get('neural_precision', {}).get('policy', 'fp32') != args.neural_precision:
            raise ValueError('Neural arithmetic precision changed across continuation')
        if parent.get('bag_material',BAG_PROFILES['stiff'])!=e.bag_material:
            raise ValueError('Paper material coefficients changed across continuation')
        if any(parent['forbidden_solver_calls'].values()) or parent['teacher_trajectory_reads']:raise ValueError('Independent own-model record required')
        prefix=dict(np.load(source/'trajectory.npz'));restore=args.resume_frame
        if restore is None:restore=len(prefix['physical_time'])-2
        if restore<0 or len(prefix['physical_time'])<restore+2 or restore>=args.frames:raise ValueError('Saved frame plus matching next frame required')
        for i in range(restore+1):
            if i:
                controller(e,(i-1)*e.frame_dt,wp)
                if not np.array_equal(e.control.joint_target_q.numpy(),prefix['motor_target'][i]):raise ValueError('Changed motor target prefix')
            e.state_0.body_q.assign(prefix['body_pose'][i]);current=solver.read(e.state_0)
            angle=scene.joint_coordinates(current,solver.history['joint_angle_prev']).axis[...,3]
            solver.history['joint_angle_prev']=torch.where(scene.joint_spec.angular_mode==1,angle,0.).detach()
        for field,key in [('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')]:getattr(e.state_0,field).assign(prefix[key][restore])
        for values,key in [(positions,'particle_position'),(bodies,'body_pose'),(times,'physical_time'),(velocities,'particle_velocity'),(body_velocities,'body_velocity'),(tools,'tool_position'),(targets,'motor_target')]:values[:]=list(prefix[key][:restore+1])
        phases[:]=list(prefix['phase'][:restore]);frame=restore;step=restore*args.substeps;solver.steps=step;solver.physical_time=float(times[-1]);solver.history['pin_initialized'].fill_(True)
        if (source/'grasp_forces.json').exists():
            forces[:]=[row for row in json.loads((source/'grasp_forces.json').read_text()) if row['time']<=times[-1]]
        ratios=np.asarray([areas(x)/reference for x in positions]);minimum_area=float(ratios.min());maximum_area=float(ratios.max())
        continuation={'source':str(source),'reused_frames':restore,'trajectory_sha256':hashlib.sha256((source/'trajectory.npz').read_bytes()).hexdigest(),'first_continuation_frame_verified':False}
        previous_support=parent.get('soft_tangent_support_scale',64.)
        transition=(parent.get('grasp_continuation') or {}).get('soft_tangent_support_transition')
        if transition and restore<transition['after_verified_frame']:previous_support=transition['from']
        if previous_support!=args.soft_tangent_support_scale:
            scene.metadata['soft_tangent_support_scale']=previous_support
            continuation['soft_tangent_support_transition']={'from':previous_support,'to':args.soft_tangent_support_scale,
                'after_verified_frame':restore+1,'physical_material_and_coulomb_cap_unchanged':True}
        if parent.get('elastic_shape_response',False)!=args.elastic_shape_response:
            scene.metadata['elastic_shape_response']=parent.get('elastic_shape_response',False)
            continuation['elastic_shape_response_transition']={'from':parent.get('elastic_shape_response',False),
                'to':args.elastic_shape_response,'after_verified_frame':restore+1,'neural_weights_and_physical_material_unchanged':True}
    sources=[Path(__file__).resolve(),*sorted((ROOT/'src/wp_vbd').glob('*.py'))]
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for relative,expected in source_hashes.items():
        payload=(ROOT/relative).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=expected:raise RuntimeError('Implementation changed while freezing this run')
        target=args.output/'implementation_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
    (args.output/'implementation_snapshot_manifest.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    from wp_vbd.frame_timing import FrameTiming
    timing=FrameTiming(inference_device,live=args.window)
    phase_timing = {}
    settle_dt = e.frame_dt / args.settle_substeps if args.settle_substeps is not None else None
    settled_first_frame = None
    def report(status):
        r=dict(execution_policy=args.execution_policy,status=status,mode='shared_network_inference',scene='research.w1_bag',asset=str(args.asset),asset_sha256=asset_sha,
            checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=checkpoint_sha,checkpoint_step=stored['step'],newton_source=provenance,
            device=args.device,physics_device=str(e.model.device),frames_completed=frame,frames_requested=args.frames,
            physical_seconds=solver.physical_time,
            physical_substeps=step,physical_dt=e.sim_dt,substeps=args.substeps,model_unroll=config.get('unroll',4),
            settle_substeps=args.settle_substeps,settle_first_frame=settled_first_frame,
            learning_enabled=not args.disable_learning,
            requested_interval_dt=args.request_dt if args.adaptive else e.frame_dt,
            detection_motion_budget_m=args.motion_budget,nn_backbone_calls=nn_calls,wall_seconds=time.perf_counter()-begin,
            finer_shell_grasp_travel_m=args.finer_shell_grasp_travel_m,
            finer_rigid_payload_approach_m=args.finer_rigid_payload_approach_m,
            finer_rigid_payload_realized_travel_m=args.finer_rigid_payload_realized_travel_m,
            coarse_separating_rigid_payload=args.coarse_separating_rigid_payload,
            coarse_clear_rigid_payload=args.coarse_clear_rigid_payload,
            coarse_protected_rigid_grasp=args.coarse_protected_rigid_grasp,
            frame_timing=timing.report(),
            phase_timing=phase_timing,
            batched_frame_readback=args.batched_frame_readback,resident_static_structure=bool(config.get('resident_static_structure',False)),
            surface_tangent_gpu_search=args.surface_tangent_gpu_search,
            surface_tangent_cpu_search=args.surface_tangent_cpu_search,
            compact_surface_tangent_history=args.compact_surface_tangent_history,
            current_phase=phases[-1] if phases else 'initial',particle_count=e.model.particle_count,triangle_count=e.model.tri_count,
            payload_body_id=e.payload_id,friction=args.friction,bag_profile=args.bag_profile,bag_grip=args.bag_grip,bag_material=e.bag_material,
            track_bag_rim_during_grasp=args.track_bag_rim_during_grasp,
            track_bag_mouth_for_release=args.track_bag_mouth_for_release,
            receiving_shell_rigid_readout=None if receiving_shell_readout is None else {
                **receiving_shell_readout,
                'contact_conditioned_calls': network.direct_response.rigid_contact_readout.receiving_shell_calls},
            current_bag_deformation=deformation_metrics(e.bag_rest,positions[-1]),
            soft_tangent_support_scale=args.soft_tangent_support_scale,
            static_soft_tangent_support_scale=args.static_soft_tangent_support_scale,
            free_soft_tangent_support_scale=args.free_soft_tangent_support_scale,
            active_soft_tangent_support_scale=scene.metadata['soft_tangent_support_scale'],
            elastic_shape_response=args.elastic_shape_response,active_elastic_shape_response=scene.metadata['elastic_shape_response'],
            learned_elastic_shape_direction=bool(config.get('learned_elastic_shape_direction',False)),
            elastic_shape_mode_diagnostic=getattr(scene,'elastic_shape_mode_diagnostic',{}),
            full_authored_timeline_recorded=frame==args.frames and times[-1]>=DURATION-1e-9,
            minimum_recorded_triangle_area_ratio=minimum_area,maximum_recorded_triangle_area_ratio=maximum_area,
            minimum_robot_visual_table_clearance_m=min((row['minimum_robot_visual_table_clearance_m'] for row in clearances if row['minimum_robot_visual_table_clearance_m'] is not None), default=None),
            forbidden_solver_calls=calls,teacher_trajectory_reads=0,optimizer_updates=0,grasp_continuation=continuation,
            source_sha256=source_hashes,failure=failure,
            scope='Coarse open paper shell derived from referenced dimensions, upright initially, no handles, no particle self-contact. Robot motors only. Dynamic robot, bag and cube. No native dynamics or source-demo execution.')
        r['model_architecture']=network.architecture_id
        r['residual_constraint_coarse']=bool(network.config.get('residual_constraint_coarse', False))
        r['residual_constraint_complete_tree']=bool(network.config.get('residual_constraint_complete_tree', False))
        r['residual_fixed_friction_potential']=bool(network.config.get('residual_fixed_friction_potential', False))
        r['surface_tangent_witness_transport']=args.surface_tangent_witness_transport
        r['self_contact']=args.self_contact
        r['compact_surface_terminal_rows'] = args.compact_terminal_rows
        r['compact_motion_budgets_m'] = args.compact_motion_budget
        r['kinematic_cache'] = getattr(network, 'last_kinematics_cache', None)
        r['analytic_predictor_rounds'] = 0 if config.get('direct_inertial_prediction') else config.get('analytic_predictor_rounds', 0)
        r['inertial_port_all_phases'] = bool(config.get('inertial_contact_port_all_phases'))
        r['project_passive_shell_momentum'] = args.project_passive_shell_momentum
        r['swept_table_contact'] = args.swept_table_contact
        r['shell_impact_travel_m'] = args.shell_impact_travel
        r['stationary_shell_friction'] = args.stationary_shell_friction
        r['project_passive_shell_spin'] = args.project_passive_shell_spin
        r['bound_passive_shell_energy'] = args.bound_passive_shell_energy
        r['bound_shell_endpoint_rates'] = args.bound_shell_endpoint_rates
        r['step_scaled_quiet_shell_grasp_energy'] = args.step_scaled_quiet_shell_grasp_energy
        r['quiet_shell_step_energy_intervals'] = scene.metadata['quiet_shell_step_energy_intervals']
        r['separating_rigid_payload_proposals'] = scene.metadata.get('separating_rigid_payload_proposals', 0)
        r['coarse_clear_payload_accepted'] = scene.metadata.get('coarse_clear_payload_accepted', 0)
        r['coarse_clear_payload_subdivisions'] = scene.metadata.get('coarse_clear_payload_subdivisions', 0)
        r['coarse_held_payload_accepted'] = scene.metadata.get('coarse_held_payload_accepted', 0)
        r['coarse_held_payload_subdivisions'] = scene.metadata.get('coarse_held_payload_subdivisions', 0)
        r['damp_stalled_shell_rates'] = args.damp_stalled_shell_rates
        r['reconcile_blocked_shell_rates'] = args.reconcile_blocked_shell_rates
        r['forecast_shell_transport'] = args.forecast_shell_transport
        r['forecast_loaded_shell_transport'] = args.forecast_loaded_shell_transport
        r['loaded_shell_transport_forecasts'] = scene.metadata.get('loaded_shell_transport_forecasts', 0)
        r['step_scaled_shell_energy_tolerance'] = args.step_scaled_shell_energy_tolerance
        r['damp_shell_strain_rates'] = args.damp_shell_strain_rates
        r['bound_loaded_shell_energy'] = args.bound_loaded_shell_energy
        r['bound_single_sided_shell_momentum'] = args.bound_single_sided_shell_momentum
        r['bound_shell_drive_work'] = args.bound_shell_drive_work
        r['physical_shell_contact_work'] = args.physical_shell_contact_work
        r['project_rigid_grasp_friction'] = args.project_rigid_grasp_friction
        r['project_rigid_grasp_normal'] = args.project_rigid_grasp_normal
        r['project_rigid_grasp_terminal_normal'] = args.project_rigid_grasp_terminal_normal
        r['project_rigid_grasp_spin'] = args.project_rigid_grasp_spin
        r['project_rigid_grasp_torsion'] = args.project_rigid_grasp_torsion
        r['coupled_rigid_grasp_load'] = args.coupled_rigid_grasp_load
        r['reactive_contact'] = args.reactive_contact
        r['contact_repair_approach_m'] = args.contact_repair_approach
        r['cloth_only_overlap_projection'] = args.cloth_only_overlap_projection
        r['retry_near_shell_overlap_m'] = args.retry_near_shell_overlap_m
        r['shell_minimum_area_ratio'] = args.shell_minimum_area_ratio
        r['protect_loaded_shell_area'] = args.protect_loaded_shell_area
        r['protected_shell_area_rings'] = args.protected_shell_area_rings
        r['expand_rejected_collision_envelope'] = args.expand_rejected_collision_envelope
        r['compact_envelope_escalations'] = solver.compact_envelope_escalations
        r['loaded_shell_minimum_area_ratio'] = args.loaded_shell_minimum_area_ratio
        r['shell_principal_stretch_limit'] = args.shell_principal_stretch_limit
        r['reactive_articulated_surface_load'] = args.reactive_articulated_surface_load
        r['coupled_shell_contact_load'] = args.coupled_shell_contact_load
        r['couple_shell_drive_repair'] = args.couple_shell_drive_repair
        r['zero_unloaded_drive_bias'] = args.zero_unloaded_drive_bias
        r['project_shell_contact_rates'] = args.project_shell_contact_rates
        r['project_shell_contact_friction'] = args.project_shell_contact_friction
        r['project_shell_contact_transport'] = args.project_shell_contact_transport
        r['integrate_shell_grasp_friction'] = args.integrate_shell_grasp_friction
        r['articulated_pose_cpu_kernel'] = args.articulated_pose_cpu_kernel
        r['surface_witness_cpu_kernel'] = args.surface_witness_cpu_kernel
        r['static_world_contact_compliance'] = args.static_world_contact_compliance
        r['cpu_threads'] = args.cpu_threads
        r['balance_passive_rigid_momentum'] = args.balance_passive_rigid_momentum
        r['passive_rigid_flat_patch'] = args.passive_rigid_flat_patch
        r['bound_free_rigid_momentum'] = args.bound_free_rigid_momentum
        r['bound_rigid_shell_rebound'] = args.bound_rigid_shell_rebound
        r['dissipate_shell_cube_contact'] = args.dissipate_shell_cube_contact
        r['dissipate_shell_cube_side_contact'] = args.dissipate_shell_cube_side_contact
        r['swept_shell_payload_compression'] = args.swept_shell_payload_compression
        r['resolve_shell_payload_friction_patch'] = args.resolve_shell_payload_friction_patch
        r['resolved_shell_payload_friction_patches'] = scene.metadata.get('resolved_shell_payload_friction_patches', 0)
        r['balance_free_shell_payload'] = args.balance_free_shell_payload
        r['reactive_rigid_prismatic_drives'] = args.reactive_rigid_prismatic_drives
        r['soft_jaw_drive_overlap_m'] = args.soft_jaw_drive_overlap_m
        r['balance_shell_jaw_pressure_m'] = args.balance_shell_jaw_pressure_m
        r['quiet_shell_jaw_pressure_search_m'] = args.quiet_shell_jaw_pressure_search_m
        r['quiet_shell_jaw_pressure_receiving_only'] = args.quiet_shell_jaw_pressure_receiving_only
        if fallback is not None:
            r['fallback_checkpoint_sha256'] = fallback_sha
            r['fallback_routes'] = dict(solver.inertial_fallback.committed)
            r['fallback_route_physical_seconds'] = dict(solver.inertial_fallback.committed_seconds)
            r['fallback_attempts'] = dict(solver.inertial_fallback.counts)
        r['collision_graph_captured'] = solver.oracle.collision_graph is not None
        r['backbone_graph_replay'] = backbone_replay.report() if backbone_replay else None
        r['temporal_device_bridge'] = temporal_bridge.report() if temporal_bridge else None
        r['surface_message_device_bridge'] = surface_message_bridge.report() if surface_message_bridge else None
        r['neural_device_bridge'] = neural_bridge.report() if neural_bridge else None
        r['neural_precision'] = precision.report()
        r['articulated_pose_graphs_captured'] = len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_replay', {}))
        r['articulated_pose_traces'] = len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_trace', {}))
        r['reuse_satisfied_mimic_constraints'] = args.reuse_satisfied_mimic_constraints
        r['satisfied_mimic_retraction_skips'] = scene.metadata.get('satisfied_mimic_retraction_skips', 0)
        r['mimic_metric_tangent']=config.get('mimic_metric_tangent',False)
        r['surface_tangent_history']=args.surface_tangent_history
        r['persistent_rigid_friction']=bool(config.get('persistent_rigid_friction',False))
        r['periodic_bending']=args.periodic_bending
        r['contact_aware_warm_start']=bool(config.get('contact_aware_warm_start',False))
        r['analytic_elastic_postsolve']=bool(config.get('analytic_elastic_postsolve',False))
        from wp_vbd.shared_material_correction import statistics as material_statistics
        r['material_correction']=material_statistics(network)
        r['adaptive_steps']=solver.adaptive_stepper is not None
        r['maximum_direct_substeps']=args.maximum_direct_substeps
        r['adaptive_retries']=solver.adaptive_retries
        r['adaptive_recovery_modes']=solver.adaptive_recovery_counts
        r['adaptive_response_rounds']=solver.adaptive_network_rounds
        r['adaptive_min_accepted_dt_s']=solver.adaptive_min_accepted_dt
        if solver.adaptive_stepper is not None and solver.last_diagnostic:
            r['last_adaptive_interval']=solver.last_diagnostic.get('adaptive')
        cache=getattr(scene,'_response_index_workspace',None)
        if cache is not None:r['response_index_cache']=cache.report()
        from wp_vbd.diagnostic_io import to_plain
        temporary=args.output/'run.tmp';temporary.write_text(json.dumps(to_plain(r),indent=2)+'\n');temporary.replace(args.output/'run.json')
    from wp_vbd.live_view import LiveView
    live=LiveView(e.model,enabled=args.window,position=(2.,-1.5,1.8),target=(.3,0.,1.12))
    report('RUNNING')
    try:
        with torch.no_grad():
            while frame<args.frames:
                frame_start=timing.begin()
                starting_steps, starting_calls = step, nn_calls
                refresh_bag_feedback(e, frame*(args.request_dt if args.adaptive else e.frame_dt))
                phase='adaptive' if args.adaptive else controller(e,frame*e.frame_dt,wp)
                interval = args.request_dt if args.adaptive else e.sim_dt
                repetitions = 1 if args.adaptive else args.substeps
                if settle_dt is not None and phase == 'settle in bag':
                    if settled_first_frame is None:
                        from wp_vbd.adaptive_step import AdaptiveStepConfig

                        solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=settle_dt,
                            minimum_dt=args.minimum_dt), maximum_direct_substeps=args.maximum_direct_substeps)
                        settled_first_frame = frame + 1
                    interval, repetitions = settle_dt, args.settle_substeps
                for _ in range(repetitions):
                    e.state_0.clear_forces();e.state_1.clear_forces()
                    solver.step(e.state_0,e.state_1,e.control,None,interval)
                    if args.neural_precision != 'fp32':
                        precision.verify_physical_boundary()
                    e.state_0,e.state_1=e.state_1,e.state_0
                    step=solver.steps
                if args.adaptive:
                    phase=adaptive_phase[0]
                frame+=1;phases.append(phase);record()
                loads=solver.last_diagnostic['left_finger_normal_load_N']
                frame_forces = {'time':times[-1],'left_finger_normal_load_N':loads.tolist()}
                if table_shape is not None:
                    tx, ty, tz, normal, capacity, traction, supports = solver.last_diagnostic['table_traction'].tolist()
                    frame_forces['table_traction'] = dict(tangent_force_sum_world_n=[tx, ty, tz],
                        upward_normal_load_n=normal, coulomb_capacity_n=capacity,
                        sum_of_tangent_force_norms_n=traction, active_rows=int(supports))
                forces.append(frame_forces)
                running=live.present(e.state_0,solver.physical_time)
                elapsed = timing.complete(frame_start)
                phase_work = phase_timing.setdefault(phase, dict(frames=0, work_seconds=0., substeps=0, network_calls=0))
                phase_work['frames'] += 1
                phase_work['work_seconds'] += elapsed
                phase_work['substeps'] += step - starting_steps
                phase_work['network_calls'] += nn_calls - starting_calls
                if not running:break
                ratio=areas(positions[-1])/reference;minimum_area=min(minimum_area,float(ratio.min()));maximum_area=max(maximum_area,float(ratio.max()))
                if continuation is not None and frame==continuation['reused_frames']+1:
                    errors={key:float(np.max(np.abs(value-prefix[key][frame]))) for key,value in [('particle_position',positions[-1]),('body_pose',bodies[-1]),('particle_velocity',velocities[-1]),('body_velocity',body_velocities[-1])]}
                    if max(errors['particle_position'],errors['body_pose'])>2e-7 or max(errors['particle_velocity'],errors['body_velocity'])>1e-5:raise ValueError('Continuation mismatch: '+str(errors))
                    continuation.update(first_continuation_frame_verified=True,maximum_errors=errors);print(json.dumps({'continuation_verified':errors}),flush=True)
                    scene.metadata['soft_tangent_support_scale']=args.soft_tangent_support_scale
                    scene.metadata['elastic_shape_response']=args.elastic_shape_response
                budget.observe()
                if frame%6==0 or frame==1:
                    report('RUNNING')
                if frame%12==0:
                    save('progress.npz')
                    temporary=args.output/'grasp_forces.tmp'
                    temporary.write_text(json.dumps(forces,indent=2)+'\n');temporary.replace(args.output/'grasp_forces.json')
                if frame%6==0 or frame==1:
                    print(json.dumps({'frame':frame,'time':times[-1],'phase':phase,'wall':time.perf_counter()-begin,'minimum_area':minimum_area,
                        'cube_lift':float(bodies[-1][e.payload_id,2]-bodies[0][e.payload_id,2]),'left_contact':forces[-1]['left_finger_normal_load_N']}),flush=True)
    except BaseException:
        failure=traceback.format_exc();print(failure,flush=True)
        if solver.last_diagnostic:(args.output/'failure_diagnostic.json').write_text(json.dumps(solver.last_diagnostic,default=lambda x:x.detach().cpu().tolist() if isinstance(x,torch.Tensor) else str(x),indent=2)+'\n')
    finally:
        live.close()
        precision.close()
        final={name:getattr(e.state_0,name).numpy().copy() for name in ('particle_q','particle_qd','body_q','body_qd')}
        final.update({'history__'+name:value.detach().cpu().numpy() for name,value in solver.history.items()})
        final['joint_target_q']=e.control.joint_target_q.numpy().copy()
        np.savez_compressed(args.output/'final_runtime_state.npz',**final)
        physics.diagnostics=original_diagnostics;save();measure_saved_clearance()
        report('FAILED' if failure else 'COMPLETE' if frame==args.frames else 'INTERRUPTED')
        (args.output/'table_visual_clearance.json').write_text(json.dumps(clearances,indent=2)+'\n');(args.output/'grasp_forces.json').write_text(json.dumps(forces,indent=2)+'\n')
        quality=assess_recording(args.output,json.loads((args.output/'run.json').read_text()))
        minimum=min(row['minimum_robot_visual_table_clearance_m'] for row in clearances if row['minimum_robot_visual_table_clearance_m'] is not None)
        quality['minimum_robot_visual_table_clearance_m']=minimum;quality['accepted']&=minimum>=-.001
        (args.output/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    if failure:sys.exit(1)
    print(args.output/'quality.json',flush=True)


if __name__=='__main__':main()

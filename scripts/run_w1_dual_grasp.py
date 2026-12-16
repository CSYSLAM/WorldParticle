"""Shared-network W1 demo: left rigid grasp and right soft grasp."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    repo_asset = ROOT / 'assets/robot_assets/w1-030/robot.urdf'
    bundled_asset = ROOT / '.local/replay_robot_assets/w1-030/robot.urdf'
    default_asset = repo_asset if repo_asset.is_file() else (
        bundled_asset if bundled_asset.is_file() else Path.home() / '下载/assets/w1-030/robot.urdf'
    )
    p.add_argument('--asset', type=Path, default=default_asset)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'model_releases/shared_vbd_v56_panel_flow/model.pt')
    from wp_vbd.inference_policy import POLICIES
    p.add_argument('--execution-policy',choices=POLICIES,default='reference')
    p.add_argument('--deterministic-kernels',action='store_true',
                   help='Keep deterministic arithmetic when using the fused CUDA policies')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--residual-constraint-coarse', action='store_true', help='Resolve the coupled joint constraints in each residual iteration')
    p.add_argument('--disable-learning', action='store_true',
                   help='Run a matched analytical residual ablation with the same physical safeguards')
    p.add_argument('--persistent-rigid-friction', action=argparse.BooleanOptionalAction, default=None,
                   help='Carry accepted rigid tangential force between physical substeps')
    p.add_argument('--frames',type=int)
    p.add_argument('--objects',choices=('blocks','cylinder_ball','cylinder_block','box_ball'),default='cylinder_ball')
    p.add_argument('--style',choices=('overhead','front','side'),default='side')
    p.add_argument('--friction',type=float,default=2.5)
    p.add_argument('--soft-lambda',type=float,help='Lame bulk parameter; front defaults to nearly incompressible rubber')
    p.add_argument('--rigid-size-scale', type=float, default=1., help='Relative size of the rigid payload')
    p.add_argument('--soft-size-scale', type=float, nargs=3, default=[1., 1., 1.], metavar=('X', 'Y', 'Z'),
                   help='Relative rest dimensions of the deformable payload')
    p.add_argument('--rigid-tangent-support-scale',type=float,help='Numerical friction support; side defaults to 64, other styles to 1')
    p.add_argument('--release',action='store_true',help='Gradually relax grip at 1.4 s, then allow a natural fall')
    p.add_argument('--resume-grasp',type=Path,help='Continue an independently recorded own-model grasp')
    p.add_argument('--resume-frame',type=int,default=84,help='Saved own-model frame to restore; verifies the following frame')
    p.add_argument('--substeps',type=int,default=3)
    p.add_argument('--motion-budget',type=float,default=.012)
    p.add_argument('--material-momentum-checkpoint', type=Path, help='Transfer the learned material response to the soft payload')
    p.add_argument('--material-strain-checkpoint', type=Path, help='Match the momentum checkpoint and substep cadence')
    p.add_argument('--grounded-material-checkpoints', type=Path, nargs=2, metavar=('MOMENTUM', 'STRAIN'),
                   help='Use the paired strain readout for the supported soft payload before its two-pad pinch')
    p.add_argument('--geometry-readout-bank', type=Path,
                   help='Choose fitted rigid and deformable readouts independently from the rest geometry')
    p.add_argument('--finer-material-checkpoints', type=Path, nargs=2, metavar=('MOMENTUM', 'STRAIN'),
                   help='Use 120 Hz material readouts for local subdivisions of a 60 Hz request')
    p.add_argument('--finer-grounded-material-checkpoints', type=Path, nargs=2, metavar=('MOMENTUM', 'STRAIN'),
                   help='Use cadence-matched supported material strain during finer steps')
    p.add_argument('--finer-material-before-hold', action='store_true',
                   help='Keep 120 Hz requests until the authored stationary hold')
    p.add_argument('--coarse-material-during-reach', action='store_true',
                   help='Let the contact approach check select the step size during the initial reach')
    p.add_argument('--coarse-reach-clearance-m', type=float,
                   help='Require measured pad-to-payload clearance before a coarse reach step')
    p.add_argument('--coarse-material-during-lift', action='store_true',
                   help='Let moving-contact guards determine each substep after both jaws have closed')
    p.add_argument('--coarse-material-during-retraction', action='store_true',
                   help='Let contact witnesses select the cadence while drawing back the lifted objects')
    p.add_argument('--finer-material-contact-approach', type=float, default=.002,
                   help='Subdivide when a moving grasp witness is within this distance in metres')
    p.add_argument('--finer-material-relative-speed', type=float,
                   help='Permit coarse time steps below this relative contact speed in metres per second')
    p.add_argument('--finer-material-contact-work', action='store_true',
                   help='Refine for loaded slip or closing witnesses that can reach physical contact')
    p.add_argument('--finer-material-realized-slip', action='store_true',
                   help='During fixed-target hold, forecast loaded slip from the previous accepted motion')
    p.add_argument('--finer-material-realized-slip-during-retraction', action='store_true',
                   help='Measure tangential slip during smooth retraction with fixed finger openings')
    p.add_argument('--finer-material-normal-speed', type=float,
                   help='Subdivide for faster closing normal material motion in metres per second')
    p.add_argument('--finer-rigid-grasp-approach', type=float,
                   help='Subdivide near unstable rigid grasp contacts at this distance in metres')
    p.add_argument('--finer-rigid-grasp-realized-slip', action='store_true',
                   help='Use accepted tangential transport in the rigid grasp cadence during a fixed-target hold')
    p.add_argument('--jaw-contact-projection', action='store_true',
                   help='Use reactive normal and friction projections on the soft grasp')
    p.add_argument('--settled-grasp-bulk-friction',action='store_true',
                   help='Use remaining contact friction to limit soft payload drift during a stationary hold')
    p.add_argument('--coarse-hold-jaw-friction', action='store_true',
                   help='Use both jaws’ measured compression to bound friction during a coarse hold step')
    p.add_argument('--coarse-hold-bulk-friction', action='store_true',
                   help='Share the coarse hold friction impulse between contact slip and payload drift')
    p.add_argument('--settled-grasp-terminal-rate', action=argparse.BooleanOptionalAction, default=False,
                   help='Apply the friction limit to the accepted soft grasp rate')
    p.add_argument('--settled-grasp-terminal-rate-on-hold', action='store_true',
                   help='Recompute the friction-limited terminal rate only for the stationary hold')
    p.add_argument('--settled-grasp-torsion-on-hold', action='store_true',
                   help='Use remaining measured pad friction to oppose soft payload twist around the pinch axis')
    p.add_argument('--material-jaw-normal-sweeps', type=int, choices=(1, 2, 3), default=1,
                   help='Reevaluate soft jaw pressure within the same position budget')
    p.add_argument('--learned-overlap-limit-m',type=float,
                   help='Limit new overlap before accepting the learned step')
    p.add_argument('--soft-jaw-overlap-limit-m', type=float,
                   help='Limit new overlap at the soft grasp while retaining the rigid contact allowance')
    p.add_argument('--soft-jaw-overlap-onset-m', type=float,
                   help='Activate the residual solver overlap potential on the soft-grasp fingers')
    overlap_phases = p.add_mutually_exclusive_group()
    overlap_phases.add_argument('--soft-jaw-overlap-before-hold', action='store_true',
                                help='Use the additional soft jaw overlap limit only before the final hold')
    overlap_phases.add_argument('--soft-jaw-overlap-during-lift', action='store_true',
                                help='Use the additional soft jaw overlap limit only during lift')
    p.add_argument('--learned-volume-floor',type=float,
                   help='Protect the soft payload against excessive element volume loss')
    p.add_argument('--learned-element-stretch-limit', type=float,
                   help='Limit excessive principal stretch of the soft payload elements')
    p.add_argument('--retraction-element-stretch-limit', type=float,
                   help='Use a separate principal stretch limit while the loaded grippers draw back')
    p.add_argument('--learned-object-volume-floor', type=float,
                   help='Limit aggregate payload compression without raising each element volume floor')
    p.add_argument('--tet-volume-barrier', type=float,
                   help='Activate the residual solver compression potential below this tetrahedron volume ratio')
    p.add_argument('--tet-distortion-activation', type=float,
                   help='Activate the residual solver shear penalty above this tetrahedron distortion')
    p.add_argument('--local-volume-projection',action='store_true',
                   help='Correct individual compressed elements before scaling the full soft shape')
    p.add_argument('--coupled-jaw-volume-projection', action='store_true',
                   help='Constrain the volume repair to move tangentially along loaded jaw witnesses')
    p.add_argument('--check-coupled-fresh-jaw-volume', action='store_true',
                   help='Check nonlinear tetrahedron volume before repeating the fresh jaw shape repair')
    p.add_argument('--balance-fresh-jaw-pressure', action=argparse.BooleanOptionalAction, default=False,
                   help='Balance opposed jaw witnesses with a small volume-preserving bulk correction')
    p.add_argument('--balance-fresh-jaw-before-hold', action='store_true',
                   help='Apply bulk pressure balance while the authored side grasp is moving')
    p.add_argument('--soft-jaw-drive-overlap-m', type=float,
                   help='Apply physical pressure beyond this depth to the soft payload finger drives')
    p.add_argument('--damp-soft-jaw-drive-load', action='store_true',
                   help='Add the material damping load while a real soft jaw witness is closing')
    p.add_argument('--fresh-jaw-projection-sweeps', type=int, choices=(1, 2, 3), default=3,
                   help='Bound repeated separation and fresh geometry checks within a jaw repair')
    p.add_argument('--fresh-jaw-volume-sweeps', type=int, choices=(1, 2, 3), default=3,
                   help='Bound alternation between jaw separation and the local volume repair')
    p.add_argument('--fresh-jaw-motion-budget-m', type=float,
                   help='Use a smaller detection envelope for fresh jaw repairs at the proposed pose')
    p.add_argument('--fresh-jaw-soft-only', action='store_true',
                   help='Omit rigid pairs from the particle-only jaw repair query')
    p.add_argument('--fresh-jaw-finger-shapes-only', action='store_true',
                   help='Query only the soft payload finger shapes in the local jaw repair')
    p.add_argument('--skip-empty-fresh-jaw-rigid-query', action='store_true',
                   help='Skip empty rigid collision dispatch in the native CPU soft-only jaw query')
    p.add_argument('--project-rigid-grasp-friction', action='store_true',
                   help='Constrain tangential slip at the opposing rigid grasp contacts')
    p.add_argument('--consistent-rigid-grasp-transport', action='store_true',
                   help='Constrain rigid drift during the hold using remaining friction at physically compressed pads')
    p.add_argument('--consistent-soft-grasp-transport', action='store_true',
                   help='Constrain accepted soft payload drift during the hold using remaining pad friction')
    p.add_argument('--consistent-soft-grasp-terminal-rate', action='store_true',
                   help='Carry the accepted soft grasp friction impulse into the terminal rate when it dissipates slip')
    p.add_argument('--quiet-held-drive-bias', action='store_true',
                   help='Damp learned arm disturbances at unchanged motor targets while both soft pads bear load')
    p.add_argument('--quiet-held-drive-transition', action='store_true',
                   help='Apply the measured hold bounds once the retracting motor targets have slowed')
    p.add_argument('--continuous-hold-transport-history', action='store_true',
                   help='Carry validated grasp motion history through the smooth transition to stationary targets')
    p.add_argument('--project-rigid-grasp-normal',action='store_true',
                   help='Apply the measured normal pressure at the rigid grasp contacts')
    p.add_argument('--project-rigid-grasp-terminal-normal', action='store_true',
                   help='Bound terminal cylinder drift with persistent opposing normal contact loads')
    p.add_argument('--rigid-grasp-normal-sweeps',type=int,choices=(1, 2, 3),default=1,
                   help='Reevaluate rigid pad witness loading within the same momentum budget')
    p.add_argument('--project-rigid-grasp-spin',action='store_true',
                   help='Use remaining grasp friction to damp relative rigid rotation')
    p.add_argument('--project-rigid-grasp-torsion',action='store_true',
                   help='Use compressed contact patch width to limit spin about the grasp axis')
    p.add_argument('--rigid-support-checkpoint', type=Path, help='Use the learned tangential update on the rigid payload’s stationary support')
    p.add_argument('--balance-passive-rigid-momentum', action='store_true',
                   help='Bound unsupported bulk kicks while the rigid payload rests on a stationary contact patch')
    p.add_argument('--rigid-stationary-support-overlap-limit-m', type=float,
                   help='Limit new rigid payload overlap against the world support')
    p.add_argument('--bound-free-rigid-momentum', action='store_true',
                   help='Bound payload momentum when no physical support or jaw witness is loaded')
    p.add_argument('--passive-rigid-flat-patch',action='store_true',
                   help='Use the resting payload face as a stationary support patch')
    p.add_argument('--reactive-prismatic-drives', action='store_true',
                   help='Admit finite prismatic drive response to the measured rigid payload load')
    p.add_argument('--prismatic-contact-sweeps',type=int,default=1,
                   help='Bound the local contact iterations for the reactive prismatic drive')
    p.add_argument('--explicit-prismatic-reaction',action='store_true',
                   help='Use measured contact reaction in place of the learned prismatic load bias')
    p.add_argument('--coupled-rigid-grasp-load',action='store_true',
                   help='Resolve normal load on the free payload and finger drives together')
    p.add_argument('--rigid-grasp-fallback-checkpoint', type=Path,
                   help='Use the analytic-seed model when acquiring or losing two opposing rigid contacts')
    p.add_argument('--rigid-grasp-approach-margin', type=float, default=.005,
                   help='Maximum distance in metres to the active rigid grasp contact')
    p.add_argument('--fallback-execution-policy', choices=POLICIES,
                   help='Execution policy for the analytic-seed model at rigid contact')
    p.add_argument('--maximum-direct-substeps', type=int, default=2,
                   help='Bound the learned substeps per adaptive interval')
    p.add_argument('--surface-tangent-history',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--compact-surface-tangent-history', action='store_true',
                   help='Match loaded witnesses and retain nonzero accepted tangential forces')
    p.add_argument('--surface-tangent-gpu-search', action='store_true')
    p.add_argument('--surface-tangent-cpu-search', action='store_true',
                   help='Search accepted surface friction witnesses with the Warp CPU kernel')
    p.add_argument('--collision-graphs', action='store_true')
    p.add_argument('--articulated-pose-graph', action='store_true')
    p.add_argument('--articulated-pose-cpu-kernel', action='store_true',
                   help='Evaluate the driven pose chart and rigid witness geometry with Warp CPU kernels')
    p.add_argument('--surface-witness-cpu-kernel', action='store_true',
                   help='Evaluate surface witness points and levers with the Warp CPU kernel')
    p.add_argument('--backbone-graphs', action='store_true')
    p.add_argument('--neural-precision',choices=('fp32','bf16'),default='fp32',
                   help='Use BF16 only within the shared neural backbone')
    p.add_argument('--compact-motion-budget', type=float, action='append', default=[])
    p.add_argument('--device',choices=('cuda:0','cpu'),default='cuda:0')
    p.add_argument('--cpu-threads', type=int, default=1,
                   help='Number of Torch intra-operation CPU threads')
    p.add_argument('--fresh-jaw-overlap-limit-m', type=float,
                   help='Refresh near-jaw collision witnesses and correct shallow material penetration')
    p.add_argument('--neural-device', choices=('cuda:0',),
                   help='Run the shared hierarchy on CUDA with CPU collision and constraints')
    p.add_argument('--temporal-on-neural-device', action='store_true',
                   help='Also evaluate the causal temporal readout on the neural device')
    p.add_argument('--resident-temporal-history', action='store_true',
                   help='Keep accepted learned history on the CUDA neural device')
    p.add_argument('--resident-static-structure', action='store_true',
                   help='Reuse immutable asset and joint structure, with validation at both rollout boundaries')
    p.add_argument('--reuse-satisfied-mimic-constraints', action='store_true',
                   help='Skip repeated mimic retractions when their pose residual is already within tolerance')
    p.add_argument('--kinematic-cache', action=argparse.BooleanOptionalAction, default=None,
                   help='Reuse matching pose geometry inside each physical substep')
    p.add_argument('--compact-terminal-rows', action='store_true',
                   help='Evaluate only consumed terminal row outputs on the direct response path')
    p.add_argument('--window',action='store_true')
    p.add_argument('--batched-frame-readback',action='store_true',
                   help='Transfer all recorded frame fields together with one synchronization')
    p.add_argument('--profile',action='store_true',
                   help='Save instrumented network, contact and runtime timings')
    a=p.parse_args()
    if a.cpu_threads < 1:
        p.error('Use a positive CPU thread count')
    if a.compact_surface_tangent_history and not a.surface_tangent_history:
        p.error('Compact surface tangent history requires accepted tangential memory')
    if a.surface_tangent_cpu_search and (a.device != 'cpu' or not a.surface_tangent_history):
        p.error('CPU surface tangent search requires CPU physics and surface history')
    if a.articulated_pose_cpu_kernel and a.device != 'cpu':
        p.error('The articulated pose CPU kernel requires CPU physics')
    if a.surface_witness_cpu_kernel and a.device != 'cpu':
        p.error('The surface witness CPU kernel requires CPU physics')
    if a.frames is None:a.frames=180 if a.style=='side' else 168 if a.style in ('front','side') else 144 if a.release else 84
    if a.style in ('front','side') and a.release:p.error('Front grasp holds the payloads')
    if a.resume_frame<0:p.error('Nonnegative resume frame required')
    if a.resume_grasp and a.surface_tangent_history:
        p.error('Frame-only prefixes do not contain the accepted contact cache. Run a fresh current-mode trajectory, or use --no-surface-tangent-history for both matching legacy runs.')
    a.asset=a.asset.expanduser().resolve();a.checkpoint=a.checkpoint.expanduser().resolve();a.output=a.output.expanduser().resolve()
    if a.asset.is_dir():a.asset=a.asset/'robot.urdf'
    if a.frames<1 or a.substeps<1:p.error('Positive frames and substeps required')
    if a.disable_learning and (a.resume_grasp or a.rigid_grasp_fallback_checkpoint):
        p.error('The analytical ablation requires a fresh rollout without a learned fallback')
    if a.finer_material_checkpoints and (a.substeps != 1 or not a.material_momentum_checkpoint
                                        or not a.material_strain_checkpoint):
        p.error('Finer material weights require the paired 60 Hz readouts and one requested step per frame')
    if a.finer_material_before_hold and (not a.finer_material_checkpoints or a.resume_grasp or a.style != 'side'):
        p.error('The fine pre-hold cadence requires a fresh side grasp and paired material readouts')
    if (a.coarse_material_during_reach or a.coarse_material_during_lift
            or a.coarse_material_during_retraction) and not a.finer_material_before_hold:
        p.error('Coarse reach and retraction require the fine pre-hold schedule')
    if a.coarse_reach_clearance_m is not None and (
            not a.coarse_material_during_reach or not 0. < a.coarse_reach_clearance_m < .2):
        p.error('A reach clearance between zero and 0.2 m requires coarse material during reach')
    if a.finer_grounded_material_checkpoints and not a.finer_material_checkpoints:
        p.error('A finer grounded readout requires the finer material checkpoints')
    if a.finer_material_contact_work and a.finer_material_relative_speed is None:
        p.error('Contact work refinement requires a relative material speed threshold')
    if a.finer_rigid_grasp_realized_slip and not (a.finer_material_realized_slip and a.finer_rigid_grasp_approach):
        p.error('Realized rigid slip requires the fixed-target hold history and rigid grasp refinement')
    if a.finer_material_realized_slip and not a.finer_material_contact_work:
        p.error('Realized slip uses the contact-work refinement policy')
    if a.finer_material_realized_slip_during_retraction and not (
            a.finer_material_realized_slip and a.coarse_material_during_retraction):
        p.error('Retraction slip history requires realized slip and adaptive retraction')
    if a.coarse_hold_jaw_friction and not a.jaw_contact_projection:
        p.error('Coarse hold friction requires the jaw contact projection')
    if a.coarse_hold_bulk_friction and not a.coarse_hold_jaw_friction:
        p.error('Bulk hold friction requires the coarse hold contact friction')
    if a.finer_material_checkpoints and not 0. < a.finer_material_contact_approach <= .012:
        p.error('The material subdivision margin must be in (0, 0.012] m')
    if a.finer_material_relative_speed is not None and (
            not a.finer_material_checkpoints or not 0. < a.finer_material_relative_speed < 1.):
        p.error('A relative speed in (0, 1) m/s requires finer material readouts')
    if a.finer_material_normal_speed is not None and (
            a.finer_material_relative_speed is None or not 0. < a.finer_material_normal_speed < 1.):
        p.error('Normal speed refinement requires a relative speed and a normal speed in (0, 1) m/s')
    if a.finer_rigid_grasp_approach is not None and (
            not a.finer_material_checkpoints or not a.project_rigid_grasp_friction
            or not 0. < a.finer_rigid_grasp_approach <= .012):
        p.error('Rigid grasp refinement requires finer weights, grasp projection and a distance up to .012 m')
    if a.maximum_direct_substeps<2:p.error('Allow at least two direct substeps')
    if not 1 <= a.prismatic_contact_sweeps <= 4:
        p.error('Allow one to four local prismatic contact sweeps')
    if a.explicit_prismatic_reaction and not a.reactive_prismatic_drives:
        p.error('Explicit prismatic loads require reactive drive dynamics')
    if a.project_rigid_grasp_spin and not a.project_rigid_grasp_friction:
        p.error('The rigid grasp spin projection requires the grasp friction projection')
    if a.consistent_rigid_grasp_transport and not a.project_rigid_grasp_friction:
        p.error('Rigid transport consistency requires the bilateral friction projection')
    if a.project_rigid_grasp_torsion and not a.project_rigid_grasp_spin:
        p.error('Grasp torsion requires the rigid grasp spin projection')
    if a.passive_rigid_flat_patch and not a.balance_passive_rigid_momentum:
        p.error('The flat support patch requires passive momentum')
    if a.rigid_stationary_support_overlap_limit_m is not None and (
            not a.balance_passive_rigid_momentum or a.style != 'side'
            or not 0. < a.rigid_stationary_support_overlap_limit_m < a.motion_budget):
        p.error('A supported rigid overlap limit requires the side grasp table, passive momentum and a local depth')
    if a.bound_free_rigid_momentum and not a.balance_passive_rigid_momentum:
        p.error('The free-flight momentum envelope requires passive momentum support')
    if a.project_rigid_grasp_normal and not a.project_rigid_grasp_friction:
        p.error('The rigid normal load projection requires the grasp contact route')
    if a.project_rigid_grasp_terminal_normal and not a.project_rigid_grasp_normal:
        p.error('Terminal normal projection requires the rigid normal contact route')
    if a.coupled_rigid_grasp_load and not (a.reactive_prismatic_drives and a.project_rigid_grasp_normal):
        p.error('Coupled grasp load requires reactive finger drives and the rigid normal projection')
    if a.rigid_grasp_normal_sweeps != 1 and not a.project_rigid_grasp_normal:
        p.error('Additional normal sweeps require the rigid normal load projection')
    if ((a.surface_tangent_gpu_search or a.collision_graphs or a.articulated_pose_graph) and a.device != 'cuda:0'
            or (a.backbone_graphs and a.device != 'cuda:0' and not a.neural_device)):
        p.error('Graph replay and GPU tangent search require CUDA')
    if a.neural_device and (a.device != 'cpu' or a.rigid_grasp_fallback_checkpoint or a.resume_grasp):
        p.error('Split-device inference requires CPU physics and a fresh rollout with one checkpoint')
    if a.temporal_on_neural_device and not a.neural_device:
        p.error('CUDA temporal routing requires a separate neural device')
    if a.resident_temporal_history and not a.temporal_on_neural_device:
        p.error('Resident temporal history requires CUDA temporal routing')
    if any(not 0. < size < a.motion_budget for size in a.compact_motion_budget):
        p.error('Compact collision budgets must be positive and smaller than the main budget')
    if bool(a.material_momentum_checkpoint) != bool(a.material_strain_checkpoint):
        p.error('Supply both material checkpoints')
    if a.grounded_material_checkpoints and not a.material_strain_checkpoint:
        p.error('Grounded strain routing requires an ordinary material readout')
    if a.jaw_contact_projection and not a.material_strain_checkpoint:
        p.error('Jaw projection requires the paired material checkpoints')
    if not a.jaw_contact_projection and (
            a.consistent_soft_grasp_transport or a.quiet_held_drive_bias or a.settled_grasp_bulk_friction
            or a.settled_grasp_terminal_rate or a.settled_grasp_terminal_rate_on_hold or a.settled_grasp_torsion_on_hold
            or a.material_jaw_normal_sweeps > 1):
        p.error('Grasp friction and repeated jaw sweeps require measured jaw contact projection')
    if a.settled_grasp_terminal_rate and a.settled_grasp_terminal_rate_on_hold:
        p.error('Choose either the full or the hold-only terminal friction projection')
    if a.consistent_soft_grasp_terminal_rate and (not a.consistent_soft_grasp_transport
            or a.settled_grasp_terminal_rate or a.settled_grasp_terminal_rate_on_hold):
        p.error('Consistent terminal rates require the soft grasp transport guard and exclusive terminal feedback')
    if a.quiet_held_drive_transition and not a.quiet_held_drive_bias:
        p.error('Approach to the quiet hold requires the loaded drive damping')
    if a.continuous_hold_transport_history and not (a.finer_material_realized_slip
            and a.finer_material_realized_slip_during_retraction):
        p.error('Continuous hold transport uses measured transport during retraction and hold')
    if a.learned_overlap_limit_m is not None and not 0. < a.learned_overlap_limit_m < a.motion_budget:
        p.error('Use a positive overlap limit below the collision motion budget')
    if a.soft_jaw_overlap_limit_m is not None and (
            not a.jaw_contact_projection or not 0. < a.soft_jaw_overlap_limit_m < a.motion_budget):
        p.error('A positive soft jaw overlap limit requires jaw contact projection')
    if a.soft_jaw_overlap_onset_m is not None and not 0. < a.soft_jaw_overlap_onset_m < float('inf'):
        p.error('Use a positive finite soft jaw overlap onset')
    if (a.soft_jaw_overlap_before_hold or a.soft_jaw_overlap_during_lift) and a.soft_jaw_overlap_limit_m is None:
        p.error('An overlap phase restriction requires a soft jaw overlap limit')
    if a.fresh_jaw_overlap_limit_m is not None and (
            not a.material_strain_checkpoint or not a.jaw_contact_projection or
            not 0. < a.fresh_jaw_overlap_limit_m < .005):
        p.error('Fresh jaw geometry requires reactive material motion and a limit in (0, 0.005) m')
    if a.learned_volume_floor is not None and not .5 <= a.learned_volume_floor <= 1.:
        p.error('Use a soft payload volume floor in [0.5, 1]')
    if a.learned_element_stretch_limit is not None and (
            not a.material_strain_checkpoint or a.learned_volume_floor is None
            or not 1. < a.learned_element_stretch_limit < float('inf')):
        p.error('A finite stretch limit above one requires learned material dynamics and an element volume floor')
    if a.retraction_element_stretch_limit is not None and (
            not a.material_strain_checkpoint or a.learned_volume_floor is None
            or not 1. < a.retraction_element_stretch_limit < float('inf')):
        p.error('A finite retraction stretch limit above one requires learned material dynamics and an element volume floor')
    if a.learned_object_volume_floor is not None and not .5 <= a.learned_object_volume_floor <= 1.:
        p.error('Use an aggregate payload volume floor in [0.5, 1]')
    if a.tet_volume_barrier is not None and not 0. < a.tet_volume_barrier < 1.:
        p.error('Use a tetrahedron volume barrier activation in (0, 1)')
    if a.tet_distortion_activation is not None and not 0. < a.tet_distortion_activation < float('inf'):
        p.error('Use a positive finite tetrahedron distortion threshold')
    if a.local_volume_projection and a.learned_volume_floor is None:
        p.error('Local volume projection requires a soft payload volume floor')
    if a.coupled_jaw_volume_projection and not (a.local_volume_projection and a.fresh_jaw_overlap_limit_m):
        p.error('Coupled jaw volume projection requires local volume and fresh jaw correction')
    if a.check_coupled_fresh_jaw_volume and (
            not a.coupled_jaw_volume_projection or a.learned_object_volume_floor is not None):
        p.error('The joint jaw check requires an element volume floor and coupled fresh jaw repair')
    if a.balance_fresh_jaw_pressure and not a.coupled_jaw_volume_projection:
        p.error('Pressure balancing requires coupled jaw volume projection')
    if a.balance_fresh_jaw_before_hold and (
            not a.balance_fresh_jaw_pressure or a.style != 'side' or a.resume_grasp):
        p.error('Pressure balance before hold requires an original side grasp with pressure balance enabled')
    if a.soft_jaw_drive_overlap_m is not None and (
            not a.reactive_prismatic_drives or not a.jaw_contact_projection or
            not 0. < a.soft_jaw_drive_overlap_m < a.motion_budget):
        p.error('Soft jaw reaction needs reactive drives, measured jaw contact, and a positive depth within the motion budget')
    if a.damp_soft_jaw_drive_load and a.soft_jaw_drive_overlap_m is None:
        p.error('Closing load damping requires finite soft jaw drive reaction')
    if a.fresh_jaw_projection_sweeps != 3 and a.fresh_jaw_overlap_limit_m is None:
        p.error('A fresh jaw projection sweep budget requires fresh jaw correction')
    if a.fresh_jaw_volume_sweeps != 3 and not a.coupled_jaw_volume_projection:
        p.error('A jaw volume sweep budget requires coupled jaw volume projection')
    if a.fresh_jaw_motion_budget_m is not None and (
            a.fresh_jaw_overlap_limit_m is None or
            not max(.0005, a.fresh_jaw_overlap_limit_m) < a.fresh_jaw_motion_budget_m < a.motion_budget):
        p.error('A fresh jaw envelope must cover the contact threshold and fit within the full interval envelope')
    if a.fresh_jaw_soft_only and a.fresh_jaw_motion_budget_m is None:
        p.error('Particle-only jaw repair requires the separate fresh jaw envelope')
    if a.fresh_jaw_finger_shapes_only and not (
            a.fresh_jaw_soft_only and a.coupled_jaw_volume_projection and a.material_momentum_checkpoint):
        p.error('Finger-only collision checks require a local particle-only coupled material jaw query')
    if a.skip_empty_fresh_jaw_rigid_query and (not a.fresh_jaw_soft_only or a.device != 'cpu'):
        p.error('Skipping empty rigid dispatch requires the CPU soft-only jaw query')
    if a.material_momentum_checkpoint and (a.style != 'side' or a.substeps not in (1, 2)):
        p.error('The material transfer requires the side grasp and matching 60 or 120 Hz cadence')
    if a.geometry_readout_bank and (a.style != 'side' or a.substeps != 2):
        p.error('The fitted geometry readout bank uses the 120 Hz side grasp')
    if (a.output/'run.json').exists():raise FileExistsError(a.output/'run.json')
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    inference_device = a.neural_device or a.device
    ownership=claim_cuda(inference_device,ROOT)
    a.output.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.w1_dual_grasp_scene import build,controller,DURATION,LIFT,OPENING,assess_recording,scene_settings
    layout=scene_settings(a.style)
    torch.set_num_threads(a.cpu_threads);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(inference_device,12.)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    options=dict(iterations=10,integrate_with_external_rigid_solver=False,particle_enable_self_contact=False,
                 rigid_joint_linear_ke=1e6 if a.style in ('front','side') else 1e5,
                 rigid_joint_angular_ke=1e6 if a.style in ('front','side') else 1e5,rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
    bound=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);bound.apply_defaults()
    configuration={k:v for k,v in bound.arguments.items() if k not in ('model','collision_pipeline')}
    calls={'vbd_construct':0,'vbd_step':0,'featherstone_construct':0,'featherstone_step':0}
    def forbidden(key):
        def fail(*args,**kwargs):calls[key]+=1;raise AssertionError('Complete solver forbidden: '+key)
        return fail
    for cls,prefix in ((newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')):
        cls.__init__=forbidden(prefix+'_construct');cls.step=forbidden(prefix+'_step')
    e=build(wp,newton,asset=a.asset,output=a.output,device=a.device,substeps=a.substeps,
            objects=a.objects,friction=a.friction,release=a.release,style=a.style,soft_lambda=a.soft_lambda,
            rigid_size_scale=a.rigid_size_scale,soft_size_scale=a.soft_size_scale)
    stored=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    geometry_bank = None
    if a.geometry_readout_bank:
        from wp_vbd.geometry_readout_bank import configure as configure_readout_bank

        a.material_momentum_checkpoint,a.material_strain_checkpoint,geometry_bank = configure_readout_bank(
            a.geometry_readout_bank,a.checkpoint,stored,e.model,e.payload_id,root=ROOT)
    stored_config = stored.get('model_config') or stored['config']['model']
    config=dict(stored_config)
    if a.disable_learning and not config.get('residual_optimizer'):
        p.error('The analytical ablation requires a shared residual optimizer checkpoint')
    if a.persistent_rigid_friction is not None:
        config['persistent_rigid_friction'] = a.persistent_rigid_friction
    if a.resume_grasp and config.get('persistent_rigid_friction'):
        p.error('The grasp prefix lacks saved rigid friction history. Start a fresh rollout.')
    if a.residual_constraint_coarse:
        if not config.get('residual_optimizer'):
            p.error('Coupled residual constraints require a shared residual optimizer checkpoint')
        config['residual_constraint_coarse'] = True
    if a.tet_volume_barrier is not None or a.tet_distortion_activation is not None:
        if not config.get('residual_optimizer'):
            p.error('Tetrahedron stabilization requires a shared residual optimizer checkpoint')
        if a.tet_volume_barrier is not None:
            config['residual_tet_volume_barrier'] = a.tet_volume_barrier
        if a.tet_distortion_activation is not None:
            config['residual_tet_distortion_activation'] = a.tet_distortion_activation
    config.update(mimic_metric_tangent=True,periodic_bending=True)
    if a.resident_static_structure:
        config['resident_static_structure'] = True
    from wp_vbd.inference_policy import configure
    config=configure(config,a.execution_policy)
    if a.kinematic_cache is not None:
        config['inference_kinematics_cache'] = a.kinematic_cache
    if a.deterministic_kernels:
        config['inference_deterministic_algorithms'] = True
    network=MixedSolver(config).to(a.device).eval();network.load_state_dict(stored['model'])
    from wp_vbd.neural_precision import NeuralPrecision
    backbone = network.learned_iteration_module
    precision = NeuralPrecision(backbone, a.neural_precision, inference_device)
    if a.style in ('front','side') and network.residual_optimizer is None:
        network.config['line_search']=[2.**(-i) for i in range(13)]
    scene=export_model(e.model,configuration,'research.w1_dual_grasp',newton,e.sim_dt,a.device)
    if a.soft_jaw_overlap_onset_m is not None:
        if network.residual_optimizer is None:
            p.error('Soft jaw overlap stabilization requires a shared residual optimizer checkpoint')
        tags = [name.rsplit('/', 1)[-1].lower() for name in e.model.body_label]
        jaws = tuple(e.model.particle_count + i for i, tag in enumerate(tags)
                     if tag.startswith('right') and 'finger' in tag)
        if len(jaws) != 2:
            p.error('Soft jaw overlap stabilization requires both right-hand finger bodies')
        scene.metadata.update(residual_surface_overlap_onset_m=a.soft_jaw_overlap_onset_m,
                              residual_surface_overlap_owner=jaws)
    neural_bridge = None
    temporal_bridge = None
    if a.neural_device:
        from wp_vbd.neural_device_bridge import BackboneDeviceBridge
        neural_bridge = BackboneDeviceBridge(backbone, inference_device, capture=a.backbone_graphs,
                                             allow_autocast=a.neural_precision == 'bf16')
        backbone._backbone_replay = neural_bridge
        scene.metadata['reuse_neural_partition'] = True
    if a.temporal_on_neural_device:
        from wp_vbd.neural_device_bridge import TemporalDeviceBridge

        temporal = network.direct_response.temporal
        if temporal is None:
            p.error('Temporal CUDA routing requires a checkpoint with accepted-state temporal memory')
        temporal_bridge = TemporalDeviceBridge(temporal, inference_device, capture=a.backbone_graphs,
                                               resident_history=a.resident_temporal_history)
        temporal.cuda_replay = temporal_bridge
        temporal.retain_spatial_latent = True
    if a.compact_terminal_rows:
        scene.metadata['compact_surface_terminal_rows'] = True
    scene.metadata.update(detection_motion_budget=a.motion_budget,bounded_motion_forecast_target_only=True,
        prismatic_mimic_rows=a.execution_policy == 'assembly', single_axis_joint_rows=a.execution_policy == 'assembly',
        articulated_pose_trace=a.device == 'cpu' and a.resident_static_structure,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',independent_object_motion_modes=True,joint_tree_extra_columns=8,
        separate_coarse_ray_step=a.style in ('front','side'),soft_tangent_support_scale=64. if a.style in ('front','side') else 8.,force_aware_material_anticipation=True,
        compact_numerical_diagnostics=True,elastic_shape_response=True,
        surface_tangent_memory=a.surface_tangent_history,surface_tangent_history_capacity=8192,
        compact_surface_tangent_history=a.compact_surface_tangent_history,
        surface_tangent_gpu_search=a.surface_tangent_gpu_search,
        surface_tangent_cpu_search=a.surface_tangent_cpu_search,articulated_pose_graph=a.articulated_pose_graph,
        articulated_pose_cpu_kernel=a.articulated_pose_cpu_kernel,
        surface_witness_cpu_kernel=a.surface_witness_cpu_kernel)
    scene.metadata['repair_native_mimic_roundoff']=a.style in ('front','side')
    scene.metadata['repair_metric_ray_roundoff']=a.style in ('front','side')
    scene.metadata['reuse_satisfied_mimic_constraints']=a.reuse_satisfied_mimic_constraints
    if a.learned_overlap_limit_m is not None:
        scene.metadata['learned_overlap_limit_m'] = a.learned_overlap_limit_m
    if a.learned_volume_floor is not None:
        if not config.get('inertial_coupled_readout'):
            p.error('The soft payload volume floor requires coupled inertial inference')
        scene.metadata['learned_volume_floor'] = a.learned_volume_floor
        scene.metadata['learned_element_stretch_limit'] = a.learned_element_stretch_limit
        scene.metadata['local_volume_projection'] = a.local_volume_projection
        scene.metadata['coupled_jaw_volume_projection'] = a.coupled_jaw_volume_projection
        scene.metadata['balance_fresh_material_jaw_pressure'] = a.balance_fresh_jaw_pressure
        scene.metadata['check_coupled_fresh_jaw_volume'] = a.check_coupled_fresh_jaw_volume
    if a.learned_object_volume_floor is not None:
        if not config.get('inertial_coupled_readout'):
            p.error('The aggregate payload volume floor requires coupled inertial inference')
        scene.metadata['learned_object_volume_floor'] = a.learned_object_volume_floor
    requested_rigid_support=a.rigid_tangent_support_scale if a.rigid_tangent_support_scale is not None else 64. if a.style=='side' else 1.
    if not np.isfinite(requested_rigid_support) or requested_rigid_support<=0:raise ValueError('Positive finite rigid tangential support required')
    scene.metadata['rigid_tangent_support_scale']=requested_rigid_support
    if a.project_rigid_grasp_friction:
        if not config.get('inertial_coupled_readout'):
            p.error('Rigid grasp friction requires coupled inertial inference')
        scene.metadata['rigid_grasp_contact_owner'] = e.model.particle_count + e.payload_id
        scene.metadata['project_rigid_grasp_spin'] = a.project_rigid_grasp_spin
        scene.metadata['project_rigid_grasp_torsion'] = a.project_rigid_grasp_torsion
        scene.metadata['project_rigid_grasp_normal'] = a.project_rigid_grasp_normal
        scene.metadata['project_rigid_grasp_terminal_normal'] = a.project_rigid_grasp_terminal_normal
        scene.metadata['rigid_grasp_normal_sweeps'] = a.rigid_grasp_normal_sweeps
    if a.consistent_rigid_grasp_transport:
        from wp_vbd import rigid_support_readout
        from wp_vbd.rigid_grasp_tangent_consistency import finish_rigid_grasp_transport

        rigid_support_readout.project_grasp_friction = finish_rigid_grasp_transport(
            rigid_support_readout.project_grasp_friction)
    if a.consistent_soft_grasp_transport:
        from wp_vbd import direct_acceptance, material_momentum_readout
        from wp_vbd.soft_grasp_tangent_consistency import finish_soft_grasp_transport

        choose, motion, step = finish_soft_grasp_transport(
            direct_acceptance.choose, material_momentum_readout.settled_grasp_motion, MixedSolver._step_with_velocity)
        direct_acceptance.choose = choose
        material_momentum_readout.settled_grasp_motion = motion
        MixedSolver._step_with_velocity = step
        scene.metadata['soft_grasp_tangent_consistency_terminal_rate'] = a.consistent_soft_grasp_terminal_rate
    if a.quiet_held_drive_bias:
        from wp_vbd import joint_drive_readout
        from wp_vbd.soft_grasp_tangent_consistency import quiet_held_drive_bias

        joint_drive_readout.prepare = quiet_held_drive_bias(joint_drive_readout.prepare)
    if a.rigid_support_checkpoint:
        if not config.get('inertial_coupled_readout'):
            p.error('Rigid support weights require coupled inertial inference')
        from wp_vbd.rigid_support_readout import install
        install(scene, a.rigid_support_checkpoint, a.device)
        scene.metadata.update(mixed_rigid_sticking_support=True, project_passive_ground_rates=True)
    if a.balance_passive_rigid_momentum:
        if not config.get('inertial_coupled_readout'):
            p.error('Passive rigid momentum balance requires coupled inertial inference')
        scene.metadata['passive_support_momentum_owner'] = e.model.particle_count + e.payload_id
        scene.metadata['bound_free_rigid_momentum'] = a.bound_free_rigid_momentum
        if a.rigid_stationary_support_overlap_limit_m is not None:
            from wp_vbd.rigid_support_readout import install_table_support

            install_table_support(scene, e.model, e.payload_id, e.table_shape, newton,
                                  a.rigid_stationary_support_overlap_limit_m)
    if a.passive_rigid_flat_patch:
        from wp_vbd.rigid_support_readout import install_flat_patch

        install_flat_patch(scene, e.model, e.payload_id, newton)
    if a.reactive_prismatic_drives:
        if not config.get('inertial_joint_coordinates'):
            p.error('Reactive prismatic drives require the shared joint-coordinate readout')
        scene.metadata['prismatic_contact_payload'] = e.model.particle_count + e.payload_id
        scene.metadata['prismatic_contact_sweeps'] = a.prismatic_contact_sweeps
        scene.metadata['use_explicit_prismatic_reaction'] = a.explicit_prismatic_reaction
        scene.metadata['couple_rigid_grasp_load'] = a.coupled_rigid_grasp_load
    if a.material_momentum_checkpoint:
        if not config.get('inertial_coupled_readout'):
            p.error('Material transfer requires the learned coupled dynamics checkpoint')
        from wp_vbd.material_momentum_readout import load_runtime_weights, setup_runtime
        from wp_vbd.material_strain_readout import GroundedMaterialStrainReadout
        labels = {label.rsplit('/', 1)[-1]: index for index, label in enumerate(e.model.joint_label)}
        body = e.model.joint_child.numpy()
        jaws = [e.model.particle_count + int(body[labels[f'RIGHT_FINGER{i}_JOINT']]) for i in (1, 2)]
        setup_runtime(scene, e.model, wp, newton, a.material_momentum_checkpoint, a.material_strain_checkpoint,
                      native_contacts=True, jaw_owners=jaws)
        if abs(scene.metadata['material_readout_dt'] - e.sim_dt) > 1e-10:
            p.error('Choose the substep count matching the material checkpoint cadence')
        if a.grounded_material_checkpoints:
            _, grounded, details = load_runtime_weights(a.device, *a.grounded_material_checkpoints)
            if abs(details['material_readout_dt'] - e.sim_dt) > 1e-10:
                p.error('The grounded strain weights must match the ordinary material cadence')
            scene.material_strain_readout = GroundedMaterialStrainReadout(scene.material_strain_readout, grounded).eval()
            scene.metadata['grounded_material_readout'] = details
        if a.finer_material_checkpoints:
            momentum, strain, details = load_runtime_weights(a.device, *a.finer_material_checkpoints)
            if abs(details['material_readout_dt'] - e.sim_dt / 2) > 1e-10:
                p.error('Finer material weights must have half the requested timestep')
            if a.finer_grounded_material_checkpoints:
                _, grounded, grounded_details = load_runtime_weights(a.device, *a.finer_grounded_material_checkpoints)
                if abs(grounded_details['material_readout_dt'] - details['material_readout_dt']) > 1e-10:
                    p.error('The grounded strain weights must match the finer material cadence')
                strain = GroundedMaterialStrainReadout(strain, grounded).eval()
                scene.metadata['finer_grounded_material_readout'] = grounded_details
            scene.finer_material_readout = momentum, strain, details['material_readout_dt']
            scene.metadata.update(finer_material_readout=details,
                                  finer_material_contact_approach_m=a.finer_material_contact_approach,
                                  finer_material_relative_speed_m_s=a.finer_material_relative_speed,
                                  finer_material_contact_work=a.finer_material_contact_work,
                                  finer_material_normal_speed_m_s=a.finer_material_normal_speed,
                                  finer_rigid_grasp_approach_m=a.finer_rigid_grasp_approach)
        scene.metadata.update(
            material_momentum_bilateral_support=True, omit_analytic_strain_seed=True,
            learned_material_support=True, coupled_surface_overlap_repair=True,
            repair_articulated_contact=True, fractional_material_readout=True, bulk_jaw_contact_repair=True,
            project_material_jaw_normal=a.jaw_contact_projection,
            project_material_jaw_spin=a.jaw_contact_projection, settled_grasp_friction=a.jaw_contact_projection,
            settled_grasp_bulk_friction=a.settled_grasp_bulk_friction,
            settled_grasp_terminal_rate=a.settled_grasp_terminal_rate,
            material_jaw_normal_sweeps=a.material_jaw_normal_sweeps)
        scene.metadata['material_jaw_overlap_limit_m'] = a.soft_jaw_overlap_limit_m
        scene.metadata['fresh_material_jaw_guard_m'] = a.fresh_jaw_overlap_limit_m
        scene.metadata['fresh_jaw_projection_sweeps'] = a.fresh_jaw_projection_sweeps
        scene.metadata['fresh_jaw_volume_sweeps'] = a.fresh_jaw_volume_sweeps
        if a.soft_jaw_drive_overlap_m is not None:
            scene.metadata['soft_jaw_drive_overlap_m'] = a.soft_jaw_drive_overlap_m
            scene.metadata['damp_soft_jaw_drive_load'] = a.damp_soft_jaw_drive_load
            scene.soft_jaw_drive_owners = scene.material_momentum_geometry['jaws']
    solver=SurfaceJointExampleSolver(network,scene,e.sim_dt,wp,newton,e.model,e.state_0,learned=not a.disable_learning)
    if a.fresh_jaw_motion_budget_m is not None:
        # The local oracle queries each proposal afresh. The interval still
        # uses its full geometry envelope for path and endpoint admission.
        if a.fresh_jaw_soft_only and bool((scene.kind[e.model.particle_count:] == 0).any()):
            raise ValueError('Particle-only jaw queries require all rigid owners to be immobile during repair')
        finger_bodies = None
        if a.fresh_jaw_finger_shapes_only:
            finger_bodies = (scene.material_momentum_geometry['jaws'] - e.model.particle_count).tolist()
        scene.fresh_jaw_oracle = type(solver.oracle)(
            e.model, scene, wp, newton, motion_budget=a.fresh_jaw_motion_budget_m,
            soft_only=a.fresh_jaw_soft_only, soft_contact_body_ids=finger_bodies)
        if a.skip_empty_fresh_jaw_rigid_query:
            scene.fresh_jaw_oracle.skip_empty_rigid_query()
    if a.compact_motion_budget:
        solver.enable_compact_collision(*a.compact_motion_budget)
    if a.collision_graphs:
        for oracle in (solver.oracle, *getattr(solver, 'compact_oracles', ())):
            oracle.enable_collision_graph()
    backbone_replay = neural_bridge.replay if neural_bridge else None
    if a.backbone_graphs and neural_bridge is None:
        from wp_vbd.neural_cuda_graph import BackboneReplay
        backbone = network.protected_response.hierarchy
        backbone_replay = BackboneReplay(backbone, maximum_entries=3, row_bucket=64,
                                         allow_mixed=True, allow_autocast=a.neural_precision=='bf16')
        backbone._backbone_replay = backbone_replay
        scene.metadata['reuse_neural_partition'] = True
    fallback = None
    if a.rigid_grasp_fallback_checkpoint:
        from wp_vbd.inertial_fallback import InertialFallback
        saved = torch.load(a.rigid_grasp_fallback_checkpoint, weights_only=True, map_location='cpu')
        baseline = configure(saved['model_config'], a.fallback_execution_policy or a.execution_policy)
        baseline.update(mimic_metric_tangent=True, periodic_bending=True)
        fallback = MixedSolver(baseline).to(a.device).eval()
        fallback.load_state_dict(saved['model'], strict=True)
        solver.inertial_fallback = InertialFallback(network, fallback, maximum_analytic_dt=1/120,
            support_approach_margin=a.rigid_grasp_approach_margin, rigid_grasp_owner=e.model.particle_count + e.payload_id)
    from wp_vbd.adaptive_step import AdaptiveStepConfig
    solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=e.sim_dt,minimum_dt=min(e.sim_dt,1/600),
        maximum_attempts=256,maximum_substeps=128),maximum_direct_substeps=a.maximum_direct_substeps)
    nn_calls=0;ray_roundoff_repairs=0
    def count(*args):
        nonlocal nn_calls
        nn_calls+=1
    network.learned_iteration_module.register_forward_hook(count)
    if fallback is not None:
        fallback.protected_response.hierarchy.register_forward_hook(count)
    viewer=None
    if a.window:
        import newton.viewer
        viewer=newton.viewer.ViewerGL(width=1440,height=900,vsync=False)
        viewer.set_model(e.model);viewer.set_camera(wp.vec3(2.,-1.5,1.6));viewer.camera.look_at(np.array([.1,0.,.9]))
        if a.style in ('front','side'):viewer.set_camera(wp.vec3(2.2,-1.6,1.9));viewer.camera.look_at(np.array([.15,0.,1.05]))
    particles=[];bodies=[];times=[];phases=[];particle_velocity=[];body_velocity=[];tool_positions=[];motor_targets=[]
    table_measurements=[];table_audit=None
    if a.style=='side':
        from wp_vbd.w1_table_clearance import TableClearance
        table_audit=TableClearance(e.model,payload_id=e.payload_id)
    from wp_vbd.frame_readback import FrameReadback
    readback=FrameReadback(wp,a.device if a.batched_frame_readback else 'cpu')
    frames=0;steps=0;failure=None;begin=time.perf_counter()
    def record():
        x, v, body, body_rate, target = readback(
            e.state_0.particle_q, e.state_0.particle_qd, e.state_0.body_q, e.state_0.body_qd, e.control.joint_target_q)
        particles.append(x);bodies.append(body);times.append(solver.physical_time)
        particle_velocity.append(v);body_velocity.append(body_rate)
        from scipy.spatial.transform import Rotation
        tool_positions.append(np.asarray([bodies[-1][i,:3]+Rotation.from_quat(bodies[-1][i,3:]).apply(offset)
                                          for i,offset in e.tools]))
        motor_targets.append(target)
    record()
    np.savez_compressed(a.output/'initial_state.npz',particle_position=np.asarray(particles),body_pose=np.asarray(bodies),physical_time=np.asarray(times))
    tets=e.model.tet_indices.numpy()
    def determinant(x):
        p=x[tets].astype(np.float64);return np.linalg.det(p[:,1:]-p[:,:1])
    reference=determinant(particles[0]);min_ratio=1.;max_ratio=1.
    checkpoint_sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    provenance=source_record()
    branch=None;source_tape=None
    if a.resume_grasp:
        resume_frame=a.resume_frame
        if a.release or a.frames<=resume_frame:raise ValueError('Continuation must extend beyond the restored frame')
        source=a.resume_grasp.expanduser().resolve();parent=json.loads((source/'run.json').read_text())
        if parent.get('style','overhead')!=a.style:raise ValueError('Grasp style changed across continuation')
        expected={'mode':'shared_network_inference','objects':a.objects,'friction':a.friction,
                  'checkpoint_sha256':checkpoint_sha,'asset_sha256':hashlib.sha256(a.asset.read_bytes()).hexdigest(),
                  'physical_dt':e.sim_dt,'device':a.device,'newton_source':provenance,
                  'teacher_trajectory_reads':0,'optimizer_updates':0}
        if parent.get('soft_lame_lambda',5000.)!=e.soft_lambda:raise ValueError('Soft material changed across continuation')
        if (parent.get('rigid_size_scale',1.) != a.rigid_size_scale
                or parent.get('soft_size_scale',[1.,1.,1.]) != a.soft_size_scale):
            raise ValueError('Payload dimensions changed across continuation')
        if parent.get('geometry_readout_bank') != geometry_bank:
            raise ValueError('Geometry readout bank changed across continuation')
        if parent.get('finer_grounded_material_readout') != scene.metadata.get('finer_grounded_material_readout'):
            raise ValueError('Finer grounded material readout changed across continuation')
        if parent.get('separate_coarse_ray_step',False)!=scene.metadata['separate_coarse_ray_step']:
            raise ValueError('Subspace step policy changed across continuation')
        if parent.get('residual_constraint_coarse', False) != bool(config.get('residual_constraint_coarse', False)):
            raise ValueError('Coupled residual constraint policy changed across continuation')
        inherited_history = parent.get('persistent_rigid_friction', bool(stored_config.get('persistent_rigid_friction')))
        if inherited_history != bool(config.get('persistent_rigid_friction')):
            raise ValueError('Rigid friction history policy changed across continuation')
        for key,value in expected.items():
            if parent.get(key)!=value:raise ValueError('Incompatible grasp prefix: '+key)
        if any(parent['forbidden_solver_calls'].values()) or len(scene.fixed_particle_ids):
            raise ValueError('Continuation requires independent inference and no prescribed particles')
        source_tape=dict(np.load(source/'trajectory.npz'))
        if len(source_tape['physical_time'])<resume_frame+2 or abs(float(source_tape['physical_time'][resume_frame])-resume_frame*e.frame_dt)>1e-9:
            raise ValueError('Complete grasp and a following frame are required for replay verification')
        for i in range(resume_frame+1):
            if i:
                controller(e,(i-1)*e.frame_dt,wp)
                if not np.array_equal(e.control.joint_target_q.numpy(),source_tape['motor_target'][i]):
                    raise ValueError('Saved prefix does not match the holding controller')
            e.state_0.body_q.assign(source_tape['body_pose'][i])
            current=solver.read(e.state_0)
            angle=scene.joint_coordinates(current,solver.history['joint_angle_prev']).axis[...,3]
            solver.history['joint_angle_prev']=torch.where(scene.joint_spec.angular_mode==1,angle,0.).detach()
        for field,key in (('particle_q','particle_position'),('particle_qd','particle_velocity'),
                          ('body_q','body_pose'),('body_qd','body_velocity')):
            getattr(e.state_0,field).assign(source_tape[key][resume_frame])
        solver.history['pin_initialized'].fill_(True);solver.validate_start(solver.read(e.state_0))
        targets=[particles,bodies,times,particle_velocity,body_velocity,tool_positions,motor_targets]
        keys=['particle_position','body_pose','physical_time','particle_velocity','body_velocity','tool_position','motor_target']
        for target,key in zip(targets,keys):target[:]=list(source_tape[key][:resume_frame+1])
        phases[:]=list(source_tape['phase'][:resume_frame]);frames=resume_frame;steps=resume_frame*a.substeps;solver.steps=steps
        prefix_ratios=np.asarray([determinant(x)/reference for x in particles])
        min_ratio=float(prefix_ratios.min());max_ratio=float(prefix_ratios.max())
        branch={'source':str(source),'source_trajectory_sha256':hashlib.sha256((source/'trajectory.npz').read_bytes()).hexdigest(),
                'reused_frames':resume_frame,'history':'empty pin history; joint winding restored from own saved poses',
                'first_continuation_frame_verified':False}
        previous_support=parent.get('rigid_tangent_support_scale',1.)
        previous_transition=parent.get('grasp_continuation') or {}
        previous_transition=previous_transition.get('numerical_friction_support_transition')
        if previous_transition and resume_frame<previous_transition['after_verified_frame']:
            previous_support=previous_transition['from']
        if previous_support!=requested_rigid_support:
            scene.metadata['rigid_tangent_support_scale']=previous_support
            branch['numerical_friction_support_transition']={'from':previous_support,'to':requested_rigid_support,
                'after_verified_frame':resume_frame+1,'physical_friction_coefficient_unchanged':True}
    from wp_vbd.frame_timing import FrameTiming
    timing=FrameTiming(inference_device,live=a.window)
    coarse_reach_frames = 0
    if a.coarse_reach_clearance_m is not None:
        joints = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(e.model.joint_label)}
        children = e.model.joint_child.numpy()
        n = e.model.particle_count
        reach_jaws = torch.as_tensor(
            [n + int(children[joints[f'{side}_FINGER{finger}_JOINT']])
             for side in ('LEFT', 'RIGHT') for finger in (1, 2)], device=scene.device)
        rigid_payload = n + e.payload_id

        def clear_reach():
            pose = solver.read(e.state_0)
            contacts = solver.oracle.query(pose)
            soft, rigid = contacts.soft, contacts.rigid
            soft_depth = soft.geometry(pose, scene.body_com, jacobian=False)[-1][0] - soft.shape_margin
            soft_matches = (soft.ports.owners[:, 0] == reach_jaws[2:, None]) & (
                contacts.soft_material.stiffness > 0.)
            if soft.mesh_force_filter is not None:
                soft_matches &= soft.mesh_force_filter(pose, scene.body_com)[0]
            rigid_depth = rigid.geometry(scene, pose)[-1][0] - rigid.physical_margin
            rigid_matches = (rigid.owners[None] == reach_jaws[:2, None, None]).any(-1)
            rigid_matches &= (rigid.owners == rigid_payload).any(-1) & (rigid.material > 0.)

            def nearest(depth, matches):
                gaps = (-depth).masked_fill(~matches, torch.inf)
                return torch.cat((gaps, gaps.new_full((2, 1), torch.inf)), dim=-1).amin(-1)

            gaps = torch.cat((nearest(rigid_depth, rigid_matches), nearest(soft_depth, soft_matches)))
            motion = e.frame_dt * (pose.v[0].norm(dim=-1) + scene.body_radius * pose.omega[0].norm(dim=-1))
            payload_motion = torch.cat((motion[rigid_payload].expand(2), motion[:n].amax().expand(2)))
            min_gap = a.coarse_reach_clearance_m + 1.5 * (motion[reach_jaws] + payload_motion)
            return bool((torch.isfinite(gaps) & (gaps > min_gap)).all())

    def report(status):
        mode = 'analytic_residual_ablation' if a.disable_learning else 'shared_network_inference'
        r={'execution_policy':a.execution_policy,'status':status,'mode':mode,'scene':'research.w1_dual_grasp','asset':str(a.asset.resolve()),
          'model_architecture':network.architecture_id,
          'residual_constraint_coarse':bool(config.get('residual_constraint_coarse', False)),
          'persistent_rigid_friction':bool(config.get('persistent_rigid_friction', False)),
          'resident_static_structure':bool(config.get('resident_static_structure', False)),
          'cpu_threads':a.cpu_threads,
          'surface_tangent_cpu_search':a.surface_tangent_cpu_search,
          'surface_witness_cpu_kernel':a.surface_witness_cpu_kernel,
          'articulated_pose_cpu_kernel':a.articulated_pose_cpu_kernel,
          'compact_surface_terminal_rows':a.compact_terminal_rows,
          'deterministic_kernels':a.deterministic_kernels,
          'asset_sha256':hashlib.sha256(a.asset.read_bytes()).hexdigest(),'checkpoint':str(a.checkpoint.resolve()),
          'checkpoint_sha256':checkpoint_sha,'checkpoint_step':stored['step'],'newton_source':provenance,
          'material_momentum_checkpoint_sha256':scene.metadata.get('material_momentum_checkpoint_sha256'),
          'material_strain_checkpoint_sha256':scene.metadata.get('material_strain_checkpoint_sha256'),
          'grounded_material_readout':scene.metadata.get('grounded_material_readout'),
          'finer_grounded_material_readout':scene.metadata.get('finer_grounded_material_readout'),
          'finer_material_readout':scene.metadata.get('finer_material_readout'),
          'finer_material_before_hold':a.finer_material_before_hold,
          'coarse_material_during_reach':a.coarse_material_during_reach,
          'coarse_reach_clearance_m':a.coarse_reach_clearance_m,
          'coarse_reach_clearance_frames':coarse_reach_frames,
          'coarse_material_during_lift':a.coarse_material_during_lift,
          'coarse_material_during_retraction':a.coarse_material_during_retraction,
          'finer_material_contact_work':a.finer_material_contact_work,
          'finer_material_realized_slip':a.finer_material_realized_slip,
          'finer_material_realized_slip_during_retraction':a.finer_material_realized_slip_during_retraction,
          'continuous_hold_transport_history':a.continuous_hold_transport_history,
          'finer_rigid_grasp_realized_slip':a.finer_rigid_grasp_realized_slip,
          'finer_material_contact_approach_m':scene.metadata.get('finer_material_contact_approach_m'),
          'finer_material_relative_speed_m_s':scene.metadata.get('finer_material_relative_speed_m_s'),
          'finer_material_normal_speed_m_s':scene.metadata.get('finer_material_normal_speed_m_s'),
          'finer_rigid_grasp_approach_m':scene.metadata.get('finer_rigid_grasp_approach_m'),
          'jaw_contact_projection':a.jaw_contact_projection,'maximum_direct_substeps':a.maximum_direct_substeps,
          'settled_grasp_bulk_friction':a.settled_grasp_bulk_friction,
          'coarse_hold_jaw_friction':a.coarse_hold_jaw_friction,
          'coarse_hold_bulk_friction':a.coarse_hold_bulk_friction,
          'settled_grasp_terminal_rate':a.settled_grasp_terminal_rate,
          'settled_grasp_terminal_rate_on_hold':a.settled_grasp_terminal_rate_on_hold,
          'settled_grasp_torsion_on_hold':a.settled_grasp_torsion_on_hold,
          'settled_grasp_torsion_applications':scene.metadata.get('settled_grasp_torsion_applications', 0),
          'material_jaw_normal_sweeps':a.material_jaw_normal_sweeps,
          'learned_overlap_limit_m':a.learned_overlap_limit_m,
          'soft_jaw_overlap_limit_m':a.soft_jaw_overlap_limit_m,
          'soft_jaw_overlap_onset_m':a.soft_jaw_overlap_onset_m,
          'soft_jaw_overlap_before_hold':a.soft_jaw_overlap_before_hold,
          'soft_jaw_overlap_during_lift':a.soft_jaw_overlap_during_lift,
          'fresh_material_jaw_guard_m':a.fresh_jaw_overlap_limit_m,
          'learned_volume_floor':a.learned_volume_floor,
          'learned_element_stretch_limit':a.learned_element_stretch_limit,
          'retraction_element_stretch_limit':a.retraction_element_stretch_limit,
          'rigid_stationary_support_overlap_limit_m':a.rigid_stationary_support_overlap_limit_m,
          'learned_object_volume_floor':a.learned_object_volume_floor,
          'tet_volume_barrier':network.residual_tet_volume_barrier,
          'tet_distortion_activation':network.residual_tet_distortion_activation,
          'local_volume_projection':a.local_volume_projection,
          'coupled_jaw_volume_projection':a.coupled_jaw_volume_projection,
          'balance_fresh_jaw_pressure':a.balance_fresh_jaw_pressure,
          'check_coupled_fresh_jaw_volume':a.check_coupled_fresh_jaw_volume,
          'balance_fresh_jaw_before_hold':a.balance_fresh_jaw_before_hold,
          'soft_jaw_drive_overlap_m':a.soft_jaw_drive_overlap_m,
          'damp_soft_jaw_drive_load':a.damp_soft_jaw_drive_load,
          'fresh_jaw_projection_sweeps':a.fresh_jaw_projection_sweeps,
          'fresh_jaw_volume_sweeps':a.fresh_jaw_volume_sweeps,
          'fresh_jaw_motion_budget_m':a.fresh_jaw_motion_budget_m,
          'fresh_jaw_soft_only':a.fresh_jaw_soft_only,
          'fresh_jaw_finger_shapes_only':a.fresh_jaw_finger_shapes_only,
          'skip_empty_fresh_jaw_rigid_query':a.skip_empty_fresh_jaw_rigid_query,
          'fresh_jaw_compact_queries':getattr(getattr(scene, 'fresh_jaw_oracle', None), 'queries', None),
          'project_rigid_grasp_friction':a.project_rigid_grasp_friction,
          'consistent_rigid_grasp_transport':a.consistent_rigid_grasp_transport,
          'rigid_grasp_tangent_consistency_steps':scene.metadata.get('rigid_grasp_tangent_consistency_steps', 0),
          'consistent_soft_grasp_transport':a.consistent_soft_grasp_transport,
          'soft_grasp_tangent_consistency_steps':scene.metadata.get('soft_grasp_tangent_consistency_steps', 0),
          'consistent_soft_grasp_terminal_rate':a.consistent_soft_grasp_terminal_rate,
          'soft_grasp_tangent_consistency_rate_steps':scene.metadata.get('soft_grasp_tangent_consistency_rate_steps', 0),
          'quiet_held_drive_bias':a.quiet_held_drive_bias,
          'quiet_held_drive_transition':a.quiet_held_drive_transition,
          'quiet_held_drive_bias_steps':scene.metadata.get('quiet_held_drive_bias_steps', 0),
          'project_rigid_grasp_spin':a.project_rigid_grasp_spin,
          'project_rigid_grasp_torsion':a.project_rigid_grasp_torsion,
          'project_rigid_grasp_normal':a.project_rigid_grasp_normal,
          'project_rigid_grasp_terminal_normal':a.project_rigid_grasp_terminal_normal,
          'rigid_grasp_normal_sweeps':a.rigid_grasp_normal_sweeps,
          'rigid_support_checkpoint_sha256':scene.metadata.get('rigid_support_checkpoint_sha256'),
          'balance_passive_rigid_momentum':a.balance_passive_rigid_momentum,
          'bound_free_rigid_momentum':a.bound_free_rigid_momentum,
          'passive_rigid_flat_patch':a.passive_rigid_flat_patch,
          'reactive_prismatic_drives':a.reactive_prismatic_drives,
          'explicit_prismatic_reaction':a.explicit_prismatic_reaction,
          'coupled_rigid_grasp_load':a.coupled_rigid_grasp_load,
          'prismatic_contact_sweeps':a.prismatic_contact_sweeps if a.reactive_prismatic_drives else None,
          'device':inference_device,'physics_device':str(e.model.device),'physical_dt':e.sim_dt,'substeps':a.substeps,
          'physical_seconds':solver.physical_time,'frames_completed':frames,'frames_requested':a.frames,'nn_backbone_calls':nn_calls,
          'physical_substeps':solver.steps,'adaptive_retries':solver.adaptive_retries,
          'rigid_grasp_fallback_checkpoint':str(a.rigid_grasp_fallback_checkpoint) if fallback is not None else None,
          'rigid_grasp_approach_margin_m':a.rigid_grasp_approach_margin if fallback is not None else None,
          'fallback_execution_policy':(a.fallback_execution_policy or a.execution_policy) if fallback is not None else None,
          'fallback_routes':dict(solver.inertial_fallback.committed) if fallback is not None else {},
          'fallback_route_physical_seconds':dict(solver.inertial_fallback.committed_seconds) if fallback is not None else {},
          'fallback_attempts':dict(solver.inertial_fallback.counts) if fallback is not None else {},
          'adaptive_min_accepted_dt_s':solver.adaptive_min_accepted_dt,
          'analytic_predictor_rounds':0 if config.get('direct_inertial_prediction') else config.get('analytic_predictor_rounds',0),
          'model_unroll':config.get('unroll',1),
          'detection_motion_budget_m':a.motion_budget,'surface_tangent_history':a.surface_tangent_history,
          'compact_surface_tangent_history':a.compact_surface_tangent_history,
          'batched_frame_readback':a.batched_frame_readback,
          'compact_motion_budgets_m':a.compact_motion_budget,'surface_tangent_gpu_search':a.surface_tangent_gpu_search,
          'collision_graphs_captured':sum(bool(oracle.collision_graph) for oracle in
                                         (solver.oracle,*getattr(solver,'compact_oracles',()))),
          'articulated_pose_graphs_captured':len((getattr(scene,'_direct_drive_tree',None) or {}).get('pose_replay',{})),
          'articulated_pose_traces':len((getattr(scene,'_direct_drive_tree',None) or {}).get('pose_trace',{})),
          'backbone_graph_replay':backbone_replay.report() if backbone_replay else None,
          'kinematic_cache':getattr(network,'last_kinematics_cache',None),
          'prismatic_mimic_rows':scene.metadata['prismatic_mimic_rows'],
          'reuse_satisfied_mimic_constraints':a.reuse_satisfied_mimic_constraints,
          'satisfied_mimic_retraction_skips':scene.metadata.get('satisfied_mimic_retraction_skips', 0),
          'neural_precision':precision.report(),
          'neural_device_bridge':neural_bridge.report() if neural_bridge else None,
          'temporal_device_bridge':temporal_bridge.report() if temporal_bridge else None,
          'state_residency':solver.resident_state.report() if solver.resident_state is not None else None,
          'geometry_readout_bank':geometry_bank,
          'current_phase':phases[-1] if phases else 'initial',
          'grasp_continuation':branch,
          'forbidden_solver_calls':calls,'teacher_trajectory_reads':0,'optimizer_updates':0,
          'robot_body_count':e.model.body_count-1,'particle_count':e.model.particle_count,'tet_count':e.model.tet_count,
          'payload_body_id':e.payload_id,'rigid_lift_m':float(bodies[-1][e.payload_id,2]-bodies[0][e.payload_id,2]),
          'soft_center_lift_m':float((particles[-1]-particles[0]).mean(0)[2]),
          'tool_lift_m':(tool_positions[-1][:,2]-tool_positions[0][:,2]).tolist(),
          'minimum_recorded_tet_ratio':min_ratio,'maximum_recorded_tet_ratio':max_ratio,
          'motion':f'Close both grippers, command {LIFT*100:g} cm lift, hold.'+(' Relax fingers at 1.4 s and settle.' if a.release else ''),
          'style':a.style,'table_top_m':layout['table_top'],'support_top_m':layout['support_top'],
          'joint_constraint_stiffness':options['rigid_joint_linear_ke'],
          'line_search':network.config.get('line_search'),
          'native_roundoff_projection_evaluations':solver.native_roundoff_projection_count,
          'maximum_native_position_correction_m':solver.maximum_native_position_correction,
          'soft_tangent_support_scale':scene.metadata['soft_tangent_support_scale'],
          'rigid_tangent_support_scale':requested_rigid_support,
          'active_rigid_tangent_support_scale':scene.metadata['rigid_tangent_support_scale'],
          'separate_coarse_ray_step':scene.metadata['separate_coarse_ray_step'],
          'repair_metric_ray_roundoff':scene.metadata['repair_metric_ray_roundoff'],
          'metric_ray_roundoff_repairs':ray_roundoff_repairs,
          'objects':a.objects,'friction':a.friction,'release':a.release,
          'soft_lame_mu':5000.,'soft_lame_lambda':e.soft_lambda,
          'rigid_size_scale':a.rigid_size_scale,'soft_size_scale':a.soft_size_scale,
          'initial_finger_opening_m':OPENING,'requested_tree_columns_per_interaction':8,
          'scope':'Original W1 visuals and inertias; fixed torso/head; local-box collision proxies. Dynamic arms/fingers and both payloads. Joint targets only; no payload attachment or pose script.',
          'full_authored_timeline_recorded':frames==a.frames and solver.physical_time>=(2.4 if a.release else layout['duration'])-1e-9,
          'wall_seconds':time.perf_counter()-begin,'frame_timing':timing.report(),'failure':failure}
        if a.style in ('front','side'):r.update(motion='Reach horizontally, close, lift 9 cm, draw back 10 cm, hold.',initial_finger_opening_m=.028,
                                    finger_targets_m={'capture':.024,'hold':.0265,'transition_seconds':[.8,1.2]})
        if a.style=='side':r.update(initial_finger_opening_m=.028,
            finger_targets_m={'capture':.022,'hold':.022},support_blocks=False,gripper_closing_axis='horizontal lateral',
            table_bounds_xy=[.445,.985,-.6,.6],motion='Reach horizontally 4 cm, side pinch, lift 9 cm, draw back 10 cm, hold.',
            minimum_robot_visual_table_clearance_m=min(r['minimum_robot_visual_table_clearance_m'] for r in table_measurements
                                                       if r['minimum_robot_visual_table_clearance_m'] is not None)
                                                       if table_measurements else None)
        cache=getattr(scene,'_response_index_workspace',None)
        if cache is not None:r['response_index_cache']=cache.report()
        from wp_vbd.diagnostic_io import to_plain
        tmp=a.output/'run.tmp';tmp.write_text(json.dumps(to_plain(r),indent=2)+'\n');tmp.replace(a.output/'run.json')
    report('RUNNING')
    profile = None
    if a.profile:
        from wp_vbd.execution_profile import ExecutionProfile
        from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle

        profile = ExecutionProfile(network.protected_response, a.device, a.output/'operator_profile.json')
        profile.start()
        for owner, name, label in (
                (SurfaceJointExampleSolver, 'step', 'wp.w1_substep'),
                (SurfaceJointExampleSolver, 'refresh_control', 'wp.w1_controls'),
                (SurfaceJointCollisionOracle, 'snapshot', 'wp.w1_contact_snapshot'),
                (FrameReadback, '__call__', 'wp.w1_frame_readback')):
            profile.wrap(owner, name, label)
    try:
        adaptive_phases = {'hold'}
        if a.coarse_material_during_reach:
            adaptive_phases.add('reach forward')
        if a.coarse_material_during_lift:
            adaptive_phases.add('lift')
        if a.coarse_material_during_retraction:
            adaptive_phases.add('draw back')
        finger_targets = [dof for _, _, fingers in e.waypoints for dof in fingers]
        with torch.no_grad():
            for frame in range(frames,a.frames):
                frame_start=timing.begin()
                # This loop owns all motor target writes. The readback
                # already includes the complete previous native target.
                previous_target = motor_targets[-1] if config.get('resident_static_structure',False) else None
                phase=controller(e,frame*e.frame_dt,wp,previous_target=previous_target)
                if a.consistent_rigid_grasp_transport:
                    scene.metadata['rigid_grasp_tangent_consistency_active'] = phase == 'hold'
                approaching_hold = False
                if a.quiet_held_drive_transition and phase == 'draw back' and phases[-2:] == ['draw back', 'draw back']:
                    target = e.control.joint_target_q.numpy()
                    previous, earlier = motor_targets[-1], motor_targets[-2]
                    approaching_hold = (np.array_equal(target[finger_targets], previous[finger_targets])
                                        and np.max(np.abs(target - previous)) <= .005
                                        and np.max(np.abs(target - 2. * previous + earlier)) <= .001)
                if a.consistent_soft_grasp_transport:
                    scene.metadata['soft_grasp_tangent_consistency_active'] = phase == 'hold' or approaching_hold
                if a.quiet_held_drive_bias:
                    scene.metadata['quiet_held_drive_bias_active'] = phase == 'hold' or approaching_hold
                if a.soft_jaw_overlap_before_hold:
                    scene.metadata['material_jaw_overlap_limit_m'] = a.soft_jaw_overlap_limit_m if phase != 'hold' else None
                if a.soft_jaw_overlap_during_lift:
                    scene.metadata['material_jaw_overlap_limit_m'] = a.soft_jaw_overlap_limit_m if phase == 'lift' else None
                if a.retraction_element_stretch_limit is not None:
                    scene.metadata['learned_element_stretch_limit'] = (
                        a.retraction_element_stretch_limit if phase == 'draw back'
                        else a.learned_element_stretch_limit)
                if a.settled_grasp_terminal_rate_on_hold:
                    scene.metadata['settled_grasp_terminal_rate'] = phase == 'hold'
                if a.settled_grasp_torsion_on_hold:
                    scene.metadata['settled_grasp_torsion'] = phase == 'hold'
                if a.coarse_hold_jaw_friction:
                    scene.metadata['dynamic_jaw_friction_coarse_hold'] = phase == 'hold'
                    scene.metadata['dynamic_jaw_coarse_bulk_objective'] = a.coarse_hold_bulk_friction
                if a.finer_material_realized_slip:
                    holding = phase == 'hold'
                    retracting = a.finer_material_realized_slip_during_retraction and phase == 'draw back'
                    target = e.control.joint_target_q.numpy() if holding or retracting else None
                    matching_target = (holding and bool(phases) and phases[-1] == 'hold'
                                       and np.array_equal(target, motor_targets[-1]))
                    carry_forward = (a.continuous_hold_transport_history and holding and not matching_target
                                     and len(phases) >= 2 and all(name in ('draw back', 'hold') for name in phases[-2:]))
                    smooth_retraction = False
                    if (retracting and phases[-2:] == ['draw back', 'draw back']) or carry_forward:
                        previous, earlier = motor_targets[-1], motor_targets[-2]
                        smooth_retraction = (
                            np.array_equal(target[finger_targets], previous[finger_targets])
                            and np.array_equal(previous[finger_targets], earlier[finger_targets])
                            and np.max(np.abs(target - previous)) <= .02
                            and np.max(np.abs((target - previous) - (previous - earlier))) <= .0025)
                    use_history = matching_target or smooth_retraction
                    scene.metadata['record_finer_material_transport'] = holding or retracting
                    scene.metadata['use_realized_finer_material_slip'] = use_history
                    scene.metadata['use_realized_finer_rigid_grasp_slip'] = (
                        use_history and a.finer_rigid_grasp_realized_slip)
                if a.balance_fresh_jaw_before_hold:
                    scene.metadata['balance_fresh_material_jaw_pressure'] = phase != 'hold'
                refine_phase = phase not in adaptive_phases
                if phase == 'reach forward' and a.coarse_reach_clearance_m is not None:
                    refine_phase = not clear_reach()
                    coarse_reach_frames += int(not refine_phase)
                requested_substeps = 2 if a.finer_material_before_hold and refine_phase else a.substeps
                requested_dt = e.frame_dt / requested_substeps
                for substep in range(requested_substeps):
                    e.state_0.clear_forces();e.state_1.clear_forces()
                    solver.step(e.state_0,e.state_1,e.control,None,requested_dt)
                    precision.verify_physical_boundary()
                    e.state_0,e.state_1=e.state_1,e.state_0;steps+=1
                    diagnostic=solver.last_diagnostic
                    ray_rows=list(diagnostic.get('contact_metric_ray_scales',[]))
                    for split in diagnostic.get('separate_subspace_ray_scales',[]):ray_rows.extend(split.values())
                    ray_roundoff_repairs+=sum(sum(row.get('roundoff_null_repaired',[])) for rows in ray_rows for row in rows)
                frames+=1;phases.append(phase);record()
                if viewer:
                    viewer.begin_frame(solver.physical_time);viewer.log_state(e.state_0);viewer.end_frame()
                timing.complete(frame_start)
                if branch is not None and frames==a.resume_frame+1:
                    delta={key:float(np.max(np.abs(value-source_tape[key][frames]))) for key,value in
                           (('particle_position',particles[-1]),('body_pose',bodies[-1]),
                            ('particle_velocity',particle_velocity[-1]),('body_velocity',body_velocity[-1]))}
                    if max(delta['particle_position'],delta['body_pose'])>2e-7 or max(delta['particle_velocity'],delta['body_velocity'])>1e-5:
                        raise ValueError('Continuation differs from the matching recorded frame: '+str(delta))
                    branch.update(first_continuation_frame_verified=True,maximum_errors=delta)
                    print(json.dumps({'continuation_verified':delta}),flush=True)
                    scene.metadata['rigid_tangent_support_scale']=requested_rigid_support
                if frames%12==0:
                    with (a.output/'progress.tmp').open('wb') as tape:
                        np.savez_compressed(tape,particle_position=np.asarray(particles),body_pose=np.asarray(bodies),physical_time=np.asarray(times))
                    (a.output/'progress.tmp').replace(a.output/'progress.npz')
                ratio=determinant(particles[-1])/reference;min_ratio=min(min_ratio,float(ratio.min()));max_ratio=max(max_ratio,float(ratio.max()))
                budget.observe();report('RUNNING')
                if frames%6==0 or frames==1:print(json.dumps({'frame':frames,'seconds':solver.physical_time,'phase':phase,'wall':time.perf_counter()-begin}),flush=True)
                if viewer and not viewer.is_running():break
            if config.get('resident_static_structure', False):
                solver.validate_static_source(force=True)
    except Exception:
        failure=traceback.format_exc();print(failure,flush=True)
        if solver.last_diagnostic:
            (a.output/'failure_diagnostic.json').write_text(json.dumps(solver.last_diagnostic,
                default=lambda v:v.detach().cpu().tolist() if isinstance(v,torch.Tensor) else str(v),indent=2)+'\n')
    finally:
        precision.close()
        if profile is not None:
            profile.finish()
        np.savez_compressed(a.output/'trajectory.npz',particle_position=np.asarray(particles),body_pose=np.asarray(bodies),
            physical_time=np.asarray(times),phase=np.asarray(phases),particle_velocity=np.asarray(particle_velocity),
            body_velocity=np.asarray(body_velocity),tool_position=np.asarray(tool_positions),motor_target=np.asarray(motor_targets),
            tets=tets,faces=e.model.tri_indices.numpy())
        if table_audit is not None:
            # The visual mesh check only consumes the saved poses. Keep it
            # outside the frame loop and verify the same states at exit.
            table_measurements[:]=[{'time':float(t),**table_audit.measure(pose)} for t,pose in zip(times,bodies)]
        report('FAILED' if failure else 'COMPLETE' if frames==a.frames else 'INTERRUPTED')
        quality=assess_recording(a.output,json.loads((a.output/'run.json').read_text()))
        if table_audit is not None:
            minimum=min(r['minimum_robot_visual_table_clearance_m'] for r in table_measurements
                        if r['minimum_robot_visual_table_clearance_m'] is not None)
            quality.update(minimum_robot_visual_table_clearance_m=minimum,no_large_robot_table_penetration=minimum>=-.001)
            quality['accepted']&=quality['no_large_robot_table_penetration']
            (a.output/'table_visual_clearance.json').write_text(json.dumps(table_measurements,indent=2)+'\n')
        (a.output/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
        if viewer:viewer.close()
    if failure:sys.exit(1)
    print(a.output/'run.json',flush=True)


if __name__=='__main__':main()

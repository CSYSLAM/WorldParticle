"""Run a dynamic, pure-VBD Franka/soft-body scene with the shared network.

--reference is a separate offline VBD baseline. Model mode forbids both
VBD and Featherstone execution and consumes no reference trajectory.
"""
import argparse
from contextlib import nullcontext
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
sys.path.insert(0,str(ROOT/'src'))
from wp_vbd.newton_source import source_root, source_record
from wp_vbd.inference_policy import CLI_POLICIES,resolve_policy
NEWTON_ROOT = source_root()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execution-policy',choices=CLI_POLICIES,default='auto')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'model_releases/shared_vbd_v56_panel_flow/model.pt')
    p.add_argument('--device', choices=('cuda:0','cpu'), default='cuda:0')
    p.add_argument('--resident-static-structure', action='store_true',
                   help='Reuse immutable asset and joint structure, with validation at both rollout boundaries')
    p.add_argument('--gpu-memory-gib',type=float,default=12.,help='CUDA process budget including a two GiB native allocation reserve')
    p.add_argument('--frames', type=int, default=240)
    p.add_argument('--capture-state-frames', nargs='+', type=int, default=(),
                   help='Save accepted model runtime state and causal history after these one-based frames')
    p.add_argument('--substeps', type=int, help='Defaults to 3 for model inference, 10 for the offline VBD reference')
    p.add_argument('--request-dt',type=float,help='Model-only single physical step per output frame, e.g. 1/60 or 1/30 as a decimal')
    p.add_argument('--disable-learning',action='store_true',help='Use the same physical-round budget with learned responses disabled')
    p.add_argument('--residual-iterations', type=int,
                   help='Override the residual optimizer iteration budget without changing the checkpoint weights')
    p.add_argument('--refine-compression', action='store_true',
                   help='Use smaller physics steps while the soft block is compressed')
    p.add_argument('--tet-volume-barrier', type=float,
                   help='Add compression-only stabilization below this tetrahedron volume ratio')
    p.add_argument('--tet-volume-barrier-at-floor', action='store_true',
                   help='Base the compression barrier on the remaining gap to the hard tetrahedron volume floor')
    p.add_argument('--tet-distortion-activation', type=float,
                   help='Penalize excessive tetrahedron shear independent of volume change')
    p.add_argument('--tet-expansion-activation', type=float,
                   help='Smoothly stiffen tetrahedral expansion above this volume ratio')
    p.add_argument('--tet-volume-path-limiter', action='store_true',
                   help='On a rejected search, limit unsafe internal deformation while keeping bulk transport')
    p.add_argument('--tet-volume-margin-recovery', action='store_true',
                   help='On a rejected search at the volume floor, try restoring a local roundoff margin')
    p.add_argument('--jaw-overlap-onset-m', type=float,
                   help='Activate a smooth excess-overlap penalty at the two deformable grasp pads')
    p.add_argument('--shared-material-correction',action=argparse.BooleanOptionalAction,default=None,
                   help='Override trained v31 material head only; original shared response remains enabled')
    p.add_argument('--omit-final-material-correction',action='store_true',help='Ablation: omit only the final learned-stage material correction')
    p.add_argument('--contact-aware-warm-start',action=argparse.BooleanOptionalAction,default=True,
                   help='Keep the initial free-flight candidate from closing static particle contacts; inertial targets are unchanged')
    p.add_argument('--analytic-elastic-postsolve',action=argparse.BooleanOptionalAction,default=None,
                   help='Explicit experiment: one reduced material correction after each response')
    p.add_argument('--analytic-predictor-rounds',type=int,choices=(0,1,2,3),
                   help='Explicit analytic budget override; neural response count is unchanged')
    p.add_argument('--auto-retry-rejected-steps',action=argparse.BooleanOptionalAction,default=True,
                   help='Rollback a rejected physical proposal, subdivide the requested interval and retry')
    p.add_argument('--inertial-fallback',type=Path,help='Explicit analytic-seed checkpoint for guarded inertial experiments')
    p.add_argument('--inertial-support-angular-balance',action='store_true',
                   help='Bound inertial readout torque injection on distributed static volumetric contacts')
    p.add_argument('--inertial-conservative-admission',action='store_true',
                   help='Use the tighter material volume band and near-contact guard in the hybrid experiment')
    p.add_argument('--inertial-steady-contact',action='store_true',
                   help='Experiment with a learned proposal on already established, low-travel material contacts')
    p.add_argument('--inertial-steady-contact-only',action='store_true',
                   help='Use the inertial path only for approximately stationary two-finger grasps away from supports')
    p.add_argument('--inertial-contact-load-guard',action='store_true',
                   help='In steady grasps preserve the normal compression proxy on each finger')
    p.add_argument('--inertial-relative-contact-gate',action='store_true',
                   help='Admit stable co-moving grasps using contact-relative velocity')
    p.add_argument('--inertial-contact-refresh-steps',type=int,default=0,
                   help='Limit consecutive inertial contact steps before one analytic refresh')
    p.add_argument('--inertial-grasp-drift-limit',type=float,default=0.,
                   help='Bound cumulative material displacement in the acquired grasp frame, in meters')
    p.add_argument('--inertial-contact-volume-floor',type=float,default=.60,
                   help='Minimum tetrahedron volume ratio for an inertial contact proposal')
    p.add_argument('--inertial-contact-minimum-lift',type=float,default=0.,
                   help='Minimum vertical clearance above the material rest height for contact-only routing, in meters')
    p.add_argument('--trace-inertial-substeps',action='store_true',
                   help='Save committed contact route and tetrahedron compression at each requested interval')
    p.add_argument('--inertial-port-all-phases',action='store_true',
                   help='Apply a trained inertial contact head whenever its moving contact rows are present')
    p.add_argument('--contact-impulse-force-features',type=Path,
                   help='Experiment with learned soft contact forces in the inertial network input')
    p.add_argument('--contact-impulse-force-scope',choices=('moving_tangent','full'),default='moving_tangent')
    p.add_argument('--material-momentum-checkpoint',type=Path,help='Use a material momentum readout at its trained cadence')
    p.add_argument('--material-strain-checkpoint',type=Path,help='Use the paired local deformation readout')
    p.add_argument('--learned-volume-floor',type=float,
                   help='Bound relative tetrahedral compression in the inertial material proposal and contact repair')
    p.add_argument('--tet-volume-floor', type=float, help='Require this minimum relative tetrahedral volume along each accepted residual step')
    p.add_argument('--learned-overlap-limit-m',type=float,
                   help='Bound newly introduced physical overlap in the inertial material proposal')
    p.add_argument('--material-floor-overlap-limit-m',type=float,
                   help='Set the unilateral floor overlap tolerance for the material proposal')
    p.add_argument('--coupled-surface-overlap-repair',action='store_true',
                   help='Jointly project overlapping contact rows that share movable owners')
    p.add_argument('--repair-articulated-contact',action='store_true',
                   help='Let the finite arm react to the local overlap projection and restore its mimic constraint')
    p.add_argument('--fractional-material-readout',action='store_true',
                   help='Scale the material readout for shorter adaptive intervals')
    p.add_argument('--omit-analytic-strain-seed',action=argparse.BooleanOptionalAction,default=None,
                   help='Omit analytic material forces from the backbone input (default for the full strain route)')
    p.add_argument('--learned-material-support',action=argparse.BooleanOptionalAction,default=None,
                   help='Use the learned material endpoint without the legacy volume/support projection')
    p.add_argument('--material-momentum-bilateral-support',action='store_true',
                   help='Require opposing jaw proximity for the airborne vertical readout')
    p.add_argument('--rigid-support-checkpoint', type=Path,
                   help='Use the learned tangential response on established rigid supports')
    p.add_argument('--project-rigid-grasp-friction', action='store_true',
                   help='Constrain tangential slip at the rigid payload’s opposing finger contacts')
    p.add_argument('--project-rigid-grasp-normal',action='store_true',
                   help='Apply local normal pressure to the rigid payload')
    p.add_argument('--project-rigid-grasp-terminal-normal', action='store_true',
                   help='Correct the accepted payload normal rate while both jaws carry a load')
    p.add_argument('--rigid-grasp-normal-sweeps',type=int,choices=(1, 2, 3),default=1,
                   help='Reevaluate rigid pad loading within the same momentum budget')
    p.add_argument('--project-rigid-grasp-spin',action='store_true',
                   help='Use remaining grasp friction to damp relative rigid rotation')
    p.add_argument('--reactive-rigid-prismatic-drives', action='store_true',
                   help='Use finite drive compliance at the rigid payload’s finger contacts')
    p.add_argument('--reactive-soft-prismatic-drives', action='store_true',
                   help='Apply the measured soft contact load to the finger drives')
    p.add_argument('--coupled-rigid-grasp-load', action='store_true',
                   help='Resolve the box and finger loads in the same local normal update')
    p.add_argument('--explicit-prismatic-reaction',action='store_true',
                   help='Use measured contact reaction in place of the learned prismatic load bias')
    p.add_argument('--balance-passive-rigid-momentum',action='store_true',
                   help='Limit unsupported bulk acceleration over the stationary pickup surface')
    p.add_argument('--passive-rigid-flat-patch',action='store_true',
                   help='Use the resting rigid face as a stationary support patch')
    p.add_argument('--bound-free-rigid-momentum',action='store_true',
                   help='Limit unsupported momentum change when the rigid payload has no contact')
    p.add_argument('--bound-unilateral-grasp-momentum', action='store_true',
                   help='Limit a payload impulse to the remaining jaw patch during release')
    p.add_argument('--bound-rigid-shell-rebound',action='store_true',
                   help='Limit rigid payload recoil by real cloth contact compression')
    p.add_argument('--rigid-cloth-principal-stretch-limit',type=float,
                   help='Limit excessive in-plane strain of the placement cloth')
    p.add_argument('--rigid-cloth-principal-minimum-stretch', type=float,
                   help='Limit excessive in-plane compression of the placement cloth')
    p.add_argument('--rigid-cloth-principal-stretch-sweeps', type=int, choices=range(1, 13), default=4,
                   help='Bound the projection budget for the placement cloth strain limit')
    p.add_argument('--bound-pinned-shell-energy',action='store_true',
                   help='Limit unexplained energy growth in the cloth under stationary edge clamps')
    p.add_argument('--dissipate-pinned-shell-contact',action='store_true',
                   help='Apply local cloth contact damping and Coulomb friction at the placed box')
    p.add_argument('--pinned-shell-terminal-contact', action='store_true',
                   help='Damp closing rates at individual loaded box and cloth witnesses')
    p.add_argument('--separate-box-from-pinned-shell', action='store_true',
                   help='Bound penetration of the box bottom into the deformed receiving cloth')
    p.add_argument('--fused-box-sheet-witnesses', action='store_true',
                   help='Evaluate box-face probes against receiving-shell triangles in one kernel')
    p.add_argument('--surface-witness-cpu-kernel', action='store_true',
                   help='Evaluate surface witness points and levers with the Warp CPU kernel')
    p.add_argument('--subdivide-pinned-shell-impact', action='store_true',
                   help='Use finer physical steps during a fast approach to the deformed cloth')
    p.add_argument('--finer-rigid-payload-approach-m', type=float,
                   help='Use 120 Hz steps when a driven witness approaches the rigid payload')
    p.add_argument('--project-box-sheet-rates', action='store_true',
                   help='Resolve closing motion at the geometrically verified box and cloth contacts')
    p.add_argument('--predict-box-sheet-normal-contact', action='store_true',
                   help='Use the receiving shell thickness and time to contact when constraining closing rates')
    p.add_argument('--project-box-sheet-friction', action='store_true',
                   help='Apply Coulomb-limited tangent impulses at accepted box and cloth witnesses')
    p.add_argument('--shell-payload-support-checkpoint', type=Path,
                   help='Learn local relative motion of a free rigid box on loaded cloth')
    p.add_argument('--limit-expanding-shell-payload-gap', action='store_true',
                   help='Bound increasing separation at the loaded cloth by the predicted relative rate')
    p.add_argument('--consistent-shell-payload-transport', action='store_true',
                   help='Bound loaded patch displacement by the incoming and outgoing normal rates')
    p.add_argument('--shell-payload-transport-stretch-limit', type=float,
                   help='Limit added cloth strain from the learned receiving-patch displacement')
    p.add_argument('--distribute-shell-payload-transport', action='store_true',
                   help='Spread the learned normal load across the receiving cloth contact neighborhood')
    p.add_argument('--shell-payload-transport-rings', type=int, choices=(1, 2, 3), default=1,
                   help='Use this many material rings for distributed learned shell transport')
    p.add_argument('--bound-supported-box-transport', action='store_true',
                   help='Bound box transport by local work on a persistent cloth support')
    transport_strain = p.add_mutually_exclusive_group()
    transport_strain.add_argument('--limit-box-contact-transport-strain', action='store_true',
                   help='Limit the reciprocal contact displacement so it stays within the sheet strain bound')
    transport_strain.add_argument('--reproject-box-contact-transport-strain', action='store_true',
                   help='Redistribute local sheet strain after box transport and recheck normal separation')
    p.add_argument('--couple-box-sheet-contact', action='store_true',
                   help='Share penetration corrections between the box and the supported cloth')
    shell_damping = p.add_mutually_exclusive_group()
    shell_damping.add_argument('--damp-pinned-shell-material', action='store_true',
                               help='Apply local strain-rate damping under stationary cloth clamps')
    shell_damping.add_argument('--damp-pinned-shell-terminal-rates', action='store_true',
                               help='Damp accepted cloth strain rates before enforcing payload contact rates')
    p.add_argument('--inertial-rigid-grasp-approach-margin',type=float,default=.005,
                   help='Distance in metres to the rigid grasp contact for local fallback routing')
    p.add_argument('--settled-grasp-friction', action='store_true',
                   help='Use Coulomb-bounded tangential drift projection on a slow bilateral grasp')
    p.add_argument('--settled-grasp-bulk-friction',action='store_true',
                   help='Use remaining grasp friction to limit bulk drift in a stationary hold')
    p.add_argument('--settled-grasp-terminal-rate', action='store_true',
                   help='Evaluate grasp friction rates on the accepted geometry after normal repair')
    p.add_argument('--zero-unloaded-drive-bias', action='store_true',
                   help='Apply the learned disturbance only on drives with measured contact load')
    p.add_argument('--project-material-jaw-normal', action='store_true',
                   help='Balance unequal opposing jaw normal loads in the material bulk response')
    p.add_argument('--material-jaw-normal-sweeps', type=int, choices=(1, 2, 3), default=1,
                   help='Reevaluate active pad witnesses in the bounded normal correction')
    p.add_argument('--project-material-jaw-spin', action='store_true',
                   help='Include material torque in the opposing normal load projection')
    p.add_argument('--material-static-friction',action='store_true',
                   help='Use the available Coulomb budget to hold settled bilateral material contacts')
    p.add_argument('--start-time', type=float, default=0., help='Independently initialize at an authored command pose; never restore teacher state')
    p.add_argument('--release-after',type=float,help='Smoothly open the hand after this authored time; preserve approach/pinch/lift controls before it')
    p.add_argument('--release-duration',type=float,default=.15,help='Smooth gripper opening duration for a release teacher')
    p.add_argument('--resume-recording',type=Path,
                   help='Continue a rigid/cloth recording or a frame-aligned soft block recording with saved runtime history')
    p.add_argument('--place-height',type=float,default=.29,help='Rigid/cloth tool drive target during release; actual pose remains dynamic')
    p.add_argument('--payload-size-m', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    p.add_argument('--payload-density-kg-m3', type=float)
    p.add_argument('--cloth-material', type=float, nargs=5, metavar='COEFFICIENT',
                   help='Triangle stretch, triangle area, triangle damping, hinge stiffness and hinge damping')
    p.add_argument('--motion-budget',type=float,default=.003,help='Detection envelope in meters; exceeding it rejects the step')
    p.add_argument('--compact-motion-budget',type=float,action='append',default=[],
                   help='Select a smaller complete collision envelope on sufficiently slow adaptive intervals; repeat for multiple sizes')
    p.add_argument('--surface-tangent-gpu-search',action='store_true',
                   help='Use the CUDA search for accepted surface contact history')
    p.add_argument('--material-mu',type=float);p.add_argument('--material-lambda',type=float)
    p.add_argument('--arm-drive-ke',type=float,default=2000.)
    p.add_argument('--friction',type=float,help='Override both shape and soft friction; zero is a diagnostic ablation')
    p.add_argument('--joint-linear-ke',type=float,default=1e5)
    p.add_argument('--joint-angular-ke',type=float,default=1e5)
    p.add_argument('--reference-iterations',type=int,default=10,help='Offline VBD baseline only; model still uses its checkpoint unroll')
    p.add_argument('--reference-body-particle-buffer',type=int,default=256)
    p.add_argument('--reference-rigid-buffer',type=int,default=64,help='Offline VBD per-body rigid contact adjacency capacity')
    p.add_argument('--reference-mimic-relaxation',type=float,default=1.,help='Explicit offline native-VBD mimic projection relaxation; 1 uses stock Newton')
    p.add_argument('--reference-mimic-final-only',action='store_true',help='Offline numerical experiment: native mimic projection once at the end of each VBD iteration budget')
    p.add_argument('--reference-audit-substeps',action='store_true',help='Inspect material orientation and mimic error at every native physical step')
    p.add_argument('--reference-record-substeps',action='store_true',help='Save native velocities, actual controls and source assets at every physical step; enables the substep audit')
    p.add_argument('--contact-mode',choices=('full','rigid_only','none'),default='full',help='Diagnostic isolation; only full is a grasp test')
    p.add_argument('--articulation-modes',action='store_true',help='Experimental bounded joint-tree physical response with unchanged network weights')
    p.add_argument('--residual-constraint-coarse', action='store_true',
                   help='Resolve coupled joint and material constraints within each residual iteration')
    p.add_argument('--persistent-rigid-friction', action='store_true',
                   help='Match accepted rigid friction forces at the next physical substep')
    p.add_argument('--residual-fixed-friction-potential', action='store_true',
                   help='Keep the incoming friction force fixed inside each residual solve')
    p.add_argument('--residual-elastic-coarse', action='store_true',
                   help='Add a material deformation direction to the coupled residual preconditioner')
    p.add_argument('--mimic-metric-tangent',action=argparse.BooleanOptionalAction,default=True,help='Match both mimic response projections to the frozen local inverse')
    p.add_argument('--terminal-velocity',action=argparse.BooleanOptionalAction,default=True,help='Use the saved learned terminal velocity correction')
    p.add_argument('--native-mimic-roundoff-repair',action=argparse.BooleanOptionalAction,default=True,
                   help='Repair only bounded Float32 native-state mimic quantization, preserving strict joint tolerances')
    p.add_argument('--separate-coarse-step',action='store_true',help='Experimental separate curvature scaling for protected and complementary proposals')
    p.add_argument('--material-motion-modes',action='store_true',help='Experimental independent material motion in a single-material anchored-tree interaction')
    p.add_argument('--tangent-support-scale',type=float,default=1.,help='Numerical tangential response scale; friction coefficient and Coulomb force cap stay physical')
    p.add_argument('--rigid-tangent-support-scale',type=float,default=1.,help='Numerical rigid-contact tangential support; Coulomb cap is unchanged')
    p.add_argument('--closed-form-tangent-support',action='store_true',
                   help='Use the two-dimensional tangent-plane eigenvalue for contact support')
    p.add_argument('--force-aware-anticipation',action='store_true',help='Use total material force when forecasting contact opening/activation')
    p.add_argument('--learned-contact-memory',action=argparse.BooleanOptionalAction,default=False,help='Use accepted weighted-surface tangent memory and a learned Coulomb-bounded tangent seed')
    p.add_argument('--surface-tangent-history',action=argparse.BooleanOptionalAction,default=True,
                   help='Carry accepted matched surface tangential multipliers without enabling the learned seed')
    p.add_argument('--contact-seed-scale',type=float,default=.1,
                   help='Bounded learned tangent seed fraction of physical Coulomb capacity (0 to .25)')
    p.add_argument('--elastic-local-heads',type=int,default=0,choices=(0,1,2),help='Learned spatially localized elastic response columns')
    p.add_argument('--grasp-x',type=float,default=-.005)
    p.add_argument('--grasp-height',type=float,default=.21,help='Tool height during pinch; align the finger pads to the material')
    p.add_argument('--grasp-yaw',type=float,default=0.,help='Tool yaw in radians')
    p.add_argument('--grip-open',type=float,default=.04);p.add_argument('--grip-closed',type=float,default=.02)
    p.add_argument('--soft-asset', choices=('block','duck','rigid_cloth'), default='block')
    p.add_argument('--block-size-m',type=float,nargs=3,metavar=('X','Y','Z'),
                   help='Change the three rest dimensions of the soft block for asset generalization tests')
    p.add_argument('--reference', action='store_true')
    p.add_argument('--window', action='store_true')
    p.add_argument('--diagnose', action='store_true', help='Record the first physical-step line searches without changing them')
    p.add_argument('--diagnose-frame', type=int, help='Record each line search in this one-based display frame')
    replay=p.add_mutually_exclusive_group()
    replay.add_argument('--neural-graphs',action='store_true',help='Replay pure attention blocks on CUDA; physical steps and geometry remain eager')
    replay.add_argument('--backbone-graphs',action='store_true',help='Replay the shared neural backbone on CUDA')
    p.add_argument('--controller-graph', action='store_true',
                   help='Replay the authored target IK on CUDA with its original iterations')
    p.add_argument('--reuse-fixed-drive-target', action='store_true',
                   help='Reuse bitwise fixed points of the authored inverse kinematics')
    p.add_argument('--short-controller-iterations', type=int, choices=range(3, 16),
                   help='Use a shorter CPU target IK solve when its total squared residual is at most 1e-10')
    p.add_argument('--collision-graphs', action='store_true',
                   help='Replay eligible fixed-buffer native geometry queries on CUDA')
    p.add_argument('--articulated-pose-graph', action='store_true',
                   help='Replay forward kinematics for the learned articulated proposal on CUDA')
    p.add_argument('--articulated-pose-cpu-kernel', action='store_true',
                   help='Evaluate the driven pose chart and rigid witness geometry with Warp CPU kernels')
    p.add_argument('--neural-precision',choices=('fp32','bf16'),default='fp32',help='Optional inference arithmetic inside the neural response only')
    p.add_argument('--neural-device', choices=('cuda:0',),
                   help='Run the shared hierarchy on CUDA with CPU collision and constraints')
    p.add_argument('--deterministic-algorithms', action=argparse.BooleanOptionalAction, default=None,
                   help='Override the execution policy’s deterministic arithmetic setting')
    p.add_argument('--compact-diagnostics',action='store_true',help='Omit per-component ray-scaling lists; preserve all numerical checks and acceptance rules')
    p.add_argument('--compact-terminal-rows',action='store_true',
                   help='Use the geometry, tangent force and validity fields needed at the accepted endpoint')
    p.add_argument('--profile',action='store_true',help='Bounded CPU call statistics and neural/solver stream intervals; not a speed benchmark')
    p.add_argument('--kinematic-cache',action=argparse.BooleanOptionalAction,default=None,
                   help='Override policy: reuse exact pure kinematics within one forward, bound to tensor identity/version')
    p.add_argument('--fast-assembly',action=argparse.BooleanOptionalAction,default=False,
                   help='Skip neural-only feature work in analytic rounds and assemble physical metric rows directly')
    p.add_argument('--compiled-contact-rows',action=argparse.BooleanOptionalAction,default=False,
                   help='Fuse the unchanged FP64 contact tensor operator; lazy compilation has a cold-start cost')
    p.add_argument('--compiled-kinematics',action=argparse.BooleanOptionalAction,default=False,
                   help='Fuse unchanged one-axis joint and mimic kinematics on CUDA')
    p.add_argument('--exhaustive-line-search',action='store_true',help='Diagnostic reference: evaluate smaller rays even after all groups accept')
    a = p.parse_args()
    if a.diagnose_frame is not None and (a.reference or not 1 <= a.diagnose_frame <= a.frames):
        p.error('Line-search diagnosis requires model inference and a frame within the requested recording')
    a.execution_policy=resolve_policy(a.execution_policy,
        scene='franka' if a.soft_asset=='block' else a.soft_asset,device=a.device,offline_reference=a.reference)
    if a.substeps is None:a.substeps=10 if a.reference else 3
    if (a.surface_witness_cpu_kernel or a.articulated_pose_cpu_kernel) and (a.reference or a.device != 'cpu'):
        p.error('The witness and pose CPU kernels require learned inference with CPU physics')
    if a.soft_asset=='rigid_cloth' and (a.material_mu is not None or a.material_lambda is not None or a.grasp_yaw!=0.):
        p.error('Rigid/cloth scenes use authored cloth coefficients and a fixed tool orientation')
    if a.block_size_m is not None and (a.soft_asset!='block' or
            any(not math.isfinite(size) or size<=0 for size in a.block_size_m)):
        p.error('--block-size-m requires the block asset and three positive finite dimensions')
    if a.learned_volume_floor is not None and (not a.material_strain_checkpoint or
            not 0.<a.learned_volume_floor<=1.):
        p.error('--learned-volume-floor requires a local strain checkpoint and a ratio in (0, 1]')
    if a.learned_overlap_limit_m is not None and (not a.material_strain_checkpoint or
            not 0.<a.learned_overlap_limit_m<float('inf')):
        p.error('--learned-overlap-limit-m requires a local strain checkpoint and a positive finite distance')
    if a.material_floor_overlap_limit_m is not None and (not a.material_strain_checkpoint or
            not 0.<=a.material_floor_overlap_limit_m<float('inf')):
        p.error('--material-floor-overlap-limit-m requires a local strain checkpoint and a nonnegative finite distance')
    if a.coupled_surface_overlap_repair and not a.material_strain_checkpoint and a.soft_asset != 'rigid_cloth':
        p.error('Coupled overlap repair requires a local strain checkpoint or the rigid payload placement scene')
    if a.repair_articulated_contact and not a.coupled_surface_overlap_repair:
        p.error('--repair-articulated-contact requires coupled surface overlap repair')
    if a.fractional_material_readout and not a.material_strain_checkpoint:
        p.error('--fractional-material-readout requires a local strain checkpoint')
    if not math.isfinite(a.place_height) or not .2<=a.place_height<=.335:p.error('Place height must be in [0.2, 0.335] m')
    if not math.isfinite(a.contact_seed_scale) or not 0<=a.contact_seed_scale<=.25:
        p.error('--contact-seed-scale must be in [0, .25]')
    if a.resume_recording and (a.soft_asset not in ('block','rigid_cloth') or a.reference or a.start_time!=0.):
        p.error('Model-frame continuation requires block or rigid/cloth model mode with the original zero command origin')
    if a.reference and (a.persistent_rigid_friction or a.residual_fixed_friction_potential):
        p.error('Residual friction policies require model inference')
    newton_provenance = source_record()
    if a.frames<1 or a.substeps<1: p.error('Positive frames/substeps required')
    if a.compact_motion_budget and (a.reference or a.inertial_fallback or not a.auto_retry_rejected_steps or
            not all(0. < budget < a.motion_budget for budget in a.compact_motion_budget)):
        p.error('Use a smaller positive detection envelope with standalone adaptive model inference')
    if a.surface_tangent_gpu_search and (a.reference or a.device != 'cuda:0'):
        p.error('CUDA surface tangent search requires CUDA model inference')
    if a.capture_state_frames and (a.reference or a.request_dt is not None or a.resume_recording
            or len(set(a.capture_state_frames)) != len(a.capture_state_frames)
            or any(not 1 <= frame <= a.frames for frame in a.capture_state_frames)):
        p.error('Runtime captures require unique frame indices in a fresh model frame-loop run')
    if a.contact_impulse_force_features and (a.reference or a.disable_learning or a.soft_asset!='block'):
        p.error('Learned contact force features require the inertial volumetric network')
    if a.material_momentum_checkpoint and (a.reference or a.disable_learning or a.soft_asset!='block'
                                           or a.substeps not in (1,2) or a.request_dt is not None):
        p.error('Material momentum weights require one or two substeps in the learned block-grasp run')
    if a.material_momentum_bilateral_support and not a.material_momentum_checkpoint:
        p.error('Bilateral support requires material momentum weights')
    if a.material_static_friction and not a.material_momentum_checkpoint:
        p.error('Static material friction requires material momentum weights')
    if a.rigid_support_checkpoint and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('The rigid support readout applies to learned rigid payload placement')
    if a.project_rigid_grasp_friction and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('Rigid grasp friction applies to learned rigid payload placement')
    if a.settled_grasp_friction and not a.material_strain_checkpoint:
        p.error('Settled grasp friction requires paired material weights')
    if a.settled_grasp_terminal_rate and not a.settled_grasp_friction:
        p.error('Terminal grasp rates require settled grasp friction')
    if a.project_material_jaw_normal and not a.material_strain_checkpoint:
        p.error('Jaw normal projection requires paired material weights')
    if a.material_jaw_normal_sweeps != 1 and not a.project_material_jaw_normal:
        p.error('Additional normal sweeps require jaw normal projection')
    if a.project_material_jaw_spin and not a.project_material_jaw_normal:
        p.error('Jaw spin projection requires jaw normal projection')
    if a.material_strain_checkpoint and not a.material_momentum_checkpoint:
        p.error('Local strain weights require the corresponding material momentum weights')
    full_strain_route=bool(a.material_strain_checkpoint and a.inertial_port_all_phases)
    if a.omit_analytic_strain_seed is None:
        a.omit_analytic_strain_seed=full_strain_route
    if a.learned_material_support is None:
        a.learned_material_support=full_strain_route and not a.inertial_support_angular_balance
    if a.omit_analytic_strain_seed and not full_strain_route:
        p.error('Omitting analytic strain features requires the full-timeline learned strain route')
    if a.learned_material_support and (not full_strain_route or a.inertial_support_angular_balance):
        p.error('Learned support requires the full strain route and replaces the optional angular support projection')
    capture_frames=set(a.capture_state_frames)
    if a.request_dt is not None and (a.reference or not math.isfinite(a.request_dt) or a.request_dt<=0):
        p.error('Positive finite --request-dt is available in model mode')
    if a.release_after is not None and (not math.isfinite(a.release_after)
            or not math.isfinite(a.release_duration) or a.release_after<a.start_time or a.release_duration<=0):
        p.error('--release-after requires a finite event after start_time and a positive duration')
    if a.release_after is None and a.release_duration!=.15:p.error('--release-duration requires --release-after')
    if a.disable_learning and a.reference:p.error('--disable-learning is available in model mode')
    if a.residual_iterations is not None and (a.reference or a.residual_iterations < 2):
        p.error('--residual-iterations requires a model run and at least two iterations')
    if a.refine_compression and (a.reference or a.soft_asset != 'block' or not a.auto_retry_rejected_steps
                                 or a.request_dt is not None):
        p.error('Compression refinement requires adaptive soft-block inference at the authored frame rate')
    if a.tet_volume_barrier is not None and (a.reference or a.soft_asset != 'block' or not 0 < a.tet_volume_barrier <= 1):
        p.error('Use a barrier volume ratio in (0, 1] for soft-block inference')
    if a.tet_distortion_activation is not None and (a.reference or a.soft_asset != 'block'
            or not math.isfinite(a.tet_distortion_activation) or a.tet_distortion_activation <= 0):
        p.error('Tetrahedron distortion stabilization requires soft-block inference and a positive finite activation')
    if a.tet_expansion_activation is not None and (a.reference or a.soft_asset != 'block'
            or not 1. < a.tet_expansion_activation < math.inf):
        p.error('Tetrahedron expansion stabilization requires soft-block inference and a finite activation above one')
    rigid_grasp_fallback = a.inertial_fallback if a.soft_asset == 'rigid_cloth' else None
    if a.inertial_fallback and (a.reference or a.disable_learning or
            a.soft_asset not in ('block','rigid_cloth') or not a.auto_retry_rejected_steps):
        p.error('Inertial fallback requires adaptive learned block-grasp or rigid-on-cloth inference')
    if a.reactive_rigid_prismatic_drives and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('Reactive rigid prismatic drives require learned rigid-on-cloth inference')
    if a.reactive_soft_prismatic_drives and (a.reference or a.soft_asset != 'block' or not a.material_strain_checkpoint):
        p.error('Reactive soft prismatic drives require learned soft-block dynamics and paired material weights')
    if a.explicit_prismatic_reaction and not a.reactive_rigid_prismatic_drives:
        p.error('Explicit prismatic loads require reactive drive dynamics')
    if a.coupled_rigid_grasp_load and not (a.reactive_rigid_prismatic_drives and a.project_rigid_grasp_normal):
        p.error('Coupled box and finger loads require reactive drives and normal contact projection')
    if a.balance_passive_rigid_momentum and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('Passive rigid momentum balance requires learned rigid-on-cloth inference')
    if a.passive_rigid_flat_patch and not a.balance_passive_rigid_momentum:
        p.error('The flat support patch requires passive momentum')
    if a.bound_free_rigid_momentum and not a.balance_passive_rigid_momentum:
        p.error('The free-flight momentum bound requires passive rigid momentum support')
    if a.bound_unilateral_grasp_momentum and not (a.bound_free_rigid_momentum and a.project_rigid_grasp_friction):
        p.error('The unilateral grasp bound requires the grasp and free-flight contact routes')
    if a.bound_rigid_shell_rebound and not a.balance_passive_rigid_momentum:
        p.error('The shell recoil bound requires passive rigid momentum support')
    if a.rigid_cloth_principal_stretch_limit is not None and (
            a.reference or a.soft_asset != 'rigid_cloth' or not 1. < a.rigid_cloth_principal_stretch_limit < float('inf')):
        p.error('Use a finite strain limit greater than one for learned rigid-on-cloth placement')
    if a.rigid_cloth_principal_stretch_sweeps != 4 and a.rigid_cloth_principal_stretch_limit is None:
        p.error('A strain projection budget requires the rigid-on-cloth stretch limit')
    if a.rigid_cloth_principal_minimum_stretch is not None and (a.rigid_cloth_principal_stretch_limit is None
            or not 0. < a.rigid_cloth_principal_minimum_stretch <= 1.):
        p.error('A minimum principal stretch requires the stretch limit and a ratio in (0, 1]')
    if a.bound_pinned_shell_energy and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('The pinned cloth energy bound applies to learned rigid-on-cloth placement')
    if a.dissipate_pinned_shell_contact and not a.balance_passive_rigid_momentum:
        p.error('Cloth contact dissipation requires passive rigid momentum support')
    if a.pinned_shell_terminal_contact and (a.reference or a.soft_asset != 'rigid_cloth'
                                              or not a.balance_passive_rigid_momentum):
        p.error('Terminal box and cloth damping requires passive rigid momentum support')
    if a.separate_box_from_pinned_shell and (a.reference or a.soft_asset != 'rigid_cloth'):
        p.error('Box and cloth separation requires learned rigid-on-cloth inference')
    if a.subdivide_pinned_shell_impact and (not a.separate_box_from_pinned_shell or not a.auto_retry_rejected_steps):
        p.error('Impact subdivision requires box and cloth separation and adaptive steps')
    if a.finer_rigid_payload_approach_m is not None and (
            a.reference or a.soft_asset != 'rigid_cloth' or not a.project_rigid_grasp_friction
            or not a.auto_retry_rejected_steps or a.substeps != 1
            or not 0. < a.finer_rigid_payload_approach_m <= a.motion_budget):
        p.error('Rigid payload refinement requires adaptive 60 Hz inference, grasp friction and a margin in the motion budget')
    if a.project_box_sheet_rates and not a.separate_box_from_pinned_shell:
        p.error('Box and cloth velocity projection requires the geometric overlap checks')
    if a.project_box_sheet_friction and not a.project_box_sheet_rates:
        p.error('Box and cloth friction requires the accepted normal impulse projection')
    if a.fused_box_sheet_witnesses and not a.separate_box_from_pinned_shell:
        p.error('Fused box-sheet witnesses require a receiving-shell contact setup')
    if a.predict_box_sheet_normal_contact and not (a.separate_box_from_pinned_shell and a.project_box_sheet_rates):
        p.error('Predictive shell contact requires box and sheet witness rate projection')
    if a.shell_payload_support_checkpoint and not (a.separate_box_from_pinned_shell and a.project_box_sheet_rates):
        p.error('Learned payload support requires the geometry and rate checks for the receiving cloth')
    if a.limit_expanding_shell_payload_gap and not a.shell_payload_support_checkpoint:
        p.error('The relative gap bound requires a learned payload support checkpoint')
    if a.consistent_shell_payload_transport and not a.shell_payload_support_checkpoint:
        p.error('Loaded patch transport bounds require a learned payload support checkpoint')
    if a.shell_payload_transport_stretch_limit is not None and (
            not a.consistent_shell_payload_transport or not 1. < a.shell_payload_transport_stretch_limit < float('inf')):
        p.error('A patch stretch limit must be finite, greater than one and used with consistent shell transport')
    if a.distribute_shell_payload_transport and not a.consistent_shell_payload_transport:
        p.error('Distributed shell transport requires the loaded patch rate bound')
    if a.shell_payload_transport_rings > 1 and not a.distribute_shell_payload_transport:
        p.error('Additional transport rings require distributed shell transport')
    if a.bound_supported_box_transport and not (a.separate_box_from_pinned_shell and a.bound_pinned_shell_energy):
        p.error('Box transport bounds require geometric support and the pinned energy budget')
    if (a.limit_box_contact_transport_strain or a.reproject_box_contact_transport_strain) and (
            not a.bound_supported_box_transport or a.rigid_cloth_principal_stretch_limit is None):
        p.error('The box contact strain bound requires supported box transport and a principal stretch limit')
    if a.couple_box_sheet_contact and not a.separate_box_from_pinned_shell:
        p.error('Coupled box and cloth projection requires the geometric overlap checks')
    if (a.damp_pinned_shell_material or a.damp_pinned_shell_terminal_rates) and (
            a.reference or a.soft_asset != 'rigid_cloth' or (a.damp_pinned_shell_terminal_rates and a.disable_learning)):
        p.error('Local material damping applies to learned rigid-on-cloth placement')
    if a.project_rigid_grasp_spin and not a.project_rigid_grasp_friction:
        p.error('The rigid grasp spin projection requires the grasp friction projection')
    if a.project_rigid_grasp_normal and not a.project_rigid_grasp_friction:
        p.error('The rigid normal load projection requires the grasp friction projection')
    if a.project_rigid_grasp_terminal_normal and not a.project_rigid_grasp_normal:
        p.error('The terminal rate projection requires opposing normal grasp loads')
    if a.rigid_grasp_normal_sweeps != 1 and not a.project_rigid_grasp_normal:
        p.error('Additional normal sweeps require the rigid normal load projection')
    if a.settled_grasp_bulk_friction and not a.settled_grasp_friction:
        p.error('Bulk grip friction requires the settled grasp projection')
    if rigid_grasp_fallback and (a.inertial_conservative_admission or a.inertial_steady_contact or a.inertial_steady_contact_only):
        p.error('Material contact routing is available for the deformable block')
    if (a.inertial_conservative_admission or a.inertial_steady_contact or a.inertial_steady_contact_only) and not a.inertial_fallback:
        p.error('Inertial admission policies require an explicit fallback checkpoint')
    if a.inertial_contact_load_guard and not a.inertial_steady_contact_only:
        p.error('The normal compression guard requires steady contact-only routing')
    if a.inertial_relative_contact_gate and not a.inertial_steady_contact_only:
        p.error('The relative contact gate requires steady contact-only routing')
    if a.inertial_contact_refresh_steps<0 or (a.inertial_contact_refresh_steps and not a.inertial_relative_contact_gate):
        p.error('A positive contact refresh interval requires the relative contact gate')
    if not math.isfinite(a.inertial_grasp_drift_limit) or a.inertial_grasp_drift_limit<0 or (
            a.inertial_grasp_drift_limit and not a.inertial_relative_contact_gate):
        p.error('A positive finite grasp drift limit requires the relative contact gate')
    if not .60 <= a.inertial_contact_volume_floor <= 1. or (
            a.inertial_contact_volume_floor != .60 and not a.inertial_steady_contact_only):
        p.error('A custom contact volume floor in [.60, 1] requires steady contact-only routing')
    if not math.isfinite(a.inertial_contact_minimum_lift) or a.inertial_contact_minimum_lift < 0. or (
            a.inertial_contact_minimum_lift and not a.inertial_steady_contact_only):
        p.error('A finite positive material lift threshold requires steady contact-only routing')
    if a.trace_inertial_substeps and (not (a.inertial_fallback or a.inertial_port_all_phases) or a.request_dt is not None):
        p.error('Inertial substep tracing requires a guarded or full-timeline contact frame-loop run')
    if a.inertial_port_all_phases and (a.reference or a.disable_learning or a.soft_asset not in ('block', 'rigid_cloth')):
        p.error('Full-timeline contact readout requires learned block or rigid-on-cloth dynamics')
    if a.inertial_support_angular_balance and a.reference:
        p.error('Inertial angular balance requires a learned readout')
    if a.request_dt is not None and a.resume_recording:p.error('Macro-step recordings require a fresh independent run')
    if not math.isfinite(a.gpu_memory_gib) or a.gpu_memory_gib<=2:
        p.error('GPU budget must be finite and exceed the two GiB native reserve')
    if not 0<=a.start_time<=4 or not 0<a.motion_budget<float('inf'):
        p.error('Start time must be between zero and four seconds, with a finite positive motion budget')
    if any(value is not None and not 0<value<float('inf') for value in (a.material_mu,a.material_lambda,a.arm_drive_ke,a.joint_linear_ke,a.joint_angular_ke)):
        p.error('Material and drive stiffness must be finite and positive')
    if a.friction is not None and not 0<=a.friction<float('inf'):p.error('Friction must be finite and nonnegative')
    if min(a.reference_iterations,a.reference_body_particle_buffer,a.reference_rigid_buffer)<1:p.error('Positive reference iteration/buffer budget required')
    if not math.isfinite(a.reference_mimic_relaxation) or not 0<a.reference_mimic_relaxation<=1:
        p.error('Reference mimic relaxation must be in (0, 1]')
    if a.reference and (a.articulation_modes or a.force_aware_anticipation):
        p.error('Experimental response/anticipation flags apply only to shared model inference')
    if a.reference and (a.neural_graphs or a.backbone_graphs or a.neural_precision!='fp32' or a.compact_diagnostics):
        p.error('Neural arithmetic options apply only to model inference')
    if a.neural_device and (a.device != 'cpu' or a.reference or a.disable_learning or a.inertial_fallback):
        p.error('Split-device inference requires CPU physics, a shared model and no analytic fallback checkpoint')
    if ((a.neural_graphs and not a.device.startswith('cuda')) or
            (a.backbone_graphs and not (a.device.startswith('cuda') or a.neural_device))):
        p.error('Neural graph replay requires CUDA')
    if a.controller_graph and not a.device.startswith('cuda'):
        p.error('Controller graph replay requires CUDA')
    if a.short_controller_iterations is not None and (a.device != 'cpu' or a.reference):
        p.error('Residual-checked shorter controller solves apply to CPU physics in learned inference')
    if a.collision_graphs and (a.reference or not a.device.startswith('cuda')):
        p.error('Collision graph replay requires CUDA model inference')
    if a.articulated_pose_graph and (a.reference or not a.device.startswith('cuda')):
        p.error('Articulated pose replay requires CUDA model inference')
    if a.backbone_graphs and a.neural_precision!='fp32':
        p.error('--backbone-graphs requires FP32 neural inference')
    if a.separate_coarse_step and (a.reference or not a.articulation_modes):p.error('Separate subspace scaling requires model mode with --articulation-modes')
    if a.residual_constraint_coarse and (a.reference or not a.articulation_modes):
        p.error('Coupled residual constraints require model mode with --articulation-modes')
    if a.residual_elastic_coarse and not a.residual_constraint_coarse:
        p.error('The material deformation direction requires --residual-constraint-coarse')
    if a.tet_volume_floor is not None and (a.reference or a.soft_asset == 'rigid_cloth' or not 0 < a.tet_volume_floor < 1):
        p.error('Choose a volume floor between zero and one for a tetrahedral model recording')
    if a.tet_volume_path_limiter and a.tet_volume_floor is None:
        p.error('The volume path limiter requires an explicit tetrahedral volume floor')
    if a.tet_volume_barrier_at_floor and (a.tet_volume_floor is None or a.tet_volume_barrier is None
                                         or a.tet_volume_floor >= a.tet_volume_barrier):
        p.error('A floor-relative barrier requires explicit volume floor and activation with floor < activation')
    if a.tet_volume_margin_recovery and not a.tet_volume_path_limiter:
        p.error('The volume margin recovery requires the volume path limiter')
    if a.jaw_overlap_onset_m is not None and (a.reference or a.soft_asset != 'block'
                                            or not 0. < a.jaw_overlap_onset_m < math.inf):
        p.error('The jaw overlap onset must be a positive finite distance in soft-block inference')
    if a.material_motion_modes and (a.reference or not a.articulation_modes):p.error('Material motion modes require model mode with --articulation-modes')
    if not 0<a.tangent_support_scale<float('inf') or a.reference and a.tangent_support_scale!=1.:
        p.error('Finite positive tangential scale is a model-only numerical setting')
    if not 0<a.rigid_tangent_support_scale<float('inf') or a.reference and a.rigid_tangent_support_scale!=1.:
        p.error('Finite positive rigid tangential scale is a model-only numerical setting')
    if not all(math.isfinite(value) for value in (a.grasp_x,a.grasp_yaw,a.grasp_height,a.grip_open,a.grip_closed)) or not 0<=a.grip_closed<=a.grip_open<=.04:
        p.error('Finite grasp targets and 0 <= closed <= open <= 0.04 m are required')
    if not a.reference and (a.reference_iterations!=10 or a.reference_body_particle_buffer!=256 or a.reference_rigid_buffer!=64 or a.reference_mimic_relaxation!=1. or a.reference_mimic_final_only or a.reference_audit_substeps or a.reference_record_substeps):
        p.error('Reference-only solver budgets are unavailable in model mode')
    if a.reference_record_substeps:a.reference_audit_substeps=True
    report_path = a.output/'run.json'
    if report_path.exists(): raise FileExistsError(report_path)
    from wp_vbd.gpu_ownership import claim_cuda
    inference_device = a.neural_device or a.device
    ownership = claim_cuda(inference_device, ROOT)
    a.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    # GitPython is needed even for cached Newton assets. Keep root binary
    # packages first, appending only the existing Newton environment.
    sys.path.append(str(NEWTON_ROOT/'.venv/lib/python3.12/site-packages'))
    from wp_vbd.franka_vbd_scene import DEFAULT_BLOCK_SIZE, build, controller
    if a.soft_asset=='rigid_cloth':
        from wp_vbd.franka_rigid_cloth_scene import CLOTH_MATERIAL, build, controller
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    budget = GpuBudget(inference_device, a.gpu_memory_gib)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device(a.device)
    if a.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    original_vbd = newton.solvers.SolverVBD
    overrides = dict(iterations=a.reference_iterations, integrate_with_external_rigid_solver=False, particle_enable_self_contact=False,
                     rigid_body_contact_buffer_size=a.reference_rigid_buffer,
                     rigid_body_particle_contact_buffer_size=a.reference_body_particle_buffer,
                     rigid_joint_linear_ke=a.joint_linear_ke, rigid_joint_angular_ke=a.joint_angular_ke,
                     rigid_joint_linear_kd=0., rigid_joint_angular_kd=0.)
    bound = inspect.signature(original_vbd).bind(None, **overrides); bound.apply_defaults()
    configuration = {k:v for k,v in bound.arguments.items() if k not in ('model','collision_pipeline')}
    calls = {'vbd_construct':0, 'vbd_step':0, 'featherstone_construct':0, 'featherstone_step':0}
    def forbidden(kind):
        def fail(*unused, **kwargs):
            calls[kind] += 1
            raise AssertionError('Forbidden solver in shared-network inference: '+kind)
        return fail
    newton.solvers.SolverFeatherstone.__init__ = forbidden('featherstone_construct')
    newton.solvers.SolverFeatherstone.step = forbidden('featherstone_step')
    if not a.reference:
        original_vbd.__init__ = forbidden('vbd_construct'); original_vbd.step = forbidden('vbd_step')
    if a.soft_asset == 'rigid_cloth':
        asset_options = {'place_height': a.place_height}
        if a.payload_size_m is not None:
            asset_options['payload_size'] = a.payload_size_m
        if a.payload_density_kg_m3 is not None:
            asset_options['payload_density'] = a.payload_density_kg_m3
        if a.cloth_material is not None:
            asset_options['cloth_material'] = dict(zip(CLOTH_MATERIAL, a.cloth_material, strict=True))
    else:
        if any(p is not None for p in (a.payload_size_m, a.payload_density_kg_m3, a.cloth_material)):
            p.error('Payload and receiving cloth parameters require --soft-asset rigid_cloth')
        asset_options = {'block_size': a.block_size_m}
    begin = time.perf_counter(); e = build(wp, newton, device=a.device, soft_asset=a.soft_asset, substeps=a.substeps, start_time=a.start_time,
                                           material_mu=a.material_mu,material_lambda=a.material_lambda,arm_drive_ke=a.arm_drive_ke,
                                           grasp_x=a.grasp_x,grasp_yaw=a.grasp_yaw,grip_open=a.grip_open,grip_closed=a.grip_closed,friction=a.friction,
                                           grasp_height=a.grasp_height, **asset_options)
    if a.request_dt is not None:
        e.sim_dt=e.frame_dt=a.request_dt;e.sim_substeps=1
    if a.controller_graph:
        from wp_vbd.franka_vbd_scene import enable_controller_graph
        enable_controller_graph(e, wp)
    if a.reuse_fixed_drive_target:
        ik = e.helper.ik_solver
        if ik.n_seeds != 1 or ik.sampler.value != 'none':
            p.error('Fixed IK reuse requires a deterministic single seed')
        e.helper.fixed_drive_target_cache = {'hits': 0}
    if a.short_controller_iterations is not None:
        e.helper.short_drive_target = dict(iterations=a.short_controller_iterations, maximum_cost=1e-10,
                                           attempts=0, accepted=0, peak_accepted_cost=0.,
                                           backup=wp.empty_like(e.helper.ik_joint_q))
    if a.contact_mode!='full':
        flags=e.model.shape_flags.numpy()
        mask=int(newton.ShapeFlags.COLLIDE_PARTICLES)
        if a.contact_mode=='none':mask|=int(newton.ShapeFlags.COLLIDE_SHAPES)
        e.model.shape_flags.assign(flags & ~mask)
    source_files=sorted((ROOT/'src/wp_vbd').glob('*.py'))
    implementation={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__),*source_files]}
    for relative,expected in implementation.items():
        payload=(ROOT/relative).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=expected:raise RuntimeError('Implementation changed while freezing this run')
        target=a.output/'implementation_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(implementation,indent=2)+'\n')
    checkpoint_sha = None; checkpoint_step = None; reference_adaptation = None; precision = None; resume = None
    neural_bridge = None
    from wp_vbd.neural_cuda_graph import BackboneReplay,enable_attention_replay,attention_replay_report
    backbone_replay=None
    fallback=None
    if a.reference:
        if a.reference_mimic_relaxation!=1. or a.reference_mimic_final_only:
            from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation
            reference_adaptation=ReferenceMimicRelaxation(a.reference_mimic_relaxation,
                projection_interval=a.reference_iterations if a.reference_mimic_final_only else 1).install()
        pipeline = newton.CollisionPipeline(e.model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
        contacts = pipeline.contacts(); solver = original_vbd(e.model, **overrides)
        scene = None; network = None
    else:
        checkpoint_sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        stored = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
        checkpoint_step = stored['step']
        model_config = stored['model_config'] if 'model_config' in stored else stored['config']['model']
        saved_local_heads=model_config.get('elastic_shape_local_heads',0)
        if a.elastic_local_heads>max(2,saved_local_heads):
            p.error('Runtime local head count may not exceed the saved two-head architecture')
        runtime_config={**model_config,'elastic_shape_local_heads':max(saved_local_heads,a.elastic_local_heads),
                        'learned_contact_tangent_seed':bool(model_config.get('learned_contact_tangent_seed',False)
                            or a.learned_contact_memory)}
        if a.residual_constraint_coarse:
            if not model_config.get('residual_optimizer'):
                p.error('Coupled residual constraints require a shared residual optimizer checkpoint')
            runtime_config['residual_constraint_coarse'] = True
        if a.persistent_rigid_friction:
            runtime_config['persistent_rigid_friction'] = True
        if a.residual_fixed_friction_potential:
            if not model_config.get('residual_optimizer'):
                p.error('A fixed friction potential requires a shared residual optimizer checkpoint')
            runtime_config['residual_fixed_friction_potential'] = True
        if a.tet_volume_floor is not None and not model_config.get('residual_optimizer'):
            p.error('The accepted-path volume floor requires a shared residual optimizer checkpoint')
        if a.refine_compression and not model_config.get('residual_optimizer'):
            p.error('Compression refinement requires a shared residual optimizer checkpoint')
        if a.tet_volume_barrier is not None:
            runtime_config['residual_tet_volume_barrier'] = a.tet_volume_barrier
        if a.tet_distortion_activation is not None:
            runtime_config['residual_tet_distortion_activation'] = a.tet_distortion_activation
        if a.residual_iterations is not None:
            if not model_config.get('residual_optimizer'):
                p.error('--residual-iterations requires a shared residual optimizer checkpoint')
            runtime_config['unroll'] = a.residual_iterations
        if a.analytic_elastic_postsolve is not None:runtime_config['analytic_elastic_postsolve']=a.analytic_elastic_postsolve
        if a.analytic_predictor_rounds is not None:runtime_config['analytic_predictor_rounds']=a.analytic_predictor_rounds
        if a.mimic_metric_tangent is not None:runtime_config['mimic_metric_tangent']=a.mimic_metric_tangent
        runtime_config['contact_aware_warm_start']=a.contact_aware_warm_start
        if a.resident_static_structure:
            runtime_config['resident_static_structure'] = True
        if a.inertial_support_angular_balance:
            if not runtime_config.get('inertial_volume_support'):
                p.error('Angular support balance requires an inertial volume-support checkpoint')
            runtime_config['inertial_support_angular_balance']=True
        from wp_vbd.inference_policy import configure
        if a.inertial_port_all_phases:
            if not runtime_config.get('direct_inertial_prediction') or not runtime_config.get('inertial_contact_port_readout'):
                p.error('Full-timeline contact readout requires a checkpoint trained with the inertial contact head')
            runtime_config['inertial_contact_port_all_phases']=True
        from wp_vbd.shared_material_correction import apply_override
        apply_override(runtime_config,a.shared_material_correction,omit=a.omit_final_material_correction)
        runtime_config=configure(runtime_config,a.execution_policy)
        if a.deterministic_algorithms is not None:
            runtime_config['inference_deterministic_algorithms'] = a.deterministic_algorithms
        network = MixedSolver(runtime_config).to(a.device).eval()
        missing,unexpected=network.load_state_dict(stored['model'],strict=False)
        allowed_missing=set()
        for prefix,module in (('elastic_shape_head',network.elastic_shape_head),
                              ('contact_tangent_head',network.contact_tangent_head)):
            keys={prefix+'.'+name for name in module.state_dict()} if module is not None else set()
            absent=keys & set(missing)
            if prefix=='elastic_shape_head' and absent:
                new={key for key in keys if '.local_network.' in key}
                if absent==new:allowed_missing|=new
                elif keys.issubset(missing):allowed_missing|=keys
                else:raise ValueError('Incomplete checkpoint elastic shape head')
            elif prefix=='contact_tangent_head' and absent:
                if keys.issubset(missing):allowed_missing|=keys
                else:raise ValueError('Incomplete checkpoint contact tangent head')
        if set(missing)!=allowed_missing or unexpected:
            raise ValueError(f'Unexpected runtime checkpoint migration: missing={missing}, unexpected={unexpected}')
        if not a.terminal_velocity:network.terminal_velocity=None
        if network.elastic_shape_head is not None:network.elastic_shape_head.local_heads=a.elastic_local_heads
        network.config['elastic_shape_local_heads']=a.elastic_local_heads
        network.config['learned_contact_tangent_seed']=bool(a.learned_contact_memory)
        network.config['contact_tangent_seed_scale']=a.contact_seed_scale
        if a.resume_recording:
            previous=json.loads((a.resume_recording/'run.json').read_text())
            if previous['status']=='RUNNING':raise ValueError('A live model recording cannot be restored')
            if (previous['mode']!='shared_network_inference' or previous['scene']!='research.franka_vbd_'+a.soft_asset
                    or previous['initial_command_time']!=0.):
                raise ValueError('A model-produced prefix with the same scene and command origin is required')
            if previous['checkpoint_sha256']!=checkpoint_sha or previous['newton_source']!=newton_provenance or previous['physical_dt']!=e.sim_dt:
                raise ValueError('Model weights, Newton source and physical timestep must match the prefix')
            if previous.get('solver_parameters', {}).get('model_unroll', model_config.get('unroll')) != network.config.get('unroll'):
                raise ValueError('Residual iteration budget must match the prefix')
            previous_solver = previous['solver_parameters']
            for key in ('persistent_rigid_friction', 'residual_fixed_friction_potential'):
                if bool(previous_solver.get(key, model_config.get(key))) != bool(runtime_config.get(key)):
                    raise ValueError('Model continuation must preserve the recorded friction policy')
            if any(previous['forbidden_solver_calls'].values()) or previous['teacher_trajectory_reads']:
                raise ValueError('Teacher/native-solver recordings are not model continuation inputs')
            if (previous.get('mimic_metric_tangent',False)!=runtime_config.get('mimic_metric_tangent',False) or
                    previous.get('contact_aware_warm_start',False)!=a.contact_aware_warm_start or
                    previous.get('surface_tangent_history',False)!=bool(a.surface_tangent_history or a.learned_contact_memory) or
                    previous.get('native_mimic_roundoff_repair',False)!=a.native_mimic_roundoff_repair):
                raise ValueError('Continuation must preserve the recorded projection/contact policy; use explicit legacy flags or start a fresh recording')
            expected={'arm_drive_ke':a.arm_drive_ke,'joint_linear_ke':a.joint_linear_ke,'joint_angular_ke':a.joint_angular_ke,
                      'friction_override':a.friction,'grip_open':a.grip_open,'grip_closed':a.grip_closed,'grasp_height':a.grasp_height}
            if any(previous['physical_parameters'][key]!=value for key,value in expected.items()):
                raise ValueError('Model continuation cannot change physical parameters')
            previous_physical = previous['physical_parameters']
            if a.soft_asset == 'rigid_cloth' and (previous_physical.get('payload_size_m', [.05] * 3) != list(e.payload_size)
                    or previous_physical.get('payload_density_kg_m3', 400.) != e.payload_density
                    or previous_physical.get('cloth_material', CLOTH_MATERIAL) != e.cloth_material):
                raise ValueError('Model continuation cannot change payload or receiving cloth properties')
            if (previous['articulation_modes']!=a.articulation_modes or previous['separate_coarse_step']!=a.separate_coarse_step or
                previous.get('residual_constraint_coarse',False)!=runtime_config.get('residual_constraint_coarse',False) or
                previous.get('residual_elastic_coarse',False)!=a.residual_elastic_coarse or
                previous.get('tet_volume_path_limiter', False) != a.tet_volume_path_limiter or
                previous['solver_parameters']['soft_tangent_support_scale']!=a.tangent_support_scale or
                previous['solver_parameters'].get('rigid_tangent_support_scale',1.)!=a.rigid_tangent_support_scale or
                previous['solver_parameters']['force_aware_material_anticipation']!=a.force_aware_anticipation):
                raise ValueError('Model continuation requires the same physical response settings')
            with np.load(a.resume_recording/'trajectory.npz') as archive:
                tape={key:archive[key].copy() for key in archive.files}
            count=previous['frames_completed']
            if not 0<count<a.frames or len(tape['physical_time'])<count+1 or not np.allclose(tape['physical_time'][:count+1],np.arange(count+1)*e.frame_dt,rtol=0,atol=1e-10):
                raise ValueError('A nonempty, frame-aligned accepted prefix shorter than the requested timeline is required')
            # Failure diagnostics may append an accepted partial frame.
            # Restore the last complete frame and replay the incomplete
            # interval from its own model state, never from teacher data.
            for key in ('physical_time','particle_position','particle_velocity','body_pose','body_velocity','joint_position','joint_target'):
                tape[key]=tape[key][:count+1]
            if not np.array_equal(tape['particle_rest'],e.model.particle_q.numpy()) or not np.array_equal(tape['faces'],e.model.tri_indices.numpy()):
                raise ValueError('Rest assets/topology must match the model recording')
            runtime = None
            runtime_path = None
            if a.soft_asset == 'block':
                material = e.model.tet_materials.numpy()[0].tolist()
                if (previous_physical['tet_material'] != material
                        or not np.array_equal(tape['tets'], e.model.tet_indices.numpy())
                        or previous_physical['grasp_x'] != a.grasp_x or previous_physical['grasp_yaw'] != a.grasp_yaw
                        or previous['device'] != inference_device or previous['physics_device'] != str(e.model.device)
                        or previous['learning_enabled'] != (not a.disable_learning) or a.inertial_fallback
                        or a.refine_compression or previous.get('inertial_fallback') or previous.get('compression_refinement')):
                    raise ValueError('Block continuation requires the same learned block, device and controller without auxiliary history')
                runtime_path = a.resume_recording / f'runtime_state_{count:06d}.npz'
                if not runtime_path.is_file():
                    runtime_path = a.resume_recording / 'final_runtime_state.npz'
                with np.load(runtime_path, allow_pickle=False) as archive:
                    runtime = {key: archive[key] for key in archive.files}
                if (int(runtime['frame']) != count or float(runtime['physical_time']) != tape['physical_time'][-1]
                        or float(runtime['physical_time']) != previous['physical_seconds']
                        or not 0 < float(runtime['previous_dt']) <= e.frame_dt):
                    raise ValueError('Block continuation requires a saved state at the last complete frame')
            for field,key in (('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')):
                value=tape[key][-1]
                if not np.isfinite(value).all() or runtime is not None and not np.array_equal(runtime[field], value):
                    raise ValueError('Model continuation state must be finite and match the saved trajectory')
                getattr(e.state_0,field).assign(value)
            if runtime is None:
                wp.to_torch(e.helper.ik_joint_q)[0,:9].copy_(torch.as_tensor(tape['joint_target'][-1,:9],device=a.device))
            else:
                if not np.array_equal(runtime['joint_target_q'], tape['joint_target'][-1]):
                    raise ValueError('The saved controller targets must match the trajectory')
                e.helper.ik_joint_q.assign(runtime['ik_joint_q'])
            e.control.joint_target_q.assign(tape['joint_target'][-1])
            resume={'report':previous,'tape':tape,'frames':count,'runtime':runtime,
                    'provenance':{'recording':str(a.resume_recording.resolve()),
                      'trajectory_sha256':hashlib.sha256((a.resume_recording/'trajectory.npz').read_bytes()).hexdigest(),
                      'source_manifest_sha256':hashlib.sha256((a.resume_recording/'implementation_snapshot_manifest.json').read_bytes()).hexdigest(),
                      'accepted_frame_prefix':count,'accepted_physical_seconds':count*e.frame_dt,
                      'ignored_incomplete_substeps':0 if runtime is not None else previous['physical_substeps']-count*a.substeps,
                      'teacher_trajectory_reads':0,
                      'history_policy':('Native buffers, controller seed, clock and solver history from the last complete frame.'
                                        if runtime is not None else 'Static pins retained; joint winding reinitialized from this accepted model pose within the original branch. No contact dual history persists across physical steps.'),
                      'controller_place_height_m':a.place_height}}
            if runtime_path is not None:
                resume['provenance']['runtime_state_sha256'] = hashlib.sha256(runtime_path.read_bytes()).hexdigest()
        if a.neural_graphs:enable_attention_replay(network)
        from wp_vbd.neural_precision import NeuralPrecision
        response = network.residual_optimizer if network.residual_optimizer is not None else network.protected_response
        precision=NeuralPrecision(response,a.neural_precision,inference_device)
        if a.neural_device:
            from wp_vbd.neural_device_bridge import BackboneDeviceBridge
            backbone = getattr(network.protected_response, 'hierarchy', None)
            if backbone is None:
                p.error('Split-device inference requires a hierarchical checkpoint')
            neural_bridge = BackboneDeviceBridge(backbone, inference_device, capture=a.backbone_graphs)
            backbone_replay = neural_bridge.replay
            backbone._backbone_replay = neural_bridge
        scene = export_model(e.model, configuration, 'research.franka_vbd_'+a.soft_asset, newton, e.sim_dt, a.device)
        if a.tet_expansion_activation is not None:
            if not runtime_config.get('residual_optimizer'):
                p.error('Tetrahedron expansion stabilization requires a shared residual optimizer checkpoint')
            scene.residual_tet_expansion_activation = a.tet_expansion_activation
        if a.jaw_overlap_onset_m is not None:
            jaws = tuple(e.model.particle_count + i for i, label in enumerate(e.model.body_label)
                         if label.rsplit('/', 1)[-1] in ('fr3_leftfinger', 'fr3_rightfinger'))
            if len(jaws) != 2:
                raise ValueError('The soft block scene must expose both finger bodies')
            scene.metadata.update(residual_surface_overlap_onset_m=a.jaw_overlap_onset_m,
                                  residual_surface_overlap_owner=jaws)
        if a.tet_volume_floor is not None:
            scene.tet_floor = a.tet_volume_floor
            scene.residual_tet_barrier_floor = a.tet_volume_floor if a.tet_volume_barrier_at_floor else 0.
            scene.certify_float32_tet_path = wp.to_torch(e.model.particle_q).dtype == torch.float32
            scene.project_residual_tet_compression = True
            scene.metadata['residual_tet_volume_path_limiter'] = a.tet_volume_path_limiter
            scene.metadata['residual_tet_volume_margin_recovery'] = a.tet_volume_margin_recovery
        scene.metadata['surface_witness_cpu_kernel'] = a.surface_witness_cpu_kernel
        scene.metadata.update(
            articulated_pose_graph=a.articulated_pose_graph,
            articulated_pose_cpu_kernel=a.articulated_pose_cpu_kernel,
            articulated_pose_trace=a.device == 'cpu' and a.resident_static_structure,
            prismatic_mimic_rows=a.execution_policy == 'assembly',
            single_axis_joint_rows=a.execution_policy == 'assembly',
        )
        if neural_bridge:
            scene.metadata['reuse_neural_partition'] = True
        if a.backbone_graphs and neural_bridge is None:
            backbone=network.protected_response.hierarchy
            backbone_replay=BackboneReplay(backbone,maximum_entries=3,row_bucket=64,allow_mixed=True)
            backbone._backbone_replay=backbone_replay
            scene.metadata['reuse_neural_partition']=True
        if a.material_momentum_checkpoint:
            from wp_vbd.material_momentum_readout import setup_runtime
            if not (runtime_config.get('direct_inertial_prediction') and runtime_config.get('inertial_coupled_readout')):
                p.error('Material momentum weights require coupled inertial inference')
            try:
                setup_runtime(scene, e.model, wp, newton, a.material_momentum_checkpoint, a.material_strain_checkpoint)
            except ValueError as error:
                p.error(str(error))
            if abs(scene.metadata['material_readout_dt']-e.sim_dt)>1e-10:
                p.error('Choose the substep count matching the material checkpoint cadence')
            if a.material_static_friction and scene.material_momentum_readout.relative is None:
                p.error('Static material friction requires weights with the relative carrier readout')
            scene.metadata['material_momentum_bilateral_support']=a.material_momentum_bilateral_support
            scene.metadata['material_static_friction']=a.material_static_friction
            scene.metadata['settled_grasp_friction'] = a.settled_grasp_friction
            scene.metadata['settled_grasp_bulk_friction'] = a.settled_grasp_bulk_friction
            scene.metadata['settled_grasp_terminal_rate'] = a.settled_grasp_terminal_rate
            scene.metadata['project_material_jaw_normal'] = a.project_material_jaw_normal
            scene.metadata['material_jaw_normal_sweeps'] = a.material_jaw_normal_sweeps
            scene.metadata['project_material_jaw_spin'] = a.project_material_jaw_spin
            if a.reactive_soft_prismatic_drives:
                if not runtime_config.get('inertial_joint_coordinates'):
                    p.error('Reactive soft prismatic drives require the shared joint-coordinate readout')
                scene.metadata['reactive_surface_load'] = True
            if a.material_strain_checkpoint:
                scene.metadata['omit_analytic_strain_seed']=a.omit_analytic_strain_seed
                scene.metadata['learned_material_support']=a.learned_material_support
                if a.learned_volume_floor is not None:
                    scene.metadata['learned_volume_floor']=a.learned_volume_floor
                if a.learned_overlap_limit_m is not None:
                    scene.metadata['learned_overlap_limit_m']=a.learned_overlap_limit_m
                if a.material_floor_overlap_limit_m is not None:
                    scene.metadata['material_floor_overlap_limit_m']=a.material_floor_overlap_limit_m
                scene.metadata['coupled_surface_overlap_repair']=a.coupled_surface_overlap_repair
                scene.metadata['repair_articulated_contact']=a.repair_articulated_contact
                scene.metadata['fractional_material_readout']=a.fractional_material_readout
        if a.contact_impulse_force_features:
            if not runtime_config.get('direct_inertial_prediction'):
                p.error('Learned contact force features require an inertial checkpoint')
            from wp_vbd.contact_impulse import ContactImpulse
            impulse_weights=torch.load(a.contact_impulse_force_features,map_location='cpu',weights_only=True)
            if impulse_weights.get('schema')!='shared_contact_impulse_v2':
                p.error('Invalid shared contact impulse checkpoint')
            scene.contact_impulse_force_readout=ContactImpulse().to(a.device).eval()
            scene.contact_impulse_force_readout.load_state_dict(impulse_weights['model'])
            scene.metadata['contact_impulse_force_features_sha256']=hashlib.sha256(a.contact_impulse_force_features.read_bytes()).hexdigest()
            scene.metadata['contact_impulse_force_scope']=a.contact_impulse_force_scope
        scene.metadata['detection_motion_budget']=a.motion_budget
        if a.zero_unloaded_drive_bias and not runtime_config.get('inertial_joint_coordinates'):
            p.error('Load-gated drive bias requires the shared joint-coordinate readout')
        scene.metadata['zero_unloaded_drive_bias'] = a.zero_unloaded_drive_bias
        scene.metadata['evaluate_all_line_search_rays']=a.exhaustive_line_search
        if a.compact_diagnostics:scene.metadata['compact_numerical_diagnostics']=True
        if a.compact_terminal_rows:scene.metadata['compact_surface_terminal_rows']=True
        scene.metadata['repair_native_mimic_roundoff']=a.native_mimic_roundoff_repair
        scene.metadata['bounded_motion_forecast_target_only']=True
        if a.articulation_modes:scene.metadata['joint_tree_coarse_modes']='scalar_tree_twelve_columns_v307'
        if a.separate_coarse_step:scene.metadata['separate_coarse_ray_step']=True
        if a.material_motion_modes:scene.metadata['articulation_material_motion_modes']=True
        if a.residual_elastic_coarse:scene.metadata['elastic_shape_response']=True
        if a.soft_asset=='rigid_cloth':
            if not a.articulation_modes:p.error('Rigid/cloth scenes require --articulation-modes')
            scene.metadata['independent_object_motion_modes']=True
            scene.metadata['coupled_surface_overlap_repair'] = a.coupled_surface_overlap_repair
            scene.metadata['repair_articulated_contact'] = a.repair_articulated_contact
            if a.project_rigid_grasp_friction:
                if not runtime_config.get('inertial_coupled_readout'):
                    p.error('Rigid grasp friction requires coupled inertial inference')
                scene.metadata['rigid_grasp_contact_owner'] = e.model.particle_count + e.payload_id
                scene.metadata['finer_rigid_payload_approach_m'] = a.finer_rigid_payload_approach_m
                scene.metadata['project_rigid_grasp_spin'] = a.project_rigid_grasp_spin
                scene.metadata['project_rigid_grasp_normal'] = a.project_rigid_grasp_normal
                scene.metadata['project_rigid_grasp_terminal_normal'] = a.project_rigid_grasp_terminal_normal
                scene.metadata['rigid_grasp_normal_sweeps'] = a.rigid_grasp_normal_sweeps
            if a.reactive_rigid_prismatic_drives:
                if not runtime_config.get('inertial_joint_coordinates'):
                    p.error('Reactive rigid prismatic drives require the shared joint-coordinate readout')
                scene.metadata['prismatic_contact_payload'] = e.model.particle_count + e.payload_id
                scene.metadata['use_explicit_prismatic_reaction'] = a.explicit_prismatic_reaction
                scene.metadata['couple_rigid_grasp_load'] = a.coupled_rigid_grasp_load
            if a.balance_passive_rigid_momentum:
                if not runtime_config.get('inertial_coupled_readout'):
                    p.error('Passive rigid momentum balance requires coupled inertial inference')
                scene.metadata.update(passive_support_momentum_owner=e.model.particle_count + e.payload_id,
                                      project_passive_ground_rates=True,
                                      bound_free_rigid_momentum=a.bound_free_rigid_momentum,
                                      bound_unilateral_grasp_momentum=a.bound_unilateral_grasp_momentum,
                                      bound_rigid_shell_rebound=a.bound_rigid_shell_rebound,
                                      dissipate_pinned_shell_contact=a.dissipate_pinned_shell_contact)
                if a.pinned_shell_terminal_contact:
                    scene.metadata['pinned_shell_terminal_contact_owner'] = e.model.particle_count + e.payload_id
            if a.rigid_cloth_principal_stretch_limit is not None:
                scene.metadata['shell_principal_stretch_limit'] = a.rigid_cloth_principal_stretch_limit
                scene.metadata['shell_principal_minimum_stretch'] = a.rigid_cloth_principal_minimum_stretch
                scene.metadata['shell_principal_stretch_sweeps'] = a.rigid_cloth_principal_stretch_sweeps
            scene.metadata['bound_pinned_shell_energy'] = a.bound_pinned_shell_energy
            scene.metadata['damp_pinned_shell_material'] = a.damp_pinned_shell_material
            scene.metadata['damp_pinned_shell_terminal_rates'] = a.damp_pinned_shell_terminal_rates
            if a.separate_box_from_pinned_shell:
                from wp_vbd.shell_contact_stability import install_pinned_shell_box
                install_pinned_shell_box(scene, e.model, e.payload_id, newton)
                scene.fused_box_sheet_witnesses = a.fused_box_sheet_witnesses
                scene.metadata['subdivide_pinned_shell_impact'] = a.subdivide_pinned_shell_impact
                scene.metadata['couple_box_sheet_contact'] = a.couple_box_sheet_contact
                scene.metadata['project_box_sheet_rates'] = a.project_box_sheet_rates
                scene.metadata['predict_box_sheet_normal_contact'] = a.predict_box_sheet_normal_contact
                scene.metadata['project_box_sheet_friction'] = a.project_box_sheet_friction
                scene.metadata['bound_supported_box_transport'] = a.bound_supported_box_transport
                scene.metadata['limit_box_contact_transport_strain'] = a.limit_box_contact_transport_strain
                scene.metadata['reproject_box_contact_transport_strain'] = a.reproject_box_contact_transport_strain
                scene.metadata['limit_expanding_shell_payload_gap'] = a.limit_expanding_shell_payload_gap
                scene.metadata['consistent_shell_payload_transport'] = a.consistent_shell_payload_transport
                scene.metadata['shell_payload_transport_stretch_limit'] = a.shell_payload_transport_stretch_limit
                if a.shell_payload_support_checkpoint:
                    from wp_vbd.shell_payload_support import ShellPayloadSupport
                    support = torch.load(a.shell_payload_support_checkpoint, map_location='cpu', weights_only=True)
                    scene.shell_payload_support = ShellPayloadSupport.from_checkpoint(support).to(a.device).eval()
                    if a.consistent_shell_payload_transport and not scene.shell_payload_support.coupled:
                        p.error('Loaded patch rate bounds require a coupled payload support checkpoint')
                    if a.distribute_shell_payload_transport:
                        from wp_vbd.shell_payload_support import install_patch_transport_stencil
                        install_patch_transport_stencil(scene, a.shell_payload_transport_rings)
            if a.passive_rigid_flat_patch:
                from wp_vbd.rigid_support_readout import install_flat_patch

                install_flat_patch(scene, e.model, e.payload_id, newton)
        if a.rigid_support_checkpoint:
            from wp_vbd.rigid_support_readout import install
            if not runtime_config.get('inertial_coupled_readout'):
                p.error('Rigid support weights require coupled inertial inference')
            install(scene, a.rigid_support_checkpoint, a.device)
        if a.kinematic_cache is not None:network.config['inference_kinematics_cache']=a.kinematic_cache
        network.config['fast_inference_assembly']=network.config['fast_inference_assembly'] or a.fast_assembly
        network.config['compiled_contact_rows']=network.config['compiled_contact_rows'] or a.compiled_contact_rows
        network.config['compiled_kinematics']=network.config['compiled_kinematics'] or a.compiled_kinematics
        scene.metadata['soft_tangent_support_scale']=a.tangent_support_scale
        scene.metadata['rigid_tangent_support_scale']=a.rigid_tangent_support_scale
        scene.metadata['closed_form_surface_tangent_support']=a.closed_form_tangent_support
        scene.metadata['closed_form_rigid_tangent_support']=a.closed_form_tangent_support
        scene.metadata['record_grasp_forces']=True
        if a.force_aware_anticipation:scene.metadata['force_aware_material_anticipation']=True
        if a.learned_contact_memory or a.surface_tangent_history:
            scene.metadata['surface_tangent_memory']=True
            scene.metadata['surface_tangent_history_capacity']=8192
            scene.metadata['surface_tangent_gpu_search']=a.surface_tangent_gpu_search
        network.config['learned_contact_tangent_seed']=bool(a.learned_contact_memory)
        network.config['elastic_shape_local_heads']=a.elastic_local_heads
        solver = SurfaceJointExampleSolver(network, scene, e.sim_dt, wp, newton, e.model, e.state_0)
        solver.learned=not a.disable_learning
        if a.compact_motion_budget:
            solver.enable_compact_collision(*a.compact_motion_budget)
        if a.collision_graphs:
            for oracle in (solver.oracle, *getattr(solver, 'compact_oracles', ())):
                oracle.enable_collision_graph()
        if a.auto_retry_rejected_steps and e.sim_dt>=1/600-1e-12:
            from wp_vbd.adaptive_step import AdaptiveStepConfig
            solver.enable_adaptive_steps(AdaptiveStepConfig(maximum_dt=e.sim_dt,
                minimum_dt=1/600,maximum_attempts=256,
                maximum_substeps=128,motion_safety=.8,relative_update_limit=.15))
        elif a.auto_retry_rejected_steps:
            scene.metadata['adaptive_retry_bypassed_below_floor']=True
        if a.inertial_fallback:
            from wp_vbd.inertial_fallback import InertialFallback
            if solver.adaptive_stepper is None:raise ValueError('Inertial fallback requires adaptive integration')
            baseline=torch.load(a.inertial_fallback,map_location='cpu',weights_only=True)
            base_config=configure(baseline['model_config'],a.execution_policy)
            base_config.update(mimic_metric_tangent=a.mimic_metric_tangent,
                               contact_aware_warm_start=a.contact_aware_warm_start,
                               elastic_shape_local_heads=a.elastic_local_heads,
                               learned_contact_tangent_seed=bool(a.learned_contact_memory))
            fallback=MixedSolver(base_config).to(a.device).eval()
            fallback.load_state_dict(baseline['model'],strict=True)
            if not a.terminal_velocity:fallback.terminal_velocity=None
            solver.inertial_fallback=InertialFallback(network,fallback,
                conservative=a.inertial_conservative_admission,steady_contact=a.inertial_steady_contact,
                contact_only=a.inertial_steady_contact_only,contact_load_guard=a.inertial_contact_load_guard,
                relative_contact_gate=a.inertial_relative_contact_gate,refresh_steps=a.inertial_contact_refresh_steps,
                grasp_drift_limit=a.inertial_grasp_drift_limit,minimum_contact_volume=a.inertial_contact_volume_floor,
                minimum_contact_lift=a.inertial_contact_minimum_lift,
                maximum_analytic_dt=min(e.sim_dt,1/240) if rigid_grasp_fallback else None,
                support_approach_margin=a.inertial_rigid_grasp_approach_margin,
                rigid_grasp_owner=e.model.particle_count+e.payload_id if rigid_grasp_fallback else None)
            fallback_sha=hashlib.sha256(a.inertial_fallback.read_bytes()).hexdigest()
            del baseline
        if resume:
            runtime = resume['runtime']
            if runtime is not None:
                history = {key.removeprefix('history__'): torch.as_tensor(value, device=scene.device)
                           for key, value in runtime.items() if key.startswith('history__')}
                if (history.keys() != solver.history.keys() or any(
                        history[key].shape != value.shape or history[key].dtype != value.dtype
                        or not bool(torch.isfinite(history[key]).all()) for key, value in solver.history.items())):
                    raise ValueError('Saved block history does not match the requested solver')
                solver.history = history
                solver.steps = resume['report']['physical_substeps']
                solver.physical_time = float(runtime['physical_time'])
                solver.previous_dt = float(runtime['previous_dt'])
                for field in ('adaptive_requested_intervals', 'adaptive_accepted_substeps', 'adaptive_retries',
                              'adaptive_solver_attempts', 'adaptive_recovery_attempts'):
                    setattr(solver, field, resume['report'][field])
                solver.adaptive_recovery_counts = dict(resume['report']['adaptive_recovery_modes'])
                solver.adaptive_network_rounds = resume['report']['adaptive_response_rounds']
                solver.adaptive_min_accepted_dt = resume['report']['adaptive_min_accepted_dt_s']
                solver.adaptive_max_accepted_dt = resume['report']['adaptive_max_accepted_dt_s']
            else:
                if bool((scene.rest_x[scene.fixed_particle_ids]-solver.read(e.state_0).x[0,scene.fixed_particle_ids]).abs().max()>1e-8):
                    raise ValueError('Model-frame continuation admits unchanged static cloth clamps only')
                solver.history['pin_initialized'].fill_(True)
                solver.steps=resume['frames']*a.substeps
                if solver.adaptive_stepper is not None:
                    solver.physical_time=resume['frames']*e.frame_dt
    if (a.diagnose or a.diagnose_frame is not None) and network:
        from wp_vbd import rigid_contact_solver as algorithm, surface_joint_system as physics
        from wp_vbd.mimic_constraint import rows as mimic_rows
        choose_original=algorithm.choose;retract_original=physics.retract;merit_original=physics.merit
        path_original = physics.path_feasible
        probes=[]
        def inspected_choose(*args,**kwargs):
            diagnose = solver.steps == 0 if a.diagnose_frame is None else frame + 1 == a.diagnose_frame
            if not diagnose:
                return choose_original(*args,**kwargs)
            row={'search':len(probes),'solver_steps':solver.steps,'evaluations':[],'retractions':[],
                 'path_checks':[], 'motion_checks':[]}
            if len(probes)==1 or a.diagnose_frame is not None:
                from wp_vbd.data import State
                from wp_vbd import math3d as so3
                s,current,start,update,tx,tq,context,frozen=args[:8]
                with torch.enable_grad():
                    delta=torch.zeros_like(update,requires_grad=True)
                    trial=State(current.x+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),current.q),current.v,current.omega)
                    initial_merit = merit_original(s,trial,start,tx,tq,context,frozen).sum()
                    gradient,=torch.autograd.grad(initial_merit,delta)
                row['initial_merit'] = float(initial_merit.detach())
                assembled,metric,_=physics.system(s,current,start,tx,tq,context)
                row['merit_gradient_residual_max_error']=float((gradient*s.dof-assembled).abs().max())
                row['merit_gradient_dot_update']=float((gradient*update).sum())
                row['assembled_dot_update']=float((assembled*update).sum())
                from wp_vbd.protected_response import metric_action
                row['actual_direction_metric_curvature']=float((update*metric_action(metric,update)).sum())
            def inspected_merit(*arguments,**options):
                value=merit_original(*arguments,**options)
                n=e.model.particle_count
                evaluated=physics.joints.joint_rows(arguments[0],arguments[1],arguments[5])
                row['evaluations'].append({'robot':float(value[:,n:n+e.model.body_count].sum()),'soft':float(value[:,:n].sum()),
                                          'joint_energy':evaluated['energy'].tolist()})
                return value
            def inspected_retract(s,state):
                before=mimic_rows(s,state).value
                result,valid=retract_original(s,state)
                row['retractions'].append({'valid':valid.tolist(),'before_mimic':before.tolist(),'after_mimic':mimic_rows(s,result).value.tolist()})
                return result,valid
            def inspected_path(scene, start, trial):
                allowed = path_original(scene, start, trial)
                row['path_checks'].append(allowed.tolist())
                if len(scene.tets):
                    from wp_vbd.feasibility import tetrahedron_prefix_minimum

                    alpha = start.x.new_ones(len(start.x))
                    minimum = tetrahedron_prefix_minimum(scene, start.x, trial.x, alpha)
                    material = {'path_volume_margin': (minimum - scene.tet_floor).tolist()}
                    if getattr(scene, 'certify_float32_tet_path', False):
                        stored = trial.x.float().to(trial.x.dtype)
                        minimum = tetrahedron_prefix_minimum(scene, trial.x, stored, alpha)
                        material['native_round_trip_volume_margin'] = (minimum - scene.tet_floor).tolist()
                    row.setdefault('tet_path_checks', []).append(material)
                return allowed
            oracle = args[0].geometry_oracle
            motion_original = oracle.motion
            def inspected_motion(start, trial):
                allowed, travel = motion_original(start, trial)
                row['motion_checks'].append({'valid': allowed.tolist(), 'maximum_m': float(travel.max())})
                return allowed, travel
            physics.merit=inspected_merit;physics.retract=inspected_retract
            physics.path_feasible = inspected_path
            oracle.motion = inspected_motion
            try:
                state, selected, scale = choose_original(*args,**kwargs)
                row['maximum_accepted_scale'] = float(scale.max())
                return state, selected, scale
            finally:
                physics.merit=merit_original;physics.retract=retract_original
                physics.path_feasible = path_original
                oracle.motion = motion_original
                probes.append(row)
                (a.output/'line_search_diagnostic.json').write_text(json.dumps(probes,indent=2)+'\n')
        algorithm.choose=inspected_choose
    print(json.dumps({'event':'initialized','particle_count':e.model.particle_count, 'tet_count':e.model.tet_count,
                      'body_count':e.model.body_count,'joint_count':e.model.joint_count,
                      'mimic_count':int((e.model.joint_mimic_joint.numpy()>=0).sum()),
                      'sdf_shapes':int((e.model._shape_sdf_index.numpy()>=0).sum()),
                      'device':a.device,'physics_device':str(e.model.device),'dt':e.sim_dt,
                      'initialization_seconds':time.perf_counter()-begin}), flush=True)
    viewer = newton.viewer.ViewerGL(width=1600,height=900,vsync=False) if a.window else None
    if viewer:
        viewer.set_model(e.model); viewer.set_camera(wp.vec3(.65,-1.15,.80),-22.,140.)
    particle=[]; body=[]; times=[]; phases=[]; joint_positions=[];joint_targets=[];steps=0; frames=0; failure=None
    particle_velocities=[];body_velocities=[];input_targets=[];input_rates=[];input_efforts=[]
    static_sha=None
    if a.reference_record_substeps:
        from wp_vbd.mixed_contact_data import STATIC_FIELDS
        from wp_vbd.surface_joint_data import JOINT_FIELDS
        static={}
        for name in dict.fromkeys((*STATIC_FIELDS,*JOINT_FIELDS,'joint_mimic_coeffs','joint_target_mode')):
            value=getattr(e.model,name,None)
            if value is not None:static['source__'+name]=value.numpy().copy()
        for index,item in enumerate(e.model.shape_source):
            for name in ('vertices','indices','points'):
                value=getattr(item,name,None)
                if value is None:continue
                value=value.numpy() if hasattr(value,'numpy') else np.asarray(value)
                if not value.dtype.hasobject:static[f'source_geometry{index}__{name}']=value.copy()
        np.savez_compressed(a.output/'source_static.npz',**static)
        static_sha=hashlib.sha256((a.output/'source_static.npz').read_bytes()).hexdigest()
    native_audit={'enabled':a.reference_audit_substeps,'steps':0,'min_tet_volume_ratio':None,
                  'max_tet_volume_ratio':None,'nonpositive_tet_steps':0,'first_nonpositive_step':None,
                  'max_mimic_coordinate_error':0.}
    if a.reference_audit_substeps:
        if e.model.tet_count:
            tet_ids=wp.to_torch(e.model.tet_indices).long()
            rest=wp.to_torch(e.model.particle_q).double()[tet_ids]
            rest_determinant=torch.linalg.det(rest[:,1:]-rest[:,:1])
        followers=torch.where(wp.to_torch(e.model.joint_mimic_joint)>=0)[0]
        references=wp.to_torch(e.model.joint_mimic_joint)[followers].long()
        qstarts=wp.to_torch(e.model.joint_q_start).long()
        mimic_coefficients=wp.to_torch(e.model.joint_mimic_coeffs)[followers].double()
    q_readout=wp.empty_like(e.model.joint_q);qd_readout=wp.empty_like(e.model.joint_qd)
    force_peaks={'upward_friction_n':0.,'coulomb_capacity_n':0.,'coulomb_ratio':0.}
    max_contacts=resume['report']['max_contact_counts'].copy() if resume else {'rigid':0,'soft':0}
    nn_calls=resume['report']['nn_backbone_calls'] if resume else 0
    contact_readout_calls=0
    compression_refined_frames = 0
    previously_compressed = False
    compression_threshold = .7
    compression_maximum_dt = 1 / 300
    substep_trace=[]
    if a.trace_inertial_substeps:
        # Copy committed positions on the simulation stream and reduce the
        # diagnostic values in batches to avoid two host waits per interval.
        trace_positions=wp.to_torch(e.state_0.particle_q).new_empty((32,scene.metadata['particle_count'],3))
        trace_shape_scales=trace_positions.new_empty(32)

        def flush_inertial_trace(count):
            tetra=trace_positions[:count].double()[:,scene.tets]
            gradient=(tetra[:,:,1:]-tetra[:,:,:1]).transpose(-1,-2)@scene.tet_Dm
            values,indices=torch.linalg.det(gradient).min(-1)
            packets=torch.stack((values,indices.to(values),trace_shape_scales[:count].to(values)),dim=-1).tolist()
            for row,(value,index,scale) in zip(substep_trace[-count:],packets):
                row.update(minimum_tet_volume_ratio=value,minimum_tet_index=int(index),
                           material_momentum_shape_scale=scale if scale>=0. else None)
    if network:
        def count_nn(*unused):
            nonlocal nn_calls
            nn_calls+=1
        hook=network.learned_iteration_module.register_forward_hook(count_nn)
        if fallback is not None:fallback.protected_response.hierarchy.register_forward_hook(count_nn)
        contact_readout=getattr(network.direct_response,'contact_port_readout',None)
        if contact_readout is not None:
            def count_contact_readout(*unused):
                nonlocal contact_readout_calls
                contact_readout_calls+=1
            contact_readout.register_forward_hook(count_contact_readout)
    def accepted_time():
        return solver.physical_time if network and solver.adaptive_stepper is not None else steps * e.sim_dt

    def record():
        physical_time = accepted_time()
        newton.eval_ik(e.model,e.state_0,q_readout,qd_readout)
        fields = (
            (particle, e.state_0.particle_q), (body, e.state_0.body_q),
            (joint_positions, q_readout), (joint_targets, e.control.joint_target_q),
            (particle_velocities, e.state_0.particle_qd), (body_velocities, e.state_0.body_qd),
        )
        views = [wp.to_torch(array) for _, array in fields]
        packed = torch.cat([view.flatten() for view in views]).cpu().numpy()
        offset = 0
        for (target, _), view in zip(fields, views):
            count = view.numel()
            target.append(packed[offset:offset+count].reshape(view.shape))
            offset += count
        times.append(physical_time)

    def save_runtime_state(path):
        values={name:getattr(e.state_0,name).numpy().copy() for name in ('particle_q','particle_qd','body_q','body_qd')}
        values.update({'history__'+name:value.detach().cpu().numpy() for name,value in solver.history.items()})
        values.update(ik_joint_q=e.helper.ik_joint_q.numpy().copy(),joint_target_q=e.control.joint_target_q.numpy().copy(),
                      frame=frames,physical_time=getattr(solver,'physical_time',steps*e.sim_dt),
                      previous_dt=getattr(solver,'previous_dt',None) or e.sim_dt)
        np.savez_compressed(path,**values)
    if resume:
        tape=resume['tape'];frames=resume['frames'];steps=frames*a.substeps
        for target,key in ((particle,'particle_position'),(body,'body_pose'),(times,'physical_time'),
                           (particle_velocities,'particle_velocity'),(body_velocities,'body_velocity'),
                           (joint_positions,'joint_position'),(joint_targets,'joint_target')):
            target.extend(tape[key])
        phases.extend(tape['phase'][:frames])
    else:record()
    initial_particle=particle[0].copy(); initial_body=body[0].copy()
    run_start=time.perf_counter()
    from wp_vbd.frame_timing import FrameTiming
    timing=FrameTiming(inference_device,live=a.window,native_reference=a.reference)
    def write(status):
        out={'status':status,'mode':'offline_vbd_reference' if a.reference else 'shared_network_inference',
             'scene':'research.franka_vbd_'+a.soft_asset,'source_robot':'fr3_franka_hand.urdf',
             'official_unchanged_demo':False,'robot_dynamics':'single VBD baseline' if a.reference else 'shared neural/physical response',
             'contact_mode':a.contact_mode,'is_grasp_test':a.contact_mode=='full',
             'articulation_modes':a.articulation_modes if network else False,
             'residual_constraint_coarse':bool(network and network.config.get('residual_constraint_coarse',False)),
             'residual_elastic_coarse':a.residual_elastic_coarse,
             'tet_volume_floor':scene.tet_floor if scene is not None and len(scene.tets) else None,
             'tet_projection_preserves_free_object_center':bool(a.tet_volume_floor is not None),
             'tet_volume_path_limiter':a.tet_volume_path_limiter,
             'tet_volume_margin_recovery':a.tet_volume_margin_recovery,
             'jaw_overlap_onset_m':a.jaw_overlap_onset_m,
             'tet_volume_barrier_activation':network.residual_tet_volume_barrier if network else None,
             'tet_volume_barrier_at_floor':a.tet_volume_barrier_at_floor,
             'tet_expansion_activation':a.tet_expansion_activation,
             'tet_distortion_activation':network.residual_tet_distortion_activation if network else None,
             'compression_refinement':dict(volume_ratio_threshold=compression_threshold,
                 maximum_dt=compression_maximum_dt, refined_frames=compression_refined_frames)
                 if a.refine_compression else None,
             'mimic_metric_tangent':network.config.get('mimic_metric_tangent',False) if network else False,
             'contact_aware_warm_start':network.config.get('contact_aware_warm_start',False) if network else False,
             'terminal_velocity_enabled':network.terminal_velocity is not None if network else False,
             'native_mimic_roundoff_repair':a.native_mimic_roundoff_repair if network else False,
             'surface_tangent_history':bool(scene.metadata.get('surface_tangent_memory',False)) if network else False,
             'surface_tangent_gpu_search':a.surface_tangent_gpu_search,
             'native_roundoff_projection_count':getattr(solver,'native_roundoff_projection_count',0),
             'maximum_native_position_correction_m':getattr(solver,'maximum_native_position_correction',0.),
             'resident_state':solver.resident_state.report() if network and solver.resident_state else None,
             'resident_static_structure':bool(network and network.config.get('resident_static_structure', False)),
             'separate_coarse_step':a.separate_coarse_step,
             'material_motion_modes':a.material_motion_modes,
             'solver_parameters':{'soft_tangent_support_scale':a.tangent_support_scale,
                  'rigid_tangent_support_scale':a.rigid_tangent_support_scale,
                  'persistent_rigid_friction':bool(network and network.config.get('persistent_rigid_friction')),
                  'residual_fixed_friction_potential':bool(network and network.config.get('residual_fixed_friction_potential')),
                  'contact_tangent_seed_scale':a.contact_seed_scale if a.learned_contact_memory else 0.,
                  'automatic_rejected_step_recovery':bool(network and solver.adaptive_stepper is not None),
                  'adaptive_max_dt_s':e.sim_dt if network and solver.adaptive_stepper is not None else None,
                  'adaptive_min_dt_s':solver.adaptive_stepper.config.minimum_dt if network and solver.adaptive_stepper is not None else None,
                  'adaptive_max_substeps_per_requested_interval':solver.adaptive_stepper.config.maximum_substeps if network and solver.adaptive_stepper is not None else None,
                  'evaluate_all_line_search_rays':a.exhaustive_line_search,
                  'force_aware_material_anticipation':a.force_aware_anticipation,
                  'model_unroll':network.config.get('unroll') if network else None,
                  'offline_reference_iterations':a.reference_iterations if a.reference else None,
                  'offline_reference_mimic_relaxation':a.reference_mimic_relaxation if a.reference else None,
                  'offline_reference_mimic_schedule':('final_iteration' if a.reference_mimic_final_only else 'every_iteration') if a.reference else None,
                  'reference_numerical_adaptation':'explicit_native_mimic_projection_policy' if reference_adaptation else None,
                  'offline_reference_buffers':{'rigid_per_body':a.reference_rigid_buffer,
                      'soft_per_body':a.reference_body_particle_buffer} if a.reference else None},
             'contact_force_peaks':force_peaks,
             'neural_graph_replay':attention_replay_report(network) if network else None,
             'backbone_graph_replay':backbone_replay.report() if backbone_replay else None,
             'controller_graph_replay':a.controller_graph,
             'fixed_drive_target_cache_hits':getattr(e.helper, 'fixed_drive_target_cache', {}).get('hits', 0),
             'short_drive_target':({key:value for key,value in e.helper.short_drive_target.items() if key != 'backup'}
                                    if hasattr(e.helper, 'short_drive_target') else None),
             'articulated_pose_graphs_captured':len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_replay', {})),
             'articulated_pose_cpu_kernel':a.articulated_pose_cpu_kernel,
             'articulated_pose_traces':len((getattr(scene, '_direct_drive_tree', None) or {}).get('pose_trace', {})),
             'collision_graphs_captured':(sum(bool(oracle.collision_graph) for oracle in
                                               (solver.oracle, *getattr(solver, 'compact_oracles', ())))
                                           if a.collision_graphs else 0),
             'neural_precision':precision.report() if precision else None,
             'neural_device_bridge':neural_bridge.report() if neural_bridge else None,
             'kinematic_cache':getattr(network,'last_kinematics_cache',None) if network else None,
             'fast_inference_assembly':network.config['fast_inference_assembly'] if network else False,
             'compiled_contact_rows':network.config['compiled_contact_rows'] if network else False,
             'compiled_kinematics':network.config['compiled_kinematics'] if network else False,
             'compact_numerical_diagnostics':a.compact_diagnostics,
             'compact_surface_terminal_rows':a.compact_terminal_rows,
             'checkpoint':str(a.checkpoint) if network else None,'checkpoint_sha256':checkpoint_sha,'checkpoint_step':checkpoint_step,
             'model_architecture':network.architecture_id if network else None,
             'analytic_predictor_rounds':(0 if not network or network.config.get('direct_inertial_prediction')
                                          else network.config.get('analytic_predictor_rounds',0)),
             'analytic_elastic_postsolve':bool(network.config.get('analytic_elastic_postsolve',False)) if network else False,
             'inertial_support_angular_balance':bool(network.config.get('inertial_support_angular_balance',False)) if network else False,
             'inertial_port_all_phases':a.inertial_port_all_phases,
             'contact_impulse_force_features_sha256':scene.metadata.get('contact_impulse_force_features_sha256') if scene is not None else None,
             'contact_impulse_force_scope':a.contact_impulse_force_scope if a.contact_impulse_force_features else None,
             'material_momentum_checkpoint_sha256':scene.metadata.get('material_momentum_checkpoint_sha256') if scene is not None else None,
             'rigid_support_checkpoint_sha256':scene.metadata.get('rigid_support_checkpoint_sha256') if scene is not None else None,
             'project_rigid_grasp_friction':a.project_rigid_grasp_friction,
             'project_rigid_grasp_normal':a.project_rigid_grasp_normal,
             'project_rigid_grasp_terminal_normal':a.project_rigid_grasp_terminal_normal,
             'rigid_grasp_normal_sweeps':a.rigid_grasp_normal_sweeps,
             'project_rigid_grasp_spin':a.project_rigid_grasp_spin,
             'reactive_rigid_prismatic_drives':a.reactive_rigid_prismatic_drives,
             'reactive_soft_prismatic_drives':a.reactive_soft_prismatic_drives,
             'coupled_rigid_grasp_load':a.coupled_rigid_grasp_load,
             'explicit_prismatic_reaction':a.explicit_prismatic_reaction,
             'balance_passive_rigid_momentum':a.balance_passive_rigid_momentum,
             'passive_rigid_flat_patch':a.passive_rigid_flat_patch,
             'bound_free_rigid_momentum':a.bound_free_rigid_momentum,
             'bound_unilateral_grasp_momentum':a.bound_unilateral_grasp_momentum,
             'bound_rigid_shell_rebound':a.bound_rigid_shell_rebound,
             'rigid_cloth_principal_stretch_limit':a.rigid_cloth_principal_stretch_limit,
             'rigid_cloth_principal_minimum_stretch':a.rigid_cloth_principal_minimum_stretch,
             'rigid_cloth_principal_stretch_sweeps':a.rigid_cloth_principal_stretch_sweeps,
             'bound_pinned_shell_energy':a.bound_pinned_shell_energy,
             'dissipate_pinned_shell_contact':a.dissipate_pinned_shell_contact,
             'pinned_shell_terminal_contact':a.pinned_shell_terminal_contact,
             'fused_box_sheet_witnesses':a.fused_box_sheet_witnesses,
             'surface_witness_cpu_kernel':a.surface_witness_cpu_kernel,
             'subdivide_pinned_shell_impact':a.subdivide_pinned_shell_impact,
             'finer_rigid_payload_approach_m':a.finer_rigid_payload_approach_m,
             'project_box_sheet_rates':a.project_box_sheet_rates,
             'predict_box_sheet_normal_contact':a.predict_box_sheet_normal_contact,
             'project_box_sheet_friction':a.project_box_sheet_friction,
             'bound_supported_box_transport':a.bound_supported_box_transport,
             'limit_box_contact_transport_strain':a.limit_box_contact_transport_strain,
             'reproject_box_contact_transport_strain':a.reproject_box_contact_transport_strain,
             'limit_expanding_shell_payload_gap':a.limit_expanding_shell_payload_gap,
             'consistent_shell_payload_transport':a.consistent_shell_payload_transport,
             'shell_payload_transport_stretch_limit':a.shell_payload_transport_stretch_limit,
             'distribute_shell_payload_transport':a.distribute_shell_payload_transport,
             'shell_payload_transport_rings':a.shell_payload_transport_rings,
             'shell_payload_support_sha256':(None if a.shell_payload_support_checkpoint is None else
                                             hashlib.sha256(a.shell_payload_support_checkpoint.read_bytes()).hexdigest()),
             'shell_payload_support_attempts':(0 if scene is None else
                                               scene.metadata.get('shell_payload_support_attempts', 0)),
             'supported_box_transport_corrections':(scene.metadata.get('supported_box_transport_corrections', 0)
                                                    if scene is not None else 0),
             'couple_box_sheet_contact':a.couple_box_sheet_contact,
             'separate_box_from_pinned_shell':a.separate_box_from_pinned_shell,
             'damp_pinned_shell_material':a.damp_pinned_shell_material,
             'damp_pinned_shell_terminal_rates':a.damp_pinned_shell_terminal_rates,
             'material_momentum_bilateral_support':a.material_momentum_bilateral_support,
             'material_static_friction':a.material_static_friction,
             'settled_grasp_friction':a.settled_grasp_friction,
             'settled_grasp_bulk_friction':a.settled_grasp_bulk_friction,
             'settled_grasp_terminal_rate':a.settled_grasp_terminal_rate,
             'zero_unloaded_drive_bias':a.zero_unloaded_drive_bias,
             'project_material_jaw_normal':a.project_material_jaw_normal,
             'material_jaw_normal_sweeps':a.material_jaw_normal_sweeps,
             'project_material_jaw_spin':a.project_material_jaw_spin,
             'material_strain_checkpoint_sha256':scene.metadata.get('material_strain_checkpoint_sha256') if scene is not None else None,
             'material_readout_dt':scene.metadata.get('material_readout_dt') if scene is not None else None,
             'material_readout_native_contacts':scene.metadata.get('material_readout_native_contacts') if scene is not None else None,
             'omit_analytic_strain_seed':a.omit_analytic_strain_seed,
             'learned_material_support':a.learned_material_support,
             'learned_volume_floor':a.learned_volume_floor,
             'learned_overlap_limit_m':a.learned_overlap_limit_m,
             'material_floor_overlap_limit_m':a.material_floor_overlap_limit_m,
             'coupled_surface_overlap_repair':a.coupled_surface_overlap_repair,
             'repair_articulated_contact':a.repair_articulated_contact,
             'fractional_material_readout':a.fractional_material_readout,
             'closed_form_tangent_support':a.closed_form_tangent_support,
             'device':inference_device,'physics_device':str(e.model.device),'physical_dt':e.sim_dt,'frame_dt':e.frame_dt,
             'inference_deterministic_algorithms':(network.config.get('inference_deterministic_algorithms') if network else None),
             'learning_enabled':not a.disable_learning,'requested_single_step_dt':a.request_dt,
             'recording_stride_substeps':1 if a.reference_record_substeps else e.sim_substeps,
             'source_static_sha256':static_sha,'native_substep_audit':native_audit if a.reference else None,
             'solver_configuration':configuration,'execution_policy':a.execution_policy,
             'initial_command_time':a.start_time,'independent_undeformed_soft_initialization':True,
             'teacher_release':None if a.release_after is None else {'start_time_s':a.release_after,'duration_s':a.release_duration,
                 'opening':'smoothstep from authored closed to open drive target'},
             'model_recording_continuation':resume['provenance'] if resume else None,
             'requested_window_completed':frames==a.frames,
             'full_authored_timeline_recorded':frames==a.frames and a.start_time==0 and accepted_time()>=(6.4 if a.soft_asset=='rigid_cloth' else 4.)-1e-9,
             'payload_position':body[-1][e.payload_id,:3].tolist() if a.soft_asset=='rigid_cloth' and body else None,
             'detection_motion_budget':a.motion_budget if network else None,
             'compact_collision_queries':sum(oracle.queries for oracle in getattr(solver,'compact_oracles',())),
             'compact_motion_budget':max(a.compact_motion_budget, default=None),
             'compact_collision_envelopes':[{'motion_budget_m':oracle.motion_budget,'queries':oracle.queries}
                                            for oracle in getattr(solver,'compact_oracles',())],
             'frames_completed':frames,'frames_requested':a.frames,
             'physical_substeps':solver.steps if network and solver.adaptive_stepper is not None else steps,
             'physical_seconds':accepted_time(),
             'adaptive_requested_intervals':getattr(solver,'adaptive_requested_intervals',0) if network else 0,
             'adaptive_accepted_substeps':getattr(solver,'adaptive_accepted_substeps',0) if network else 0,
             'adaptive_retries':getattr(solver,'adaptive_retries',0) if network else 0,
             'adaptive_recovery_modes':getattr(solver,'adaptive_recovery_counts',{}) if network else {},
             'adaptive_solver_attempts':getattr(solver,'adaptive_solver_attempts',0) if network else 0,
             'adaptive_recovery_attempts':getattr(solver,'adaptive_recovery_attempts',0) if network else 0,
             'adaptive_response_rounds':getattr(solver,'adaptive_network_rounds',0) if network else 0,
             'adaptive_min_accepted_dt_s':getattr(solver,'adaptive_min_accepted_dt',None) if network else None,
             'adaptive_max_accepted_dt_s':getattr(solver,'adaptive_max_accepted_dt',None) if network else None,
             'adaptive_counter_scope':'Committed requested intervals; failed-interval work is in last_diagnostic.adaptive.attempts. nn_backbone_calls and wall_seconds include all work.',
             'particle_count':e.model.particle_count,'tet_count':e.model.tet_count,'body_count':e.model.body_count,'joint_count':e.model.joint_count,
             'ideal_mimic_count':int((e.model.joint_mimic_joint.numpy()>=0).sum()),
             'forbidden_solver_calls':calls,'teacher_trajectory_reads':0,'new_optimizer_updates':0,
             'reference_vbd_steps':steps if a.reference else 0,
             'adapted_mimic_projection_calls':reference_adaptation.calls if reference_adaptation else 0,
             'adapted_mimic_projection_opportunities':reference_adaptation.opportunities if reference_adaptation else 0,
             'initial_joint_positions':e.model.joint_q.numpy().tolist(),
             'physical_parameters':{'tet_material':e.model.tet_materials.numpy()[0].tolist() if e.model.tet_count else None,
                  'block_size_m':(a.block_size_m or DEFAULT_BLOCK_SIZE) if a.soft_asset=='block' else None,
                  'cloth_triangle_material':e.model.tri_materials.numpy()[0].tolist() if a.soft_asset=='rigid_cloth' else None,
                  'payload_body_id':getattr(e,'payload_id',None),
                  'arm_drive_ke':a.arm_drive_ke,'soft_contact_ke':e.model.soft_contact_ke,'soft_contact_kd':e.model.soft_contact_kd,
                  'joint_linear_ke':a.joint_linear_ke,'joint_angular_ke':a.joint_angular_ke,
                  'grasp_x':a.grasp_x,'grasp_yaw':a.grasp_yaw,'grasp_height':a.grasp_height,'grip_open':a.grip_open,'grip_closed':a.grip_closed,
                  'friction_override':a.friction,
                  'soft_contact_mu':e.model.soft_contact_mu,'shape_friction':e.model.shape_material_mu.numpy().tolist()},
             'implementation_sha256':implementation,'newton_source':newton_provenance,
             'max_contact_counts':max_contacts,'nn_backbone_calls':nn_calls,
             'contact_readout_calls':contact_readout_calls,'failure':failure,
             'wall_seconds':time.perf_counter()-run_start+(resume['report']['wall_seconds'] if resume else 0.),'gpu_budget':budget.report(),
             'frame_timing':timing.report(),
             'scope':'New dynamic grasp test; original URDF/inertia/collision geometry, native per-configuration mesh force filtering, low-resolution elastic block or original duck. IK produces drive targets only. No trained-demo or realtime claim.'}
        if network and solver.last_diagnostic:
            out['last_diagnostic']={k:v for k,v in solver.last_diagnostic.items() if k not in ('iterations','rejected_physical_step','contact_repair_supervision')}
            out['articulation_coarse']=getattr(scene,'articulation_coarse_diagnostic',None)
            cache=getattr(scene,'_response_index_workspace',None)
            if cache is not None:out['response_index_cache']=cache.report()
        if fallback is not None:
            from wp_vbd.inertial_fallback import CONTACT_OVERLAP_FRACTION, CONTACT_RETRY_INTERVAL, SETTLED_TRAVEL_FRACTION
            out['inertial_fallback']={'checkpoint':str(a.inertial_fallback),'checkpoint_sha256':fallback_sha,
                                     'history_policy':'preserve_within_branch_reset_on_transition',
                                     'volume_interval':solver.inertial_fallback.volume_interval,
                                     'reentry_volume_interval':solver.inertial_fallback.reentry_interval,
                                     'rigid_grasp_contact_owner':solver.inertial_fallback.rigid_grasp_owner,
                                     'maximum_analytic_dt_s':solver.inertial_fallback.maximum_analytic_dt,
                                     'rigid_grasp_approach_margin_m':a.inertial_rigid_grasp_approach_margin if rigid_grasp_fallback else None,
                                     'contact_lookahead_m':solver.inertial_fallback.approach_fraction*a.motion_budget,
                                     'steady_contact_admission':solver.inertial_fallback.steady_contact,
                                     'steady_contact_only':solver.inertial_fallback.contact_only,
                                     'steady_contact_velocity_gate':('relative' if a.inertial_relative_contact_gate else 'rigid_point'),
                                     'steady_contact_analytic_refresh_steps':a.inertial_contact_refresh_steps,
                                     'steady_contact_grasp_drift_limit_m':a.inertial_grasp_drift_limit,
                                     'steady_contact_minimum_tet_volume_ratio':a.inertial_contact_volume_floor,
                                     'steady_contact_minimum_lift_m':a.inertial_contact_minimum_lift,
                                     'steady_contact_retention':('per_body_compression' if a.inertial_contact_load_guard
                                                                 else 'contact_row_count'),
                                     'additional_contact_overlap_fraction':CONTACT_OVERLAP_FRACTION,
                                     'settled_contact_travel_fraction':SETTLED_TRAVEL_FRACTION,
                                     'steady_contact_retry_intervals':(CONTACT_RETRY_INTERVAL
                                         if solver.inertial_fallback.steady_contact else None),
                                     'steady_failed_checks':dict(solver.inertial_fallback.steady_failed_checks),
                                     'steady_contact_rejections':dict(solver.inertial_fallback.contact_rejections),
                                     'attempts':dict(solver.inertial_fallback.counts),
                                     'committed_substeps':dict(solver.inertial_fallback.committed),
                                     'committed_physical_seconds':dict(solver.inertial_fallback.committed_seconds)}
        if particle:
            out['soft_center_lift_m']=float((particle[-1]-initial_particle).mean(0)[2])
            out['body_origin_max_motion_m']=float(np.linalg.norm(body[-1][:,:3]-initial_body[:,:3],axis=-1).max())
            tet=e.model.tet_indices.numpy() if e.model.tet_count else np.empty((0,4),dtype=np.int32)
            if len(tet):
                def determinants(position):
                    points=position[tet]
                    return np.linalg.det((points[:,1:]-points[:,:1]).astype(np.float64))
                jacobian=determinants(particle[-1])/determinants(initial_particle)
                out['final_tet_volume_ratio_min']=float(jacobian.min())
                out['final_tet_volume_ratio_max']=float(jacobian.max())
            from wp_vbd.franka_vbd_scene import command
            tool=body[-1][e.helper.endeffector_id].astype(np.float64)
            q=tool[3:]/np.linalg.norm(tool[3:]);offset=np.array([0.,0.,.22])
            point=tool[:3]+offset+2*np.cross(q[:3],np.cross(q[:3],offset)+q[3]*offset)
            target_z,_,_=command(a.start_time+max(0,frames-1)*e.frame_dt,grasp_height=a.grasp_height)
            target=np.array([a.grasp_x,-.5,target_z])
            if a.soft_asset=='rigid_cloth':
                from wp_vbd.franka_rigid_cloth_scene import command as place_command
                target,_,_=place_command(a.start_time+max(0,frames-1)*e.frame_dt,
                                         grasp_height=a.grasp_height,grip_open=a.grip_open,grip_closed=a.grip_closed,place_height=a.place_height)
                payload=np.asarray(body)[:,e.payload_id,:3]
                out['payload_initial_position']=payload[0].tolist()
                out['payload_position']=payload[-1].tolist()
                out['payload_max_lift_m']=float(payload[:,2].max()-payload[0,2])
                out['payload_lateral_travel_m']=float(payload[-1,0]-payload[0,0])
                out['physical_parameters']['grasp_x']=-.12
                out['physical_parameters']['cloth_clamps']='four boundary edges'
                out['physical_parameters']['cloth_height_m']=.235
                out['physical_parameters']['place_x_m']=.14
                out['physical_parameters']['place_height_m']=a.place_height
                out['physical_parameters']['payload_size_m']=list(e.payload_size)
                out['physical_parameters']['payload_density_kg_m3']=e.payload_density
                out['physical_parameters']['cloth_material']=e.cloth_material
                out['physical_parameters']['payload_mass_kg']=float(e.model.body_mass.numpy()[e.payload_id])
                out['scope']='Authored FR3/free rigid/cloth scene. Shared network and physical response on the selected device; IK controls robot drives only. No payload attachment or teacher trajectory.'
            out.update(actual_tool_position=point.tolist(),commanded_tool_position=target.tolist(),
                       tool_position_error_m=float(np.linalg.norm(point-target)))
        from wp_vbd.shared_material_correction import statistics as material_statistics
        out['material_correction']=material_statistics(network)
        temporary=report_path.with_suffix('.tmp')
        from wp_vbd.diagnostic_io import to_plain
        temporary.write_text(json.dumps(to_plain(out),indent=2,default=str)+'\n')
        temporary.replace(report_path)
    write('RUNNING')
    profiler=None
    if a.profile:
        from wp_vbd.execution_profile import ExecutionProfile
        profiler=ExecutionProfile(network.protected_response if network else None,a.device,a.output/'operator_profile.json')
        profiler.start()
    if a.refine_compression:
        from wp_vbd.inertial_fallback import volume_ratio
    try:
        with torch.no_grad():
            for frame in range(frames,a.frames):
                frame_start=timing.begin()
                phase=controller(e,a.start_time+frame*e.frame_dt+(.5*e.frame_dt if a.request_dt else 0.),wp)
                if a.release_after is not None and a.start_time+frame*e.frame_dt>=a.release_after:
                    now=a.start_time+frame*e.frame_dt
                    blend=float(np.clip((now-a.release_after)/a.release_duration,0.,1.))
                    blend=blend*blend*(3.-2.*blend)
                    target=float(a.grip_closed+(a.grip_open-a.grip_closed)*blend)
                    wp.to_torch(e.control.joint_target_q)[-2:]=target
                    if now>=a.release_after:phase='unload' if blend<1 else 'recovery'
                if not a.reference_record_substeps:phases.append(phase)
                substeps = e.sim_substeps
                dt = e.sim_dt
                if a.refine_compression:
                    compressed = bool((volume_ratio(scene, solver.read(e.state_0)) < compression_threshold).any())
                    if compressed or previously_compressed:
                        substeps = max(substeps, math.ceil((e.frame_dt - 1e-12) / compression_maximum_dt))
                        dt = e.frame_dt / substeps
                        compression_refined_frames += int(substeps > e.sim_substeps)
                    previously_compressed = compressed
                for sub in range(substeps):
                    e.state_0.clear_forces(); e.state_1.clear_forces()
                    if a.reference_record_substeps:
                        input_targets.append(e.control.joint_target_q.numpy().copy())
                        input_rates.append(e.control.joint_target_qd.numpy().copy())
                        input_efforts.append(e.control.joint_f.numpy().copy())
                    if a.reference:
                        pipeline.collide(e.state_0,contacts)
                        solver.step(e.state_0,e.state_1,e.control,contacts,e.sim_dt)
                        for name in ('particle_q','particle_qd','body_q','body_qd'):
                            if not bool(torch.isfinite(wp.to_torch(getattr(e.state_1,name))).all()):
                                raise FloatingPointError(f'Offline VBD baseline produced nonfinite {name} at substep {steps}')
                    else:
                        with profiler.measure('wp.solver_step') if profiler else nullcontext():
                            solver.step(e.state_0,e.state_1,e.control,None,dt)
                        precision.verify_physical_boundary()
                        c=scene.candidates
                        d=solver.last_diagnostic
                        if a.trace_inertial_substeps:
                            index=len(substep_trace)%len(trace_positions)
                            trace_positions[index].copy_(wp.to_torch(e.state_1.particle_q)[:trace_positions.shape[1]])
                            shape_scale=d.get('material_momentum_shape_scale')
                            if shape_scale is None:trace_shape_scales[index].fill_(-1.)
                            else:trace_shape_scales[index].copy_(shape_scale)
                            predictor_rounds=d.get('analytic_predictor_rounds_executed')
                            substep_trace.append(dict(frame=frame+1,substep=sub+1,physical_time_s=solver.physical_time,
                                phase=phase,route=d.get('inertial_route','inertial' if predictor_rounds==0 else 'analytic'),
                                reason=d.get('inertial_route_reason'),analytic_predictor_rounds=predictor_rounds,
                                material_momentum_readout=d.get('material_momentum_readout_applied',False),
                                analytic_strain_seed_omitted=d.get('analytic_strain_seed_omitted',False),
                                legacy_material_support_omitted=d.get('legacy_material_support_omitted',False),
                                accepted_physical_substeps=d['adaptive']['substeps']))
                            if index+1==len(trace_positions):
                                flush_inertial_trace(len(trace_positions))
                        if 'dynamic_soft_tangent_force_world' in d:
                            force_peaks['upward_friction_n']=max(force_peaks['upward_friction_n'],d['dynamic_soft_tangent_force_world'][0][2])
                            force_peaks['coulomb_capacity_n']=max(force_peaks['coulomb_capacity_n'],d['dynamic_soft_coulomb_capacity_sum'][0])
                            force_peaks['coulomb_ratio']=max(force_peaks['coulomb_ratio'],d['maximum_dynamic_soft_coulomb_ratio'])
                        max_contacts['rigid']=max(max_contacts['rigid'],c.rigid_count)
                        max_contacts['soft']=max(max_contacts['soft'],len(c.soft.shape))
                    e.state_0,e.state_1=e.state_1,e.state_0; steps+=1
                    if a.reference_record_substeps:phases.append(phase);record()
                    if a.reference_audit_substeps:
                        native_audit['steps']+=1
                        if e.model.tet_count:
                            position=wp.to_torch(e.state_0.particle_q).double()[tet_ids]
                            ratio=torch.linalg.det(position[:,1:]-position[:,:1])/rest_determinant
                            lower=float(ratio.min());upper=float(ratio.max())
                            native_audit['min_tet_volume_ratio']=lower if native_audit['min_tet_volume_ratio'] is None else min(lower,native_audit['min_tet_volume_ratio'])
                            native_audit['max_tet_volume_ratio']=upper if native_audit['max_tet_volume_ratio'] is None else max(upper,native_audit['max_tet_volume_ratio'])
                            if lower<=0:
                                native_audit['nonpositive_tet_steps']+=1
                                if native_audit['first_nonpositive_step'] is None:native_audit['first_nonpositive_step']=steps
                        if len(followers):
                            if not a.reference_record_substeps:newton.eval_ik(e.model,e.state_0,q_readout,qd_readout)
                            qvalue=wp.to_torch(q_readout).double()
                            error=qvalue[qstarts[followers]]-mimic_coefficients[:,0]-mimic_coefficients[:,1]*qvalue[qstarts[references]]
                            native_audit['max_mimic_coordinate_error']=max(native_audit['max_mimic_coordinate_error'],float(error.abs().max()))
                frames+=1
                if not a.reference_record_substeps:record()
                if viewer:
                    viewer.begin_frame(accepted_time());viewer.log_state(e.state_0);viewer.end_frame()
                timing.complete(frame_start)
                if frames in capture_frames:
                    save_runtime_state(a.output/f'runtime_state_{frames:06d}.npz')
                budget.observe()
                write('RUNNING')
                if viewer and not viewer.is_running():break
                if frames%10==0 or frames==1:
                    write('RUNNING');print(json.dumps({'event':'progress','frames':frames,'physical_seconds':accepted_time(),
                                                     'phase':phase,
                                                     'adaptive_substeps':getattr(solver,'steps',steps) if network and solver.adaptive_stepper is not None else steps,
                                                     'adaptive_retries':getattr(solver,'adaptive_retries',0) if network and solver.adaptive_stepper is not None else 0,
                                                     'wall_seconds':time.perf_counter()-run_start}),flush=True)
            if network and network.config.get('resident_static_structure', False):
                solver.validate_static_source(force=True)
    except Exception:
        failure=traceback.format_exc(); print(failure,flush=True)
        if scene is not None and hasattr(scene,'candidates'):
            max_contacts['rigid']=max(max_contacts['rigid'],scene.candidates.rigid_count)
            max_contacts['soft']=max(max_contacts['soft'],len(scene.candidates.soft.shape))
        if accepted_time()>times[-1]+1e-12: record()
    finally:
        if profiler:profiler.finish()
        budget.observe(force=True)
        if viewer:viewer.close()
        if a.trace_inertial_substeps:
            pending=len(substep_trace)%len(trace_positions)
            if pending:
                flush_inertial_trace(pending)
            (a.output/'inertial_substeps.json').write_text(json.dumps(substep_trace,indent=2)+'\n')
        np.savez_compressed(a.output/'trajectory.npz',particle_position=np.asarray(particle),body_pose=np.asarray(body),
                            physical_time=np.asarray(times),phase=np.asarray(phases),faces=e.model.tri_indices.numpy(),
                            joint_position=np.asarray(joint_positions),joint_target=np.asarray(joint_targets),
                            particle_velocity=np.asarray(particle_velocities),body_velocity=np.asarray(body_velocities),
                            input_joint_target_raw=np.asarray(input_targets),input_joint_rate_raw=np.asarray(input_rates),
                            input_joint_effort_raw=np.asarray(input_efforts),
                            tets=e.model.tet_indices.numpy() if e.model.tet_count else np.empty((0,4),dtype=np.int32),particle_rest=initial_particle)
        if network:
            save_runtime_state(a.output/'final_runtime_state.npz')
        write('FAILED' if failure else 'COMPLETE' if frames==a.frames else 'INTERRUPTED')
        if precision:precision.close()
        if reference_adaptation:reference_adaptation.restore()
        print(report_path,flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()

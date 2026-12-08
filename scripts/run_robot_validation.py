"""Repeat a robot scene with its recorded checkpoint and physical-policy recipe."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from wp_vbd.inference_policy import CLI_POLICIES,resolve_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=('franka', 'w1', 'cloth','piper','w1_dual','franka_rigid_cloth'), required=True)
    parser.add_argument('--recipe',type=Path,default=ROOT/'configs/robot_validation_panel_flow.json')
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--execution-policy',choices=CLI_POLICIES,
                        help='Override the execution policy selected by the recipe')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--asset', type=Path, help='W1 URDF or asset directory')
    parser.add_argument('--frames', type=int, help='Shorten or extend the recording; omit for the full validated task')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--window',action='store_true',help='Display the live inference window')
    parser.add_argument('--state-residency',choices=('native','compatible','fp64'),default=None,
                        help='Explicit owned-state experiment; default comes from recipe or native round trips')
    parser.add_argument('--shared-material-correction',action=argparse.BooleanOptionalAction,default=None,
                        help='Override trained v31 material head only, for Franka/cloth/W1 ablation')
    parser.add_argument('--omit-final-material-correction',action='store_true',help='Ablation: retain analytic predictors but omit the final material correction')
    parser.add_argument('--analytic-predictor-rounds',type=int,choices=(0,1,2,3),help='Explicit prefix-budget ablation for Franka/cloth/W1')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without loading the model or running physics')
    args = parser.parse_args()
    if args.asset and args.scene not in ('w1','w1_dual','piper'):
        parser.error('--asset applies to W1 and Piper scenes only')
    if args.frames is not None and args.frames < 1:
        parser.error('--frames must be positive')
    if args.omit_final_material_correction and args.shared_material_correction is not None:
        parser.error('Omission and learned/analytic material overrides are mutually exclusive')
    if (args.shared_material_correction is not None or args.omit_final_material_correction) and args.scene not in ('franka','cloth','w1'):
        parser.error('Shared material ablation currently applies to Franka/cloth/W1')
    if args.analytic_predictor_rounds is not None and args.scene not in ('franka','cloth','w1'):
        parser.error('Prefix-budget ablation currently applies to Franka/cloth/W1')
    recipe = json.loads(args.recipe.expanduser().resolve().read_text())
    args.execution_policy=resolve_policy(args.execution_policy or recipe.get('execution_policy','auto'),
                                         scene=args.scene,device=args.device)
    if args.scene not in recipe['scenes']:
        parser.error('The selected recipe has no scene named '+args.scene)
    scene = recipe['scenes'][args.scene]
    checkpoint = ROOT / recipe['checkpoint']
    newton_root = Path(os.environ.get('WP_VBD_NEWTON_ROOT',str(ROOT / recipe['newton_root']))).expanduser().resolve()
    output = (args.output or ROOT / 'outputs/robot_validation' /
              f'{args.scene}_{datetime.datetime.now():%Y%m%d_%H%M%S_%f}').expanduser().resolve()
    command = [sys.executable, '-u', scene['runner'], '--checkpoint', str(checkpoint),
               '--output', str(output), '--device', args.device, *scene['arguments']]
    if args.frames is not None:
        command[command.index('--frames') + 1] = str(args.frames)
    if args.asset:
        command += ['--asset', str(args.asset.expanduser().resolve())]
    command += ['--execution-policy',args.execution_policy]
    if args.shared_material_correction is not None:
        command.append('--shared-material-correction' if args.shared_material_correction else '--no-shared-material-correction')
    if args.window:command.append('--window')
    if args.omit_final_material_correction:command.append('--omit-final-material-correction')
    if args.analytic_predictor_rounds is not None:command+=['--analytic-predictor-rounds',str(args.analytic_predictor_rounds)]
    render_command = [sys.executable, scene['renderer'], '--recording', str(output),
                      '--output', str(output / 'model.mp4')]
    env = dict(os.environ, WP_VBD_NEWTON_ROOT=str(newton_root))
    env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / '.local/p0/torchinductor'))
    residency=args.state_residency or recipe.get('state_residency','native')
    env['WP_VBD_STATE_RESIDENCY']={'native':'native','compatible':'native_compatible_quantization',
                                   'fp64':'resident_fp64'}[residency]
    if args.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    print('Output:', output, flush=True)
    print('Recipe:',args.recipe.expanduser().resolve(),flush=True)
    print('WP_VBD_NEWTON_ROOT=' + shlex.quote(str(newton_root)), flush=True)
    print('WP_VBD_STATE_RESIDENCY='+shlex.quote(env['WP_VBD_STATE_RESIDENCY']),flush=True)
    print('TORCHINDUCTOR_CACHE_DIR='+shlex.quote(env['TORCHINDUCTOR_CACHE_DIR']),flush=True)
    print(shlex.join(command), flush=True)
    if args.render:
        print(shlex.join(render_command), flush=True)
    if args.dry_run:
        return
    if not checkpoint.is_file():
        raise RuntimeError('Restore the published checkpoint first: python scripts/fetch_model_snapshot.py')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != recipe['checkpoint_sha256']:
        raise ValueError('Checkpoint bytes do not match the selected validation recipe')
    expected_dynamics = recipe.get('checkpoint_dynamics')
    if expected_dynamics is not None:
        if expected_dynamics not in ('analytic_seed', 'inertial'):
            raise ValueError('Unknown checkpoint dynamics in validation recipe')
        import torch
        stored = torch.load(checkpoint, weights_only=True, mmap=True, map_location='meta')
        config = stored['model_config'] if 'model_config' in stored else stored['config']['model']
        actual_dynamics = 'inertial' if config.get('direct_inertial_prediction', False) else 'analytic_seed'
        if actual_dynamics != expected_dynamics:
            raise ValueError(f'Checkpoint dynamics {actual_dynamics} do not match the recipe ({expected_dynamics})')
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=newton_root, text=True).strip()
    if sha != recipe['newton_sha']:
        raise ValueError('The validation recipe requires the pinned Newton revision')
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.render:
        subprocess.run(render_command, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=''), check=True)


if __name__ == '__main__':
    main()

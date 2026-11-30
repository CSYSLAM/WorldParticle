"""Add a zero-initialized suspended-cloth readout to a compatible checkpoint."""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lift-ratio', type=float, default=.8,
                        help='Minimum whole-sheet rise in rest radii before activating the readout')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch
    from checkpoint_storage import atomic_save
    from wp_vbd.mixed_solver import MixedSolver

    torch.set_num_threads(1)
    parent = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    config = dict(parent['model_config'])
    if (not config.get('direct_surface_additive_independent_material_residual')
            or config.get('direct_surface_additive_suspended_output')):
        raise ValueError('Use a checkpoint with an independent material frame and no suspended readout')
    config['direct_surface_additive_suspended_output'] = True
    config['direct_surface_additive_suspended_lift_ratio'] = args.lift_ratio
    model = MixedSolver(config)
    missing, unexpected = model.load_state_dict(parent['model'], strict=False)
    prefix = 'direct_response.surface_additive.coupled_free_adapter.suspended_output.'
    if unexpected or set(missing) != {prefix + 'weight', prefix + 'bias'}:
        raise ValueError('Unexpected checkpoint layout for suspended material migration')
    weights = model.state_dict()
    if any(not torch.equal(weights[key], value) for key, value in parent['model'].items()):
        raise ValueError('Suspended migration changed a parent tensor')
    if any(weights[key].count_nonzero() for key in missing):
        raise ValueError('The new readout must start at zero')
    with args.checkpoint.open('rb') as stream:
        parent_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(dict(model=weights, model_config=config, step=0, qualified=False,
                     parent_checkpoint=str(args.checkpoint.resolve()), parent_sha256=parent_sha256),
                args.output)
    print(f'Initialized {sum(weights[key].numel() for key in missing)} parameters in {args.output}')


if __name__ == '__main__':
    main()

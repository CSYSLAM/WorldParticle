"""Keep two calibrated rigid readouts in one shared inference checkpoint."""
import argparse
import hashlib
import math
from pathlib import Path

import torch

from checkpoint_storage import atomic_save


PREFIX = 'direct_response.rigid_contact_readout.'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--short', type=Path, required=True)
    parser.add_argument('--long', type=Path, required=True)
    parser.add_argument('--short-dt', type=float, required=True)
    parser.add_argument('--long-dt', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.short_dt < args.long_dt or not math.isfinite(args.long_dt):
        parser.error('Positive ordered physical timesteps required')
    if args.output.exists():
        raise FileExistsError(args.output)
    short, long = [torch.load(path, weights_only=True, map_location='cpu') for path in (args.short, args.long)]
    config = short['model_config']
    if (config != long['model_config'] or not config.get('inertial_rigid_contact_readout')
            or config.get('inertial_rigid_interval_transition')):
        raise ValueError('Two matching single-readout checkpoints required')
    first, second = short['model'], long['model']
    replaceable = {PREFIX + 'coefficients.' + key for key in ('weight', 'bias')}
    if set(first) != set(second) or not replaceable <= set(first):
        raise ValueError('Both checkpoints must share the same full model tensor layout')
    if any(not torch.equal(value, second[key]) for key, value in first.items() if key not in replaceable):
        raise ValueError('Only the rigid endpoint readout can differ between checkpoints')
    for key in ('weight', 'bias'):
        name = PREFIX + 'coefficients.' + key
        if first[name].shape != second[name].shape or first[name].dtype != second[name].dtype:
            raise ValueError('Rigid endpoint readout layout differs')
        first[PREFIX + 'long_interval_coefficients.' + key] = second[name]
    config['inertial_rigid_interval_transition'] = [args.short_dt, args.long_dt]
    payload = dict(model=first, model_config=config, step=long['step'],
                   interval_sources={'short': digest(args.short), 'long': digest(args.long)})
    atomic_save(payload, args.output, reserve_bytes=512 * 2**20)


if __name__ == '__main__':
    main()

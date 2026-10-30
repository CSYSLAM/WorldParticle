"""Record the loaded weight identity and final source snapshot for this milestone."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = json.loads((ROOT / 'configs/mixed_response_v1.json').read_text())
    directory = ROOT / config['checkpoint_dir']
    initial = torch.load(directory / 'initial.pt', map_location='cpu', weights_only=True)
    selected = torch.load(directory / 'shared.pt', map_location='cpu', weights_only=True)
    previous = torch.load(directory / 'pre_anchor.pt', map_location='cpu', weights_only=True)
    records = []
    prefixes = [f'entity_encoders.{i}' for i in range(4)]
    prefixes += ['relation_encoder', 'relation_type', 'fine', 'coarse', 'local_head', 'coarse_head', 'entity_gain']
    for prefix in prefixes:
        keys = [key for key in selected['model'] if key.startswith(f'response.{prefix}.')]
        before = torch.cat([initial['model'][key].double().flatten() for key in keys])
        after = torch.cat([selected['model'][key].double().flatten() for key in keys])
        difference = after - before
        records.append({
            'module': prefix, 'parameter_count': len(after),
            'changed_elements': int(torch.count_nonzero(difference)),
            'update_l2': float(difference.norm()),
            'update_max_abs': float(difference.abs().max()),
        })
    assert all(row['changed_elements'] > 0 for row in records)
    paths = sorted((ROOT / 'src/wp_vbd').glob('*.py'))
    paths += sorted((ROOT / 'scripts').glob('*mixed*.py'))
    paths += [ROOT / 'scripts/run_live.py', ROOT / 'scripts/verify_contact_mixing.py',
              ROOT / 'scripts/verify_response_operator.py', ROOT / 'run-mixed-live.sh',
              ROOT / 'assets/live/mixed_response.json']
    paths += sorted((ROOT / 'configs').glob('mixed_response*.json'))
    report = {
        'status': 'IDENTITY_RECORDED',
        'architecture': selected['architecture'], 'checkpoint_step': selected['step'],
        'checkpoint_sha256': digest(directory / 'shared.pt'),
        'initial_checkpoint_sha256': digest(directory / 'initial.pt'),
        'parameter_count': sum(value.numel() for value in selected['model'].values()),
        'module_updates_since_initialization': records,
        'all_four_type_encoders_changed': all(row['changed_elements'] > 0 for row in records[:4]),
        'selected_weights_equal_pre_refinement': all(torch.equal(value, previous['model'][key]) for key, value in selected['model'].items()),
        'data_manifest_sha256': digest(ROOT / config['report_dir'] / 'data_manifest.json'),
        'newton_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=config['newton_root'], text=True).strip(),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'warp-lang', 'pyglet', 'imgui-bundle')},
        'final_source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in paths},
        'scope': 'Final source snapshot, not an assertion that every training iteration used these exact bytes. Parameter changes prove updates occurred; branch ablation measures contribution separately.',
    }
    (ROOT / config['report_dir'] / 'identity.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'final_source_sha256'}, indent=2))


if __name__ == '__main__':
    main()

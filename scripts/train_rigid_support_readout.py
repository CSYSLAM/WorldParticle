"""Fit a bounded residual friction impulse to native velocity changes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=70)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Positive epoch count required')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(args.device, ROOT)
    import torch
    from torch.nn import functional as F
    from wp_vbd.rigid_support_readout import RigidSupportReadout

    torch.set_num_threads(1)
    torch.manual_seed(52879)
    collections, sources, episodes_meta = [], [], []
    offset, start_row = 0, 0
    for path in args.collection:
        report_path = path / 'manifest.json'
        source = json.loads(report_path.read_text())
        if source['status'] != 'COMPLETE':
            raise ValueError('Complete native support supervision required')
        data = torch.load(path / 'native_support.pt', weights_only=True, map_location=args.device)
        data['episode'] += offset
        episodes_meta.extend({**row, 'episode': row['episode'] + offset} for row in source['episodes'])
        offset += len(source['episodes'])
        end_row = start_row + len(data['episode'])
        sources.append(dict(manifest_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                            proposal_source=source.get('proposal_source', 'interpolated_partial_friction'),
                            start_row=start_row, end_row=end_row))
        collections.append(data)
        start_row = end_row
    data = {key: torch.cat([item[key] for item in collections]) for key in collections[0]}
    episodes = data['episode']
    subsets = {part: torch.where(torch.isin(episodes, episodes.new_tensor(
        [row['episode'] for row in episodes_meta if row['split'] == part])))[0]
              for part in ('training', 'development', 'test')}
    if any(not len(ids) for ids in subsets.values()):
        raise ValueError('Separate nonempty training, development and test episodes required')
    model = RigidSupportReadout().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    features, budget, speed, teacher, dt = (data[key] for key in
                                            ('features', 'budget', 'speed', 'teacher_change', 'dt'))
    physical_endpoint = torch.minimum(teacher.clamp_min(0.), torch.minimum(budget, speed))

    def change(ids, use_model):
        available = budget[ids]
        applied = available * model(features[ids]) if use_model else available
        return torch.minimum(applied, speed[ids])

    def objective(observed, target, unit):
        return F.smooth_l1_loss(observed / unit, target / unit, beta=.25)

    @torch.no_grad()
    def evaluate(ids, use_model):
        predicted = change(ids, use_model)
        return dict(samples=len(ids), mean_abs_velocity_error_m_s=float((predicted-teacher[ids]).abs().mean()),
                    mean_abs_achievable_error_m_s=float((predicted-physical_endpoint[ids]).abs().mean()),
                    scaled_loss=float(objective(predicted, physical_endpoint[ids], (9.81*dt[ids]).clamp_min(.01))),
                    observed_target_outside_interval_fraction=float(
                        ((teacher[ids] < 0.) | (teacher[ids] > torch.minimum(budget[ids], speed[ids]))).float().mean()),
                    mean_used_fraction=float((predicted / budget[ids].clamp_min(1e-12)).mean()))

    args.output.mkdir(parents=True)
    fixed = {part: evaluate(ids, False) for part, ids in subsets.items()}
    history = []
    best, stale = float('inf'), 0
    selected = 0
    train = subsets['training']
    for epoch in range(args.epochs):
        for ids in train[torch.randperm(len(train), device=train.device)].split(192):
            loss = objective(change(ids, True), physical_endpoint[ids], (9.81*dt[ids]).clamp_min(.01))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        development = evaluate(subsets['development'], True)
        history.append(dict(epoch=epoch + 1, **development))
        if development['scaled_loss'] < best - 1e-5:
            best, stale, selected = development['scaled_loss'], 0, epoch + 1
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale == 10:
                break
    model.load_state_dict(weights)
    learned = {part: evaluate(ids, True) for part, ids in subsets.items()}
    torch.save({'schema': 'rigid_support_readout_v1', 'model': weights,
                'native_manifest_sha256': [source['manifest_sha256'] for source in sources]},
               args.output / 'rigid_support.pt')
    held = []
    for source in sources:
        ids = subsets['test']
        ids = ids[(ids >= source['start_row']) & (ids < source['end_row'])]
        if len(ids):
            held.append(dict(proposal_source=source['proposal_source'], fixed_cap=evaluate(ids, False),
                             learned=evaluate(ids, True)))
    report = dict(status='COMPLETE', parameters=sum(p.numel() for p in model.parameters()),
                  selected_epoch=selected, epochs=len(history), fixed_cap=fixed, learned=learned,
                  development_history=history, native_calls_in_optimizer=0,
                  held_by_proposal_source=held, collections=sources,
                  scope='Episode-separated native velocity supervision with the listed proposal sources.')
    (args.output / 'training.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('selected_epoch', 'epochs', 'fixed_cap', 'learned')}, indent=2))


if __name__ == '__main__':
    main()

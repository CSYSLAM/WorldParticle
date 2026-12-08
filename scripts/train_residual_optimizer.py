"""Train the shared residual optimizer through real accepted solver iterates."""

import argparse
from collections import Counter, defaultdict
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

from checkpoint_storage import atomic_save
from official_twist_dense import dense_sequences
from prepare_cached_dynamics import official_sequences
from wp_vbd import math3d
from wp_vbd.full_demo_course import device_window
from wp_vbd.gpu_ownership import claim_cuda
from wp_vbd.mixed_experiment import loss, select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.multirate_window import command_events, inputs_for_span, long_step_window, reference_grid
from wp_vbd.newton_source import activate_newton_source, newton_revision
from wp_vbd.self_contact_query import SelfContactCapacityError


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def check_initialization_corpus(previous, current, *, allow_extension=False):
    if previous['newton_revision'] != current['newton_revision']:
        raise ValueError('Initialization requires the same Newton revision')
    if allow_extension:
        if any(current['manifests'].get(path) != digest for path, digest in previous['manifests'].items()):
            raise ValueError('Corpus extension must retain every original manifest and its exact contents')
        if any(not set(sources).issubset(current['selected'][split]) for split, sources in previous['selected'].items()):
            raise ValueError('Corpus extension must retain every original trajectory in its existing split')
    elif any(previous[key] != current[key] for key in ('manifests', 'selected')):
        raise ValueError('Initialize from an independently recorded checkpoint of the same corpus')


def indexed_windows(row, split):
    if 'dense_phase' in row:
        return dense_sequences(row, split, 0, 3, 2)
    return official_sequences(row, split, 0)


def corpus(paths, revision, per_loader, development_only=()):
    sources = {}
    for path in paths:
        manifest = json.loads(path.read_text())
        if manifest['newton_sha'] != revision:
            raise ValueError(f'Newton revision mismatch in {path}')
        if manifest.get('held_out_variants'):
            raise ValueError(f'Final held-out assets cannot enter training or model selection: {path}')
        for row in manifest['scenes']:
            key = row['dataset_id']
            if key in sources and sources[key] != row:
                raise ValueError(f'Conflicting source contracts for {key}')
            if not Path(row['path']).is_file():
                raise FileNotFoundError(row['path'])
            if row.get('qualification', {}).get('status', 'PASS') != 'PASS':
                raise ValueError(f'Source qualification failed for {key}')
            sources[key] = row
    rows = {'training': [], 'development': []}
    counts = Counter()
    spans = defaultdict(lambda: defaultdict(set))
    entire = defaultdict(set)
    if set(development_only) - sources.keys():
        raise ValueError('A development-only dataset was not in the source manifests')
    for key, row in sorted(sources.items()):
        # Rows without indexed windows must carry an explicit independent split.
        splits = (
            [split for split in rows if row['multirate'].get(split, {}).get('windows')]
            if 'multirate' in row else [row['split']]
        )
        if not splits:
            raise ValueError(f'No training/development window is indexed for {key}')
        for split in splits:
            if split not in rows:
                raise ValueError(f'Unknown split for {key}: {split}')
            if row.get('cache_split', split) != split:
                continue
            if split == 'training' and key in development_only:
                continue
            group = (split, row.get('family', row['loader']))
            if per_loader and counts[group] >= per_loader:
                continue
            counts[group] += 1
            rows[split].append(row)
            identity = row.get('sha256') or str(Path(row['path']).resolve())
            if 'multirate' not in row:
                entire[identity].add(split)
            else:
                for sequence in indexed_windows(row, split):
                    for entry in sequence['transitions']:
                        first, stride = entry['index'], entry['stride']
                        spans[identity][split].update(range(first, first + stride + 1))
    if not all(rows.values()):
        raise ValueError('Both optimizer and development sources are required')
    for identity in entire.keys() | spans.keys():
        segments = spans[identity]
        if (segments['training'] & segments['development']
                or ('training' in entire[identity] and ('development' in entire[identity] or segments['development']))
                or ('development' in entire[identity] and segments['training'])):
            raise ValueError(f'Training and development read common native states: {identity}')
    return rows


def windows(row, split, length, epoch):
    if 'multirate' in row:
        # Reuse the repository's qualified phase/duration sampler, without
        # relying on stored network features or teacher-forced inner iterates.
        return [sequence['transitions'] for sequence in indexed_windows(row, split)]
    h = row['reference_dt']
    if length < 3:
        raise ValueError('At least three recorded states are required')
    choices = range(length - 2)
    initial = random.Random(epoch + 17).randrange(max(1, len(choices) // 3))
    return [[dict(index=index + offset, stride=1, dt=h, native=[h]) for offset in range(2)]
            for index in range(initial, len(choices), max(1, len(choices) // 3))]


def dense_tet_windows(row, length, steps, frequency):
    """Extend a qualified dense material tape at the authored solver cadence."""
    dt = 1 / frequency
    ratio = dt / row['reference_dt']
    stride = round(ratio)
    if stride <= 1 or not math.isclose(stride, ratio, abs_tol=1e-7):
        return []
    grid, _ = reference_grid(row['path'], row['reference_dt'])
    if len(grid.times) != length:
        raise ValueError('Dense material time grid and loaded states differ')
    events = command_events(row['path'], length)
    samples = []
    for first, last in grid.segments:
        max_start = (last - first) // stride - steps
        if max_start < 0:
            continue
        for offset in dict.fromkeys((0, max_start // 2, max_start)):
            start = first + stride * offset
            window = long_step_window(grid, start, [dt] * steps, events=events, allow_nearest=False)
            indices = [start, *window['endpoint_indices']]
            samples.append([dict(index=lo, stride=hi-lo, dt=duration,
                                 native=window['teacher_durations'][lo-start:hi-start])
                            for lo, hi, duration in zip(indices, indices[1:], window['durations'])])
    return samples


def objective(scene, predicted, target, dt, *, tet_compression_weight=0., shell_shape_weight=0.):
    mobile = scene.movable[None, :, None]
    rotation = (predicted.omega - target.omega) * scene.body[None, :, None]
    velocity = (predicted.v - target.v) / scene.length
    rate = (velocity.square() + rotation.square()) * mobile
    value = loss(scene, predicted, target) + 30 * dt**2 * rate.mean()
    tets = getattr(scene, 'tets', None) if tet_compression_weight else None
    if tets is not None and len(tets):
        from wp_vbd.multirate_objective import RolloutObjective, robust

        predicted_volume, target_volume = (
            torch.linalg.det(RolloutObjective.deformation_gradient(state.x, tets, scene.tet_Dm))
            for state in (predicted, target)
        )
        deficit = (target_volume - predicted_volume).clamp_min(0)
        # Concentrate the loss on the most compressed elements of the
        # recorded material, which can be missed by mean pose error.
        count = max(1, (deficit.shape[-1] + 19) // 20)
        value = value + tet_compression_weight * robust(deficit.topk(count, dim=-1).values, .05).mean()
    if shell_shape_weight:
        from wp_vbd.multirate_objective import shell_shape_loss

        value = value + shell_shape_weight * shell_shape_loss(scene, predicted, target)
    return value


@torch.no_grad()
def clip_update_gradient(parameters):
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.
    # Long implicit windows can have finite float32 gradients whose squared
    # magnitudes overflow float32. Form the norm before casting the scale.
    norm = torch.stack([torch.linalg.vector_norm(gradient, dtype=torch.float64)
                        for gradient in gradients]).norm()
    magnitude = float(norm)
    if not math.isfinite(magnitude):
        raise FloatingPointError('Nonfinite gradient in implicit rollout')
    scale = (1. / (norm + 1e-6)).clamp_max(1.)
    for gradient in gradients:
        gradient.mul_(scale.to(gradient.dtype))
    return magnitude


def evaluate_window(model, row, scene, states, sequence, advance, wp, device, *, tet_compression_weight=0.,
                    shell_shape_weight=0.):
    begin = sequence[0]['index']
    length = sequence[-1]['index'] + sequence[-1]['stride'] - begin
    window = device_window(states, begin, length, device)
    current = select(window, slice(0, 1))
    losses = []
    rejected = 0
    max_merit_increase = 0.
    for entry in sequence:
        position = entry['index'] - begin
        actions = inputs_for_span(window, position, entry['stride'], durations=entry['native'])
        end = position + entry['stride']
        target = select(window, slice(end, end + 1))
        while True:
            try:
                current, report = advance(model, row, scene, current, actions, entry['dt'], wp)
                break
            except SelfContactCapacityError:
                query = scene.geometry_oracle.self_query
                maximum = 4_000_000
                if query.max_rows >= maximum:
                    raise
                previous = query.max_rows
                query.max_rows = min(maximum, 2 * previous)
                print(json.dumps(dict(dataset=row['dataset_id'], index=entry['index'],
                                      previous_capacity=previous, new_capacity=query.max_rows)), flush=True)
        values = report['implicit_merit_before_after']
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError(f'Nonfinite implicit merit at {entry["index"]}')
        max_merit_increase = max(max_merit_increase, float((values[..., 1] - values[..., 0]).amax()))
        losses.append(objective(scene, current, target, entry['dt'], tet_compression_weight=tet_compression_weight,
                                shell_shape_weight=shell_shape_weight))
        if not bool(report['accepted'].all()):
            rejected += 1
            break
    return torch.stack(losses).mean(), rejected, len(losses), max_merit_increase


def train(args):
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton
    import warp as wp
    from wp_vbd.augmentation_data import advance as augmented_advance, load_reference as augmented_load
    from wp_vbd.multirate_data import advance as official_advance, load_reference as official_load

    def load(row):
        if 'sha256' in row and digest(row['path']) != row['sha256']:
            raise ValueError('Source changed since qualification')
        if row['loader'] == 'augmentation':
            scene, states = augmented_load(row['path'], wp, newton, args.device, state_device='cpu')
            def advance(model, row, scene, current, actions, dt, wp):
                return augmented_advance(model, scene, current, actions, dt, wp)
        else:
            scene, states = official_load(row, wp, newton, args.device)
            advance = official_advance
        return scene, states, advance

    a = args
    revision = newton_revision()
    splits = corpus(a.manifest, revision, a.limit_per_loader, a.development_only)
    source_digests = {str(path.resolve()): digest(path) for path in a.manifest}
    torch.set_num_threads(a.cpu_threads)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(a.device)
    if a.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(a.device)))
        if wp.is_mempool_enabled(a.device):
            wp.set_mempool_release_threshold(a.device, 0)
    config = dict(residual_optimizer=True, residual_optimizer_width=64, unroll=a.iterations,
                  line_search=[2.**-index for index in range(20)], relaxation=.85,
                  guard_predictor_merit=True, contact_motion_ray_step=True,
                  contact_aware_warm_start=True, periodic_bending=True, rod_geometry_fp64=True,
                  mimic_metric_tangent=True, particle_self_contact_v58=True,
                  elastic_rod_self_contact=True, rod_prescribed_fresh_inputs=True,
                  rod_prescribed_removal_events=True, rod_caller_pose_history=True,
                  rod_dahl_history_features=True, rod_contact_force_ports=True,
                  residual_exact_winding_certification=True, residual_primitive_gradients=True,
                  compact_frozen_contact_metric=True, contact_row_checkpointing=True)
    if a.differentiate_material_metric:
        config.update(elastic_prestress_metric=True, residual_material_metric_gradient=True)
    if a.stabilize_rigid_contact_metric:
        config['residual_rigid_geometric_metric'] = True
    if a.surface_contact_phase_damping:
        config['residual_surface_contact_phase_damping'] = True
    if a.learn_history_response:
        config['residual_history_response'] = True
    if a.history_preconditioner:
        config['residual_history_preconditioner'] = True
    if a.tet_volume_barrier:
        config['residual_tet_volume_barrier'] = a.tet_volume_barrier
    if a.differentiate_surface_contact_metric:
        config.update(residual_live_surface_port_jacobian=True, residual_live_surface_row_metric=True)
    model = MixedSolver(config).to(a.device)
    parameters = list(model.residual_optimizer.parameters())
    model.requires_grad_(False)
    model.residual_optimizer.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=a.lr)
    contract = dict(manifests=source_digests, config=config, newton_revision=revision, seed=a.seed, lr=a.lr,
                    selected={split: [r['dataset_id'] for r in rows] for split, rows in splits.items()})
    if a.tet_compression_weight:
        contract['tet_compression_weight'] = a.tet_compression_weight
    if a.shell_shape_weight:
        contract['shell_shape_weight'] = a.shell_shape_weight
    if a.dense_tet_rollout_steps:
        contract['dense_tet_rollout'] = dict(steps=a.dense_tet_rollout_steps, frequency=a.dense_tet_rollout_hz)
    if a.initialize_from is not None:
        contract['initialization_sha256'] = digest(a.initialize_from)
        if a.allow_corpus_extension:
            contract['initialize_with_corpus_extension'] = True
        if not a.resume:
            initialized = torch.load(a.initialize_from, map_location='cpu', weights_only=True)
            warm_start_options = {'residual_rigid_geometric_metric', 'residual_surface_contact_phase_damping',
                                  'residual_history_response', 'residual_history_preconditioner',
                                  'residual_live_surface_port_jacobian',
                                  'residual_live_surface_row_metric', 'residual_tet_volume_barrier'}
            previous_config = initialized['model_config']
            expected = {key: value for key, value in config.items()
                        if key not in warm_start_options or key in previous_config}
            if previous_config != expected:
                raise ValueError('Initialize from the same residual optimizer architecture and material metric')
            check_initialization_corpus(initialized['contract'], contract, allow_extension=a.allow_corpus_extension)
            adding_history = a.learn_history_response and not previous_config.get('residual_history_response', False)
            incompatible = model.load_state_dict(initialized['model'], strict=not adding_history)
            if adding_history and (set(incompatible.missing_keys) != {
                    'residual_optimizer.history_gain.weight', 'residual_optimizer.history_gain.bias'
                    } or incompatible.unexpected_keys):
                raise ValueError('Only the new history readout may be added to the inherited weights')
            if (a.history_preconditioner and not previous_config.get('residual_history_preconditioner', False)
                    and not adding_history):
                model.residual_optimizer.reset_history_gain()
    checkpoint = a.output / 'resume.pt'
    report_path = a.output / 'training.json'
    first_epoch = 0
    best = None
    history = []
    cursor = None
    visits_path = a.output / 'visits.jsonl'
    if a.resume:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['contract'] != contract:
            raise ValueError('Cannot resume with a different architecture, seed or corpus')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        first_epoch, best, history = saved['epoch'], saved['best'], saved['history']
        cursor = saved.get('cursor')
        committed = sum(epoch[split]['windows'] for epoch in history for split in splits)
        if cursor:
            committed += cursor['sums']['windows']
            committed += sum(split['windows'] for split in cursor['totals'].values())
        # An interruption may leave the log ahead of the atomic optimizer
        # checkpoint. Only committed windows count in the resumed audit.
        with visits_path.open('r+b') as visits:
            for _ in range(committed):
                if not visits.readline().endswith(b'\n'):
                    raise ValueError('The visit audit is shorter than the resume checkpoint')
            visits.truncate()
    started = time.monotonic()
    progress = dict(status='RUNNING', training_trajectories=len(splits['training']),
                    development_trajectories=len(splits['development']), epochs=history, contract=contract)
    if cursor:
        progress['cursor'] = dict(epoch=first_epoch + 1, split=cursor['split'], completed_trajectories=cursor['row'],
                                  visited_windows=cursor['sums']['windows'], optimizer_updates=cursor['sums']['updates'])
    write_json(report_path, progress)

    def payload(step):
        return dict(model_config=config, model=model.state_dict(), step=step, contract=contract)

    def save_resume(visits, epoch, position=None):
        visits.flush()
        os.fsync(visits.fileno())
        atomic_save(dict(**payload(epoch), optimizer=optimizer.state_dict(), epoch=epoch,
                         best=best, history=history, cursor=position), checkpoint,
                    reserve_bytes=a.checkpoint_reserve_mib * 1024**2)

    try:
        with visits_path.open('a', buffering=1) as visits:
            for epoch in range(first_epoch, a.epochs):
                totals = cursor['totals'] if cursor else {}
                for split, rows in splits.items():
                    if split in totals:
                        continue
                    fit = split == 'training'
                    model.train(fit)
                    ordered = list(rows)
                    if fit:
                        random.Random(a.seed + epoch).shuffle(ordered)
                        if epoch == 0:
                            ordered.sort(key=lambda row: row['loader'] == 'augmentation')
                    start_row = cursor['row'] if cursor and split == cursor['split'] else 0
                    sums = Counter(cursor['sums'] if start_row else {})
                    cursor = None
                    for row_index, row in enumerate(ordered[start_row:], start_row):
                        try:
                            scene, states, advance = load(row)
                            samples = windows(row, split, len(states['x']), epoch if fit else 0)
                            if (a.dense_tet_rollout_steps and row['loader'] == 'surface'
                                    and 'multirate' not in row and len(getattr(scene, 'tets', ()))):
                                samples.extend(dense_tet_windows(row, len(states['x']), a.dense_tet_rollout_steps,
                                                                 a.dense_tet_rollout_hz))
                            for sequence in samples:
                                optimizer.zero_grad(set_to_none=True)
                                with torch.set_grad_enabled(fit):
                                    value, rejected, count, increase = evaluate_window(
                                        model, row, scene, states, sequence, advance, wp, a.device,
                                        tet_compression_weight=a.tet_compression_weight, shell_shape_weight=a.shell_shape_weight)
                                if not math.isfinite(value.item()):
                                    raise FloatingPointError('Nonfinite solver loss')
                                changed = False
                                gradient_norm = None
                                if fit and value.requires_grad:
                                    value.backward()
                                    gradient_norm = clip_update_gradient(parameters)
                                    if gradient_norm > 0:
                                        optimizer.step()
                                        changed = True
                                sums.update(windows=1, steps=count, rejected=rejected, updates=int(changed),
                                            loss=float(value.detach()))
                                sums['maximum_merit_increase'] = max(sums['maximum_merit_increase'], increase)
                                visits.write(json.dumps(dict(epoch=epoch + 1, split=split, dataset=row['dataset_id'],
                                    start=sequence[0]['index'], steps=count, rejected=rejected, optimizer_update=changed,
                                    loss=float(value.detach()), maximum_merit_increase=increase,
                                    requested_physical_seconds=sum(entry['dt'] for entry in sequence),
                                    gradient_norm_before_clip=gradient_norm)) + '\n')
                                del value
                            sums['trajectories'] += 1
                            del scene, states
                            optimizer.zero_grad(set_to_none=True)
                            # The collision oracle and scene form a cycle on both devices.
                            gc.collect()
                            if a.device.startswith('cuda'):
                                # Release idle device buffers before loading the next asset.
                                wp.synchronize_device(a.device)
                                torch.cuda.empty_cache()
                            stop_at_boundary = (a.output / 'STOP').exists()
                            if epoch == 0 or (row_index + 1) % 8 == 0 or stop_at_boundary:
                                position = dict(split=split, row=row_index + 1, sums=dict(sums), totals=totals)
                                save_resume(visits, epoch, position)
                                progress['cursor'] = dict(epoch=epoch + 1, split=split, completed_trajectories=row_index + 1,
                                                          visited_windows=sums['windows'], optimizer_updates=sums['updates'])
                                if stop_at_boundary:
                                    progress['status'] = 'STOPPED_AT_TRAJECTORY_BOUNDARY'
                                    return
                                write_json(report_path, progress)
                        except Exception as error:
                            raise RuntimeError(f'{split} source {row["dataset_id"]}') from error
                    totals[split] = {**sums, 'loss': sums['loss'] / sums['windows']}
                development = totals['development']
                score = [development['rejected'] / development['steps'], development['loss']]
                record = dict(epoch=epoch + 1, score=score, **totals)
                history.append(record)
                if best is None or score < best:
                    best = score
                    atomic_save(payload(epoch + 1), a.output / 'best.pt', reserve_bytes=a.checkpoint_reserve_mib * 1024**2)
                save_resume(visits, epoch + 1)
                progress.pop('cursor', None)
                progress['elapsed_seconds'] = time.monotonic() - started
                write_json(report_path, progress)
                print(json.dumps(record), flush=True)
        progress['status'] = 'COMPLETED'
    except BaseException as error:
        progress.update(status='FAILED', error=repr(error), cause=repr(error.__cause__))
        raise
    finally:
        write_json(report_path, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--iterations', type=int, default=6)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-per-loader', type=int, default=0, help='Reduce coverage for a smoke test')
    parser.add_argument('--development-only', nargs='+', default=[], metavar='DATASET')
    parser.add_argument('--differentiate-material-metric', action='store_true',
                        help='Use and differentiate the positive prestress contribution to each local material block')
    parser.add_argument('--stabilize-rigid-contact-metric', action='store_true',
                        help='Bound the force-weighted rotational curvature of contact witnesses')
    parser.add_argument('--surface-contact-phase-damping', action='store_true',
                        help='Apply surface normal damping only to the approach inside the contact layer')
    parser.add_argument('--learn-history-response', action='store_true',
                        help='Let the shared network add a descent-limited displacement from vector history')
    parser.add_argument('--history-preconditioner', action='store_true',
                        help='Use the learned history as a bounded positive rank-two residual preconditioner')
    parser.add_argument('--differentiate-surface-contact-metric', action='store_true',
                        help='Differentiate the surface-contact port geometry and positive row metric')
    parser.add_argument('--tet-compression-weight', type=float, default=0.,
                        help='Weight excess compression of the worst tetrahedra relative to the training target')
    parser.add_argument('--shell-shape-weight', type=float, default=0.,
                        help='Weight in-plane strain and hinge-angle error relative to native shell endpoints')
    parser.add_argument('--tet-volume-barrier', type=float, default=0.,
                        help='Train through the compression barrier, activated below this tetrahedron volume ratio')
    parser.add_argument('--dense-tet-rollout-steps', type=int, default=0,
                        help='Add multi-step windows at the inference cadence on qualified dense surface tet tapes')
    parser.add_argument('--dense-tet-rollout-hz', type=float, default=120.,
                        help='Inference cadence for the added tetrahedron windows')
    parser.add_argument('--initialize-from', type=Path,
                        help='Start a fresh optimizer and full data pass from compatible residual weights')
    parser.add_argument('--allow-corpus-extension', action='store_true',
                        help='Add qualified trajectories when initializing from weights, retaining all preceding splits')
    parser.add_argument('--checkpoint-reserve-mib', type=int, default=2048,
                        help='Leave this much free space after budgeting for an atomic checkpoint')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (args.epochs < 1 or args.iterations < 2 or args.cpu_threads < 1 or args.limit_per_loader < 0
            or args.checkpoint_reserve_mib < 0):
        parser.error('Invalid iteration, epoch, thread or smoke-test budget')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('A positive finite learning rate is required')
    if not math.isfinite(args.tet_compression_weight) or args.tet_compression_weight < 0:
        parser.error('Tetrahedron compression weight must be finite and nonnegative')
    if not math.isfinite(args.shell_shape_weight) or args.shell_shape_weight < 0:
        parser.error('Shell shape weight must be finite and nonnegative')
    if args.allow_corpus_extension and args.initialize_from is None:
        parser.error('Corpus extension requires an explicit initialization checkpoint')
    if args.history_preconditioner and not args.learn_history_response:
        parser.error('The history preconditioner requires --learn-history-response')
    if not 0 <= args.tet_volume_barrier <= 1:
        parser.error('The tetrahedron volume barrier activation must lie in [0, 1]')
    if args.dense_tet_rollout_steps < 0 or not math.isfinite(args.dense_tet_rollout_hz) or args.dense_tet_rollout_hz <= 0:
        parser.error('Use nonnegative dense rollout steps and a positive finite cadence')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with (args.output / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == '__main__':
    main()

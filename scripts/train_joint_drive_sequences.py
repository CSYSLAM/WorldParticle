"""Calibrate the driven tree readout on consecutive pure VBD endpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    import torch
    from checkpoint_storage import atomic_save
    from train_cached_dynamics import Shards
    from wp_vbd.cached_dynamics import encode, pack_graphs
    from wp_vbd.joint_drive_readout import condition
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.multirate_objective import robust

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--initial-drive-checkpoint', type=Path,
                        help='Initialize only the drive gains from a prior calibration of this backbone')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=120)
    parser.add_argument('--prismatic-weight', type=float, default=1.,
                        help='Relative supervision weight for an independent slider')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('Positive update budget required')
    if not 0. < args.prismatic_weight < float('inf'):
        parser.error('Finite positive prismatic weight required')

    torch.set_num_threads(2)
    torch.manual_seed(31)
    manifest = json.loads(args.manifest.read_text())
    if manifest['status'] != 'COMPLETED' or not manifest['settings'].get('inertial_joint_coordinates'):
        raise ValueError('A complete native joint-coordinate cache is required')
    source = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(source['model_config']).eval().requires_grad_(False)
    model.load_state_dict(source['model'], strict=True)
    step_offset = source.get('step', 0)
    del source
    head = model.direct_response.joint_drive.requires_grad_(True)
    initial_drive_sha256 = None
    if args.initial_drive_checkpoint is not None:
        initial = torch.load(args.initial_drive_checkpoint, map_location='cpu', weights_only=True)
        prefix = 'direct_response.joint_drive.gains.'
        current = model.state_dict()
        weights = initial['model']
        if set(current) != set(weights) or any(not torch.equal(value, weights[name])
                                               for name, value in current.items() if not name.startswith(prefix)):
            raise ValueError('The initial drive checkpoint must preserve every other parameter')
        head.gains.load_state_dict({name.removeprefix(prefix): value for name, value in weights.items()
                                    if name.startswith(prefix)}, strict=True)
        with args.initial_drive_checkpoint.open('rb') as stream:
            initial_drive_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        del initial, current, weights
    files = Shards(256*2**20)
    courses = {'training': [], 'development': []}
    with torch.no_grad():
        for row in manifest['items']:
            data = files.get(row)
            for window in data['sequences']:
                memory = {}
                samples = []
                for offset, index in enumerate(window['frames']):
                    frame = data['frames'][index]
                    batch = pack_graphs([frame])
                    dt = frame['dt']
                    spatial = encode(model, batch)
                    latent, memory = model.direct_response.temporal(spatial,batch.features,batch.start,dt,memory)
                    if offset >= window['context']:
                        proof = frame['provenance']
                        samples.append((frame['joint_drive'],latent,dt,proof['time_start'],proof['time_end']))
                if len(samples)<2 or any(abs(prev[4]-next_step[3])>1e-8 for prev,next_step in zip(samples,samples[1:])):
                    raise ValueError('Consecutive native drive supervision is required')
                courses[row['split']].append(samples)
    if not courses['training'] or not courses['development']:
        raise ValueError('Both native training and development intervals are required')

    def sequence(samples):
        initial = samples[0][0]['inputs']
        position, rate = initial['position'], initial['rate']
        errors = []
        for label,latent,dt,_,_ in samples:
            inputs = label['inputs']
            position,rate,impulse = head(condition(inputs,position,rate,dt),latent,dt)
            active = inputs['plan']['driven']
            rotating = inputs['plan']['slot'][active] >= 3
            weight = torch.where(rotating, 1., args.prismatic_weight).to(position)
            weight = weight / weight.mean()
            position_tol = torch.where(rotating,.002,.00015).to(position)
            rate_tol = torch.where(rotating,.10,.02).to(rate)
            force_scale = (dt*(dt*inputs['stiffness'][active]+inputs['damping'][active])*.1*inputs['speed'][active]).clamp_min(1e-5)
            p = (weight * robust(position[:,active]-label['native_position'][:,active],position_tol)).mean()
            v = (weight * robust(rate[:,active]-label['native_rate'][:,active],rate_tol)).mean()
            g = (weight * robust(impulse[:,active]-label['native_drive_impulse_proxy'][:,active],force_scale)).mean()
            errors.append(torch.stack((p,v,g)))
        return torch.stack(errors).mean(0)

    def objective(windows):
        terms = torch.stack([sequence(window) for window in windows]).mean(0)
        return terms[0]+.15*terms[1]+.05*terms[2],terms

    @torch.no_grad()
    def validate(step):
        value,terms = objective(courses['development'])
        return dict(step=step,loss=float(value),terms=terms.tolist())

    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(20261130)
    optimizer = torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.003)
    validation = [validate(0)]
    best = validation[0]['loss']
    selected = 0
    for step in range(1,args.updates+1):
        optimizer.zero_grad(set_to_none=True)
        sample = rng.sample(courses['training'],min(8,len(courses['training'])))
        loss,_ = objective(sample)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step%20==0 or step==args.updates:
            row=validate(step)
            validation.append(row)
            print(json.dumps(row),flush=True)
            if row['loss']<best:
                best,selected=row['loss'],step
                atomic_save(dict(model=model.state_dict(),model_config=model.config,step=step_offset+step),args.output/'best.pt')
    with args.checkpoint.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    report=dict(status='COMPLETE',source_weights_sha256=digest,updates=args.updates,selected_update=selected,
        validation=validation,windows={key:len(value) for key,value in courses.items()},
        prismatic_weight=args.prismatic_weight, initial_drive_sha256=initial_drive_sha256,
        terms=['position','rate','impulse_proxy'],
        scope='Consecutive generalized states from one native start with frozen teacher-conditioned causal latents. Whole-scene acceptance is evaluated separately.')
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()

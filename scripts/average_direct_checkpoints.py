"""Create a separately validated weight-average candidate, without training."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if len(args.checkpoints)<2 or args.output.exists():p.error('At least two source checkpoints and a new output required')
    import torch
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    sources=[torch.load(path,map_location='cpu',weights_only=True) for path in args.checkpoints]
    config=sources[0]['model_config']
    if not config.get('direct_state_response'):raise ValueError('Only matching v33 direct models admitted')
    if any(s['model_config']!=config or s['model'].keys()!=sources[0]['model'].keys() for s in sources):
        raise ValueError('Matching architecture, fields and numerical contracts required')
    model={}
    for key,value in sources[0]['model'].items():
        if value.is_floating_point():
            mean=value.double().clone()
            for source in sources[1:]:mean+=source['model'][key].double()
            model[key]=(mean/len(sources)).to(value.dtype)
        else:
            if any(not torch.equal(value,s['model'][key]) for s in sources):raise ValueError('Nonfloating buffer mismatch')
            model[key]=value.clone()
    inputs=[dict(path=str(path.resolve()),step=s['step'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path,s in zip(args.checkpoints,sources)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_save(dict(model=model,model_config=config,architecture='shared_direct_response_v33',
        step=max(s['step'] for s in sources),training_summary=dict(weight_average_sources=inputs,
        inference_candidate_only=True,matching_optimizer_included=False,
        scope='All source checkpoints share a completed training prefix; no additional optimizer updates, not an ensemble forward')),
        args.output)
    print(args.output)


if __name__=='__main__':main()

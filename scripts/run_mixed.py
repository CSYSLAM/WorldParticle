"""New mixed architecture experiment entry point (separate from legacy pilot)."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['generate','verify','train','evaluate','evaluate_frozen'])
    parser.add_argument('--config',type=Path,default=ROOT/'configs/mixed_response_v1.json')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--steps',type=int)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.resume:config['resume_from']=str(args.resume.resolve())
    if args.steps is not None:
        if args.steps<1:parser.error('--steps must be positive')
        config['training']['steps']=args.steps
    if args.command=='generate':
        from wp_vbd.mixed_generate import generate
        generate(config)
    else:
        from wp_vbd import mixed_experiment
        getattr(mixed_experiment,args.command)(config)


if __name__=='__main__':main()

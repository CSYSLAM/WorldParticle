"""Saved-frame material motion diagnostics relative to a verified body frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from compare_cloth_temporal import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame-body-id',type=int,required=True)
    parser.add_argument('--interval',type=float,nargs=2,action='append',required=True)
    parser.add_argument('--recording',action='append',required=True,metavar='NAME=RECORDING_DIRECTORY')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[]
    for item in args.recording:
        name,separator,directory=item.partition('=')
        if not separator or not name:parser.error('--recording requires NAME=DIRECTORY')
        directory=Path(directory);run=json.loads((directory/'run.json').read_text())
        if run['status']!='COMPLETE':raise ValueError('A complete recording is required')
        with np.load(directory/'trajectory.npz') as saved:
            body=saved['body_pose'][:,args.frame_body_id]
            for interval in args.interval:
                if interval[1]<=interval[0]:parser.error('Increasing interval required')
                rows.append(dict(source=name,recording=str(directory),checkpoint_sha256=run['checkpoint_sha256'],
                    **summarize(saved['particle_position'].astype(float),body[:,:3],body[:,3:],
                                saved['physical_time'],saved['faces'],interval)))
    report=dict(frame_body_id=args.frame_body_id,cases=rows,
        scope='Saved-frame diagnostics in a verified material-supporting body frame. Includes physical deformation and contact transitions; smaller acceleration alone is not a natural-motion or stability proof.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

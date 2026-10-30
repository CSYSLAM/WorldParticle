"""Frozen post-design parameter combinations, never admitted to training."""

from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from wp_vbd.assets import load_asset_spec
from wp_vbd.mixed_generate import generate


def main():
    config=json.loads((ROOT/'configs/mixed_response_v1.json').read_text())
    config.update(name='mixed_response_frozen_test',data_dir='.local/mixed_response_v1/frozen_test',report_dir='reports/mixed_response_v1/frozen_test',fixed_split='test')
    base=load_asset_spec(ROOT/config['asset']);specs=[]
    for friction in (0.,.65):
        spec=deepcopy(base);spec['plane'].update(particle_mu=.4,ground_mu=friction**2/.4)
        for part in spec['objects']:
            part['friction']=.4
            if part['family']=='softbody':
                for key in ('mu','lmbd'):part['material'][key]*=1.4
            if part['family']=='cloth':
                for key in ('mu','lmbd','bending'):part['material'][key]*=.7
            if part['family']=='rod':
                for key in ('bending','twist'):part['material'][key]*=1.6
        specs.append(spec)
    snapshot=ROOT/'configs/mixed_response_frozen_test.json'
    snapshot.write_text(json.dumps({'config':config,'specs':specs,'purpose':'Freeze before inference inspection. Paired friction with an unseen material combination; no training admission.'},indent=2)+'\n')
    generate(config,specs=specs)


if __name__=='__main__':main()

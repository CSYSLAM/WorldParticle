"""Freeze validation-selected weights for explicit prototype testing."""
import copy
import hashlib
import json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]

def main():
    directory=ROOT/'reports/shared_inverse_v18';source=ROOT/'checkpoints/shared_inverse_v18/shared.pt'
    target=source.with_name('shared_strict.pt')
    if target.exists():raise FileExistsError('Preserve the selected experiment')
    report=json.loads((directory/'training.json').read_text());assert report['status']=='COMPLETED' and report['completed_updates']==128
    stored=torch.load(source,weights_only=True,map_location='cpu');assert stored['step']==report['selected_checkpoint_step']
    probe=torch.load(target.with_name('architecture_probe.pt'),weights_only=True,map_location='cpu')
    assert all(torch.equal(v,stored['model'][k]) for k,v in probe['model'].items() if not k.startswith('protected_response.'))
    cfg=copy.deepcopy(stored['config'])
    cfg['scope'].update(acceptance='Experimental candidate only; not the default or all-demo accepted model.',
        selected_stage_update=stored['step'],completed_stage_updates=128)
    stored['config']=cfg;torch.save(stored,target)
    (ROOT/'configs/shared_inverse_candidate.json').write_text(json.dumps(cfg,indent=2)+'\n')
    result={'status':'EXPLICIT_PROTOTYPE_ONLY','checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'selected_update':stored['step'],'weights_equal_validation_selected':True,'defaults_changed':False,
        'scope':'Freezes model/config identity for subsequent tests; is not quality acceptance.'}
    (directory/'candidate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

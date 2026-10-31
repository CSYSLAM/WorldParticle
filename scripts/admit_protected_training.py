"""Require passing independent checks before optimizing the new shared module."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/'reports/shared_protected_v17'
    if (directory/'training.json').exists():raise FileExistsError('Keep optimizer evidence immutable')
    paths=['operator_verification.json','runtime_initial_final.json','legacy_regression.json']
    for name in paths:
        result=json.loads((directory/name).read_text());assert result['status']=='PASS',name
    correction=json.loads((directory/'initialization_correction.json').read_text()) if (directory/'initialization_correction.json').exists() else None
    runtime=json.loads((directory/'runtime_initial_final.json').read_text())
    checkpoint=ROOT/'checkpoints/shared_protected_v17/architecture_probe.pt'
    assert runtime['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for name,digest in runtime['implementation_sha256'].items():assert hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()==digest,name
    report={'status':'PASS','checks':paths,'checkpoint_sha256':runtime['checkpoint_sha256'],
        'teacher_manifest':'Same qualified refined transfer and legacy replay episodes as v16; no new teacher labels.',
        'active_neural_architecture_inherits_legacy_training':False,
        'scope':'Permission to run the predeclared 128-update experiment after algebra, multi-type initial-state equivalence, CUDA/history checks and legacy-default regression. Full trajectory quality, trained benefit and all-demo acceptance remain independent.'}
    if correction:report['pretrain_metadata_correction']='initialization_correction.json'
    (directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

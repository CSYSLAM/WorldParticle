"""Require actual passing current-code checks before the v18 optimizer run."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    directory=ROOT/'reports/shared_inverse_v18';checkpoint=ROOT/'checkpoints/shared_inverse_v18/architecture_probe.pt'
    if (directory/'training.json').exists():raise FileExistsError('Preserve optimizer evidence')
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for name in ('operator_verification.json','runtime_initial.json','legacy_regression.json'):
        result=json.loads((directory/name).read_text());assert result['status']=='PASS',name
        if name=='runtime_initial.json':assert result['checkpoint_sha256']==digest
        for source,value in result.get('implementation_sha256',{}).items():
            assert hashlib.sha256((ROOT/'src/wp_vbd'/source).read_bytes()).hexdigest()==value,(name,source)
    result={'status':'PASS','checkpoint_sha256':digest,'operator':'operator_verification.json','runtime':'runtime_initial.json','legacy':'legacy_regression.json',
        'teacher_protocol':'Same qualified v17 manifest and splits; new 1.17 material remains unevaluated and excluded from training.',
        'active_official_demo_training_count':1,'scope':'Admit predeclared 128-update architecture experiment only. Full native quality, learned benefit, contact and all-demo acceptance remain independent.'}
    (directory/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

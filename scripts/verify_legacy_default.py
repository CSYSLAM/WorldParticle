"""Compare the unchanged v4 default with the committed solver implementation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.mixed_experiment import configure,load_sample,select,controlled_start,external_inputs
from wp_vbd.mixed_solver import MixedSolver


def main():
    checkpoint=ROOT/'checkpoints/mixed_conditioned_v4/shared.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu');configure(stored['config'])
    sys.modules['newton']=None
    revision='7aeb505'
    source=subprocess.check_output(['git','show',revision+':src/wp_vbd/mixed_solver.py'],cwd=ROOT)
    module=types.ModuleType('wp_vbd._legacy_default_check');module.__package__='wp_vbd'
    exec(compile(source,'committed_mixed_solver.py','exec'),module.__dict__)
    prior=module.MixedSolver(stored['config']['model']).eval();prior.load_state_dict(stored['model'])
    current=MixedSolver(stored['config']['model']).eval();current.load_state_dict(stored['model'])
    scene,states=load_sample(ROOT/'.local/coupling_v3/data/mixed_00.npz','cpu')
    a=select(states,slice(0,1));b=a.clone();errors=dict.fromkeys(('x','q','v','omega'),0.)
    with torch.no_grad():
        for step in range(240):
            a,ad=prior(scene,controlled_start(scene,a,states,step),scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
            b,bd=current(scene,controlled_start(scene,b,states,step),scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
            assert bool(ad['accepted'].all()) and bool(bd['accepted'].all())
            for key in errors:
                error=float((getattr(a,key)-getattr(b,key)).abs().max());assert error==0,(step,key,error)
                errors[key]=max(errors[key],error)
    record={'status':'PASS','checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'steps':240,'comparison_revision':revision,'comparison_solver_source_sha256':hashlib.sha256(source).hexdigest(),'newton_import_blocked':True,'maximum_difference_from_committed_solver':errors,'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('mixed_solver.py','runtime.py')},'device':'cpu','scope':'Full default v4 coupled development trajectory, including the trust-radius adjoint repair. This does not assert new-model dynamics quality.'}
    output=ROOT/'reports/shared_hierarchy_v20/legacy_default_after_trust_fix.json'
    output.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()

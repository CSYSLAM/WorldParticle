"""Copy a validated material velocity law into independent terminal readouts."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config={**saved['model_config'],'direct_surface_additive_independent_terminal_velocity':True}
    model=MixedSolver(config)
    missing,extra=model.load_state_dict(saved['model'],strict=False)
    prefixes=tuple('direct_response.surface_additive.coupled_free_adapter.'+name+'.'
                   for name in ('terminal_normal_output','terminal_tangent_output'))
    if extra or len(missing)!=4 or any(not key.startswith(prefixes) for key in missing):
        raise ValueError('Migration may only add the two separate terminal readouts')
    model.direct_response.surface_additive.coupled_free_adapter.enable_terminal_outputs()
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    for key,value in saved['model'].items():assert torch.equal(value,state[key]),key
    result=dict(model=state,model_config=config,step=0,qualified=False,
        training_stage='copied_material_terminal_velocity_initialization',
        source_checkpoint=str(a.checkpoint.resolve()),
        source_checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest(),
        initialization='Existing normal/tangent velocity rows copied with identical GEMM dimensions; displacement law unchanged')
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_save(result,a.output)
    print('Saved',a.output,'; old tensors unchanged; effective new velocity parameters2580')


if __name__=='__main__':main()

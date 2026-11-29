"""Add an independent zero material residual without replacing the stable prior."""
import argparse
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fraction',type=float)
    p.add_argument('--quadrature-fraction',type=float,
        help='Bound the independent integration defect by this fraction of h times its velocity trust radius')
    p.add_argument('--tangent-complement',type=float,
        help='Extend an existing normal residual with a zero tangent head, retaining its original bounds and all trained weights')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261126)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    complement=a.tangent_complement is not None
    if complement:
        if a.fraction is not None or a.quadrature_fraction is not None:
            raise ValueError('A tangent complement retains the parent normal bounds')
        config=dict(saved['model_config'])
        if (not config.get('direct_surface_additive_independent_material_residual') or
                not config.get('direct_surface_additive_independent_normal_projection') or
                config.get('direct_surface_additive_independent_tangent_fraction',0.) or not a.tangent_complement>0):
            raise ValueError('Start from a normal independent prior without a tangent complement')
        config['direct_surface_additive_independent_tangent_fraction']=a.tangent_complement
    elif saved['model_config'].get('direct_surface_additive_coupled_free_adapter',False):
        raise ValueError('Start from a prior without the experimental replacement adapter')
    else:
        config=dict(saved['model_config'],direct_surface_additive_coupled_free_adapter=True,
            direct_surface_additive_coupled_global_context=True,
            direct_surface_additive_independent_material_residual=True,
            direct_surface_additive_independent_residual_fraction=a.fraction if a.fraction is not None else .25,
            direct_surface_additive_independent_residual_quadrature_fraction=a.quadrature_fraction if a.quadrature_fraction is not None else .25,
            direct_surface_additive_coupled_material_units=2)
    model=MixedSolver(config).eval()
    prefix='direct_response.surface_additive.coupled_free_adapter.'
    if complement:prefix+='tangent_output.'
    missing=model.load_state_dict(saved['model'],strict=False)
    if missing.unexpected_keys or not missing.missing_keys or any(not k.startswith(prefix) for k in missing.missing_keys):
        raise ValueError('Only the independent material adapter may be new')
    state=model.state_dict()
    if any(not torch.equal(value,state[key]) for key,value in saved['model'].items()):
        raise AssertionError('A pretrained prior tensor changed')
    adapter=model.direct_response.surface_additive.coupled_free_adapter
    new_output=adapter.tangent_output if complement else adapter.output
    if any(bool(v.any()) for v in new_output.parameters()):
        raise AssertionError('The added output must be exactly zero')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_save(dict(model=state,model_config=config,step=0,qualified=False,
        stage='independent_free_frame_complement' if complement else 'independent_prior_preserving_material_residual',source_checkpoint=str(a.checkpoint.resolve()),
        source_step=saved.get('step'),
        source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        initialization=dict(all_prior_tensors_exact=True,new_material_output_zero=not complement,
            new_tangent_output_zero=complement,new_parameters=sum(p.numel() for p in new_output.parameters()) if complement else None,
            contact_path_unchanged=True,new_vbd_iterations=0,new_contact_block_solves=0)),a.output)
    print(a.output)


if __name__=='__main__':main()

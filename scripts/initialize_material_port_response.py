"""Fork frozen contact conditioning and initialize bounded material quadrature."""
import argparse
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--physical-material-inputs',action='store_true',
                   help='Add zero-initialized dimensionless Native material inputs to the bulk adapter only')
    p.add_argument('--normal-contact-response',action='store_true',
                   help='Activate a zero-initialized signed normal-transport contact output; task/release tests required')
    p.add_argument('--separated-tangent-ports',action='store_true',
                   help='Experimental normal/tangent subspace correction; no zero-normal constraints in the tangent block')
    p.add_argument('--compliant-tangent-ports',action='store_true',
                   help='Experimental finite Native contact-spring normal compliance in the tangent block')
    a=p.parse_args()
    if a.separated_tangent_ports and a.compliant_tangent_ports:p.error('Choose one tangent port architecture')
    if a.output.exists():raise FileExistsError(a.output)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config=dict(saved['model_config'])
    if not config.get('direct_surface_additive_coupled_adapter_full_material',False):
        raise ValueError('Start from the explicitly initialized full material/port response')
    state={k:v.clone() for k,v in saved['model'].items()}
    prefix='direct_response.surface_additive.coupled_free_adapter.'
    target='direct_response.surface_additive.coupled_contact_adapter.'
    if not config.get('direct_surface_additive_coupled_material_quadrature',False):
        for key in ('weight','bias'):state[prefix+'output.'+key][11:].zero_()
    if not config.get('direct_surface_additive_coupled_separate_contact_adapter',False):
        for key,value in list(state.items()):
            if key.startswith(prefix):state[target+key[len(prefix):]]=value.clone()
    config.update(direct_surface_additive_coupled_material_quadrature=True,
                  direct_surface_additive_coupled_separate_contact_adapter=True)
    if a.physical_material_inputs:
        if config.get('direct_surface_additive_coupled_material_units',1)!=1:
            raise ValueError('Physical material inputs are already enabled')
        config['direct_surface_additive_coupled_material_units']=2
    if a.normal_contact_response:
        if config.get('direct_surface_additive_coupled_contact_normal',False):
            raise ValueError('Normal contact response is already active')
        for name in ('weight','bias'):state[target+'output.'+name][11].zero_()
        config['direct_surface_additive_coupled_contact_normal']=True
    if a.separated_tangent_ports or a.compliant_tangent_ports:
        if not (config.get('direct_surface_additive_coupled_contact_port_solve',False)
                and config.get('direct_surface_additive_coupled_contact_normal_version',1)==3):
            raise ValueError('Start from opening-only normal transport with weighted contact ports')
        if config.get('direct_surface_additive_coupled_contact_port_version',1)!=1:
            raise ValueError('Separated tangent ports are already enabled')
        config['direct_surface_additive_coupled_contact_port_version']=2 if a.separated_tangent_ports else 3
    model=MixedSolver(config)
    if a.physical_material_inputs:
        missing=model.load_state_dict(state,strict=False)
        expected=prefix+'physical_material.weight'
        if missing.missing_keys!=[expected] or missing.unexpected_keys:
            raise ValueError('Only the zero material-input layer may be new')
        if bool(model.state_dict()[expected].any()):raise AssertionError('Input migration must start at zero')
        state={k:v.detach().clone() for k,v in model.state_dict().items()}
    else:model.load_state_dict(state,strict=True)
    result=dict(saved,model=state,model_config=config,qualified=False,
        material_port_initialization=dict(source=str(a.checkpoint.resolve()),
            source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            contact_conditioning_copied=True,material_quadrature_initialized_without_changing_contact=True,
            physical_material_units_version=config.get('direct_surface_additive_coupled_material_units',1),
            new_physical_input_parameters=model.state_dict()[expected].numel() if a.physical_material_inputs else 0,
            learned_normal_contact_response=a.normal_contact_response,
            separated_tangent_ports=a.separated_tangent_ports,
            compliant_tangent_ports=a.compliant_tangent_ports,
            task_qualification_required=True))
    if a.physical_material_inputs or a.normal_contact_response or a.separated_tangent_ports or a.compliant_tangent_ports:
        # An architecture migration is a weights-only initialization, not an
        # optimizer resume with a silently mismatched parameter layout.
        for key in ('optimizer','rng_cpu','rng_cuda','student_states','student_indices','grasp_replay_deck'):
            result.pop(key,None)
        result['stage']='material_port_architecture_initial_v56'
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_save(result,a.output)
    print(a.output,flush=True)


if __name__=='__main__':main()

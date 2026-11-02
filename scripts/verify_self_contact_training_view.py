"""Verify actual loaded contact windows before optimizer admission."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'.local/cloth_self_contact_v60/bending_authored.npz')
    parser.add_argument('--indices',type=int,nargs='+',default=[880,950,1050,1300,1700])
    parser.add_argument('--broad-phase',choices=('chunked','kdtree'),default='chunked')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt')
    parser.add_argument('--contact-family',choices=('particle_shape','self','soft_cloth'),default='particle_shape')
    parser.add_argument('--typed-self-learning',action='store_true')
    parser.add_argument('--self-max-rows',type=int)
    parser.add_argument('--retain-self-iterate',action='store_true')
    parser.add_argument('--self-geometric-step',action='store_true')
    parser.add_argument('--compact-neural-relations',action='store_true')
    parser.add_argument('--train-shared-backbone',action='store_true')
    parser.add_argument('--horizon',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    if args.self_max_rows is not None and args.self_max_rows<=0:parser.error('Positive complete candidate capacity required')
    if args.train_shared_backbone and args.typed_self_learning:parser.error('Full backbone training includes all relation rows; typed-only masking is a separate policy')
    if args.report.exists():
        raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs, loss
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.self_contact_learning import configure_parameters,EMBEDDING,HEAD
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    path = args.data
    scene, states = load_reference(path, wp, newton)
    if args.broad_phase!='chunked' or args.self_max_rows is not None:
        from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
        source=scene.geometry_oracle.source_model
        scene.metadata['self_contact_broad_phase']=args.broad_phase
        if args.self_max_rows is not None:scene.metadata['self_contact_max_rows']=args.self_max_rows
        scene.geometry_oracle=SelfContactCollisionOracle(source,scene,wp,newton)
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during training view checks')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    checkpoint = args.checkpoint
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    config={**(stored['config']['model'] if 'config' in stored else stored['model_config']),'particle_self_contact_v58':True}
    if args.retain_self_iterate:config['self_retain_accepted_primal_iterate']=True
    if args.self_geometric_step:config['self_geometric_step_cap']=True
    if args.compact_neural_relations:config['compact_neural_relations']=True
    model = MixedSolver(config).eval()
    model.load_state_dict(stored['model'])
    if args.train_shared_backbone:
        for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
        effective_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:_,effective_parameters=configure_parameters(model,typed_self=args.typed_self_learning)
    results = []
    for index in args.indices:
        if not 0<=index<len(states['x'])-args.horizon:raise ValueError('Complete physical prediction horizon required')
        model.zero_grad(set_to_none=True)
        current = select(states, slice(index, index+1))
        objective = current.x.new_zeros(())
        active_ground, active_self = 0, {str(kind): 0 for kind in (9, 10)}
        active_soft_cloth=0
        pin_motion=0.
        minimum_geometry_scale=1.
        for offset in range(args.horizon):
            step = index+offset
            set_controls(scene, states, step)
            pins=scene.fixed_particle_ids
            if len(pins):pin_motion=max(pin_motion,float((states['input_pin_x'][step:step+1]-current.history['pin_x_prev']).norm(dim=-1).max()))
            current = apply_pin_input(scene, current, states, step)
            query(scene, current, wp)
            print(f'predict index={step} candidates={len(scene.candidates.owners)}',flush=True)
            predicted, diagnostic = model(scene, current, scene.metadata['dt'],
                                           **external_inputs(states, slice(step, step+1)))
            assert bool(diagnostic['accepted'].all()),{'index':step,'iterations':[
                {**{k:v for k,v in row.items() if k!='selected'},'rejected_mobile':sum(not value and bool(scene.movable[i]) for i,value in enumerate(row['selected'][0]))}
                for row in diagnostic['iterations']]}
            assert torch.equal(current.x[:, ~scene.movable], predicted.x[:, ~scene.movable])
            active_ground = max(active_ground, diagnostic['active_particle_shape_rows'])
            active_soft_cloth=max(active_soft_cloth,diagnostic.get('active_soft_cloth_self_rows',0))
            for cap in diagnostic.get('geometric_step_caps',[]):minimum_geometry_scale=min(minimum_geometry_scale,cap['scale'])
            for key, value in diagnostic['active_self_rows_by_kind'].items():
                active_self[key] = max(active_self[key], value)
            target = select(states, slice(step+1, step+2))
            objective = objective+loss(scene, predicted, target)/args.horizon
            current = predicted
        objective.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(bool(torch.isfinite(value).all()) for value in gradients)
        norm = sum(float(p.grad.norm()) for name,p in model.named_parameters() if name.startswith(HEAD) and p.grad is not None)
        assert norm > 1e-8
        assert active_ground>0 if args.contact_family=='particle_shape' else all(value>0 for value in active_self.values())
        if args.contact_family=='soft_cloth':assert active_soft_cloth>0
        typed_gradients={}
        backbone_gradients={}
        if args.train_shared_backbone:
            for prefix in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material'):
                backbone_gradients[prefix]=sum(float(p.grad.norm()) for name,p in model.protected_response.named_parameters() if name.startswith(prefix) and p.grad is not None)
            assert all(value>0 for value in backbone_gradients.values()),backbone_gradients
        if args.typed_self_learning:
            parameter=dict(model.named_parameters())[EMBEDDING]
            typed_gradients={str(k):float(parameter.grad[k].norm()) for k in (9,10)}
            assert all(value>0 for value in typed_gradients.values())
            keep=[k for k in range(16) if k not in (9,10)]
            assert torch.count_nonzero(parameter.grad[keep])==0
        results.append({'index': index, 'two_hop_loss': float(objective.detach()),
                        'active_particle_shape_rows': active_ground, 'active_self_rows_by_kind': active_self,
                        'active_soft_cloth_self_rows':active_soft_cloth,
                        'minimum_geometric_proposal_scale':minimum_geometry_scale,
                        'shared_head_gradient_norm_sum': norm, 'two_hop_accepted': args.horizon==2,'all_requested_steps_accepted':True,'prediction_horizon':args.horizon,'maximum_prescribed_pin_motion_m':pin_motion,
                        'backbone_gradient_norms':backbone_gradients,
                        'self_relation_embedding_gradient_norms':typed_gradients})
        print(json.dumps(results[-1]),flush=True)
    result = {'status': 'PASS', 'device': 'cpu', 'demo': scene.metadata['official_demo'],
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'cases': results,
              'all_other_model_tensors_loaded_unchanged': True, 'fixed_dof_exact': True,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'nonzero_self_contact_learning_claimed': False,'broad_phase':args.broad_phase,
              'effective_trainable_parameters':effective_parameters,'typed_self_learning_enabled':args.typed_self_learning,
              'full_shared_backbone_gradients_enabled':args.train_shared_backbone,
              'compact_neural_relations':args.compact_neural_relations,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Actual source-state two-hop contact windows with finite nonzero shared-head gradients before optimization. Self loads and optional typed gradients are separate from ground contact. No optimizer update, complete rollout or selected admission claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'implementation_sha256'}, indent=2))


if __name__ == '__main__':
    main()

"""Actual rod/contact material prefixes, complete derivatives and protected H."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu'); parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--force-shaped-material-ports',action='store_true')
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd import rod_contact_system as physics, math3d as so3
    from wp_vbd.rod_material_ports import fields
    from wp_vbd.protected_response import ProtectedCoarse, metric_action
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.data import State
    torch.set_num_threads(1); torch.manual_seed(20261101); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    example, solvers, _ = make_example('cable.example_cable_initial_rest_pose', reference=False, preserve_defaults=True)
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden during rod/contact physics verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    stored = torch.load(ROOT/'checkpoints/shared_surface_joint_v39/shared_strict.pt', weights_only=True, map_location=args.device)
    network = MixedSolver(stored['config']['model']).to(args.device).eval(); network.load_state_dict(stored['model'])
    builder = newton.ModelBuilder(gravity=(0., 0., -9.8))
    rod = newton.Rod.create_straight(start=wp.vec3(0., 0., .02), direction=wp.vec3(1., 0., 0.),
                                   length=.3, segment_count=4, radius=.02)
    builder.add_rod(rod=rod, stretch_stiffness=1000., bend_stiffness=10., bend_damping=.1, body_frame_origin='start')
    builder.add_ground_plane(); builder.color(); fixture = builder.finalize()
    tail_builder=newton.ModelBuilder(gravity=(0.,0.,-9.8))
    tail_bodies,_=tail_builder.add_rod(rod=rod,stretch_stiffness=1000.,bend_stiffness=10.,bend_damping=.1,body_frame_origin='start')
    tail_builder.body_mass[tail_bodies[-1]]=0.;tail_builder.body_inertia[tail_bodies[-1]]=wp.mat33(0.)
    loose=tail_builder.add_body(xform=wp.transform((1.,0.,.1),wp.quat_identity()))
    tail_builder.add_shape_sphere(loose,radius=.02)
    tail_builder.add_ground_plane();tail_builder.color();tail_fixture=tail_builder.finalize()
    results = []
    for name, model, native, dt in (('authored_120_body', example.model, example.state_0, example.sim_dt),
                                     ('nonzero_COM_fixture', fixture, fixture.state(), .001),
                                     ('nonzero_COM_pinned_tail_and_free_body',tail_fixture,tail_fixture.state(),.001)):
        scene = export_model(model, solvers[0][1], name, newton, dt, args.device)
        runtime = RodContactExampleSolver(network, scene, native, dt, wp, newton, model)
        start = runtime.read(native); scene.geometry_oracle = runtime.oracle; scene.use_exact_inertia = True
        scene.component_batch = False; scene.fast_rigid_contact = False
        scene.rod_force_ports=args.force_shaped_material_ports
        candidates = runtime.oracle.query(start); scene.candidates = candidates
        context = physics.begin(scene, start, candidates, dt); tx, tq = predictor(scene, start, dt)
        delta = torch.randn_like(torch.cat((start.x, start.omega), -1))*1e-6*scene.dof
        current = State(start.x+delta[..., :3], so3.multiply(so3.exp(delta[..., 3:]), start.q), start.v, start.omega, start.history)
        residual, metric, frozen = physics.system(scene, current, start, tx, tq, context)
        scene.update_graph(candidates.owners, frozen['active'][0]); assert bool(frozen['valid'].all())
        variable = torch.zeros_like(delta, requires_grad=True)
        trial = State(current.x+variable[..., :3], so3.multiply(so3.exp(variable[..., 3:]), current.q), current.v, current.omega)
        derivative, = torch.autograd.grad(physics.merit(scene, trial, start, tx, tq, context, frozen).sum(), variable)
        error = float((derivative*scene.dof-residual).abs().max()); scale = max(1., float(residual.abs().max()))
        assert error < 1e-8*scale, (name, error, scale)
        jac = frozen['rod_rows']['jacobian'].detach(); profile=frozen['rod_material_profile'];modes, valid = fields(scene, jac, profile)
        assert bool(valid.all())
        # Independent linear-depth recurrence checks the logarithmic prefix.
        sequential = torch.zeros_like(modes)
        for row in scene.rod_integration_order:
            parent=int(scene.rod_integration_parent[row]);child=int(scene.rod_integration_child[row])
            role=int(scene.rod_integration_child_role[row])
            length = float((scene.rest_x[child]-scene.rest_x[parent]).norm())
            target = torch.diag(jac.new_tensor([length]*3+[length/scene.length]*3)) if profile is None else torch.diag_embed(profile[:,row])
            rhs = target-jac[:, row, :, 1-role]@sequential[:, parent]
            sequential[:, child] = torch.linalg.solve(jac[:, row, :, role], rhs)
        sequential *= scene.dof[None, :, :, None]
        prefix_error = float((modes-sequential).abs().max())
        assert prefix_error < 1e-10*max(1., float(sequential.abs().max())), prefix_error
        assert not bool(modes[:,~scene.movable].any())
        if name=='nonzero_COM_pinned_tail_and_free_body':
            assert not scene.rod_original_direction and int(scene.rod_parent[tail_bodies[-1]])==tail_bodies[-1]
            assert int(scene.kind[loose])==2 and bool((scene.kind[scene.rod.joints.flatten()]==3).all())
        coarse = ProtectedCoarse(scene, metric, physics.coarse(scene, current).blocks)
        assert bool(coarse.valid.all())
        gram_error = 0.; ranks = []
        for (ids, q), rank in zip(coarse.groups, coarse.ranks):
            ranks.append(int(rank[0]))
            if not q.shape[-1]: continue
            global_q = q.new_zeros(1, scene.n, 6, q.shape[-1]).index_copy(1, ids, q)
            gram = torch.einsum('bnip,bniq->bpq', q, metric_action(metric, global_q)[:, ids])
            retained = q.square().sum((1, 2)) > 0
            expected = torch.diag_embed(retained.to(q.dtype))
            gram_error = max(gram_error, float((gram-expected).abs().max()))
        assert gram_error < 1e-8, (name, gram_error)
        a = torch.randn(1, scene.n, 6, 1, device=args.device, dtype=torch.float64)*scene.dof[None, :, :, None]
        b = torch.randn_like(a)*scene.dof[None, :, :, None]; ha, hb = metric(a), metric(b)
        symmetry = float(((a*hb).sum()-(b*ha).sum()).abs()/max(1., float(a.norm()*hb.norm())))
        assert symmetry < 1e-12 and float((a*ha).sum()) > 0
        results.append({'fixture': name, 'body_count': model.body_count, 'maximum_body_COM_offset_m':float(scene.body_com.norm(dim=-1).max()),
                        'complete_merit_gradient_max_error': error, 'residual_scale': scale,
                        'parallel_prefix_vs_sequential_field_max_error': prefix_error,
                        'protected_H_orthonormality_max_error': gram_error, 'protected_component_ranks':ranks,
                        'matrix_free_H_symmetry_relative_error':symmetry, 'positive_H_probe':float((a*ha).sum()),
                        'actual_loaded_contact_rows':int(frozen['active'].sum())})
        results[-1].update(reversed_integration_rows=int((scene.rod_integration_child_role==0).sum()),
                            fixed_material_columns_zero=True,free_nonrod_bodies_use_rigid_tokenizer=True)
        print(json.dumps(results[-1]), flush=True)
    report = {'status':'PASS', 'device':args.device, 'force_shaped_material_ports':args.force_shaped_material_ports,'results':results,
              'new_optimizer_updates':0, 'new_training_admissions':0, 'full_vbd_prediction_calls':0,
              'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope':'Actual authored 120-body asset and four-body nonzero-COM fixture. Complete residual/merit, material prefix and coupled H-orthogonal physical columns only; native lifecycle, selected training and full task remain separate.'}
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__': main()

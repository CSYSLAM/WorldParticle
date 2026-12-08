"""Check local repair coverage without changing the original force/neural rows.

Uses accepted saved geometry and one observed crossing, never native dynamics.
The supplied recording is diagnostic input, not a source of training labels.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--transition-frame',type=int,default=129)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    a=p.parse_args()
    if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_repair import bounded_path,repair_positions
    from wp_vbd.self_contact_memory import initial_history
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbidden(*args,**kw):raise AssertionError('Native dynamics forbidden during guard verification')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=cls.step=forbidden
    run=json.loads((a.recording/'run.json').read_text())
    if run['newton_source']['revision']!=newton_revision():raise ValueError('Use the recorded Newton revision')
    cfg=run['solver_configuration']
    if cfg['particle_topological_contact_filter_threshold']!=2:raise ValueError('Original two-ring diagnostic required')
    e=build(wp,newton,device=a.device,**recorded_build_options(run))
    scene=export_model(e.model,cfg,'research.guard_verification',newton,e.sim_dt,a.device,
        motion_budget=.012,full_surface=True,allow_mimic=True,broad_phase='kdtree')
    options=dict(device=a.device,motion_budget=.012,broad_phase='kdtree')
    original=SelfContactQuery(e.model,cfg,**options)
    guarded=SelfContactQuery(e.model,cfg,**options,guard_local_features=True)
    with np.load(a.recording/'trajectory.npz') as z:x=torch.tensor(z['particle_position'],dtype=torch.float64,device=a.device)
    if not 0<a.transition_frame<len(x)-1:raise ValueError('A recorded transition with a prior state is required')
    def equal_witnesses(first,second):
        for left,right in zip(first.pairs,second.pairs):assert torch.equal(left,right)
        for left,right in zip(first.geometry,second.geometry):
            for name in ('reference','weights','distance','normal','separating_axis','separation_lower_bound'):
                assert torch.equal(getattr(left,name),getattr(right,name)),name
    def equal(first,second):
        equal_witnesses(first,second)
        for name in ('owners','weights'):assert torch.equal(getattr(first.contacts.ports,name),getattr(second.contacts.ports,name))
        for name in ('normal','margin','kind'):assert torch.equal(getattr(first.contacts,name),getattr(second.contacts,name))
    rows=[]
    for i in sorted(set((0,30,60,90,120,a.transition_frame))):
        if i>=len(x):continue
        first=original.snapshot(x[i],finite_overlap_length=scene.length)
        second=guarded.snapshot(x[i],finite_overlap_length=scene.length);equal(first,second)
        assert second.guard_snapshot.contacts is None
        assert second.guard_snapshot.reference is second.reference
        rows.append(dict(frame=i,physical_rows=len(first.contacts.kind),guard_rows=sum(map(len,second.guard_snapshot.pairs))))
    frame=a.transition_frame;reference=x[frame];trial=x[frame+1]
    first=original.snapshot(reference,finite_overlap_length=scene.length)
    second=guarded.snapshot(reference,finite_overlap_length=scene.length)
    rest=scene.rest_x[:len(reference)];mass=scene.mass[:len(reference)];movable=scene.movable[:len(reference)]
    assert bool(bounded_path(first,trial,rest,scene.length)),'The diagnostic must expose an original coverage miss'
    assert not bool(bounded_path(second,trial,rest,scene.length)),'Expanded guard missed the observed crossing'
    repaired,_,detail=repair_positions(second,trial,mass,movable,rest_positions=rest,length=scene.length,sweeps=2)
    assert bool(bounded_path(second,repaired,rest,scene.length)),'Two repair sweeps did not restore this diagnostic envelope'
    assert detail['maximum_position_repair_m']<.0002
    fixed=movable.clone();fixed[int((trial-repaired).norm(dim=-1).argmax())]=False
    fixed_result,_,_=repair_positions(second,trial,mass,fixed,rest_positions=rest,length=scene.length,sweeps=2)
    assert torch.equal(fixed_result[~fixed],trial[~fixed]),'Repair changed a prescribed vertex'
    packed_maximum_difference = 0.
    for mask in (movable, fixed):
        for local in (False, True):
            repair_options = dict(rest_positions=rest, length=scene.length, sweeps=2, local_relaxation=local)
            original_pose, _, original_detail = repair_positions(second, trial, mass, mask, **repair_options)
            packed, _, packed_detail = repair_positions(second, trial, mass, mask, packed_sweeps=True, **repair_options)
            difference = float((packed - original_pose).abs().max())
            assert difference < 1e-12, difference
            assert torch.equal(packed[~mask], trial[~mask])
            assert packed_detail['remaining_excess_constraints'] == original_detail['remaining_excess_constraints']
            assert bool(bounded_path(second, packed, rest, scene.length)) == bool(
                bounded_path(second, original_pose, rest, scene.length))
            packed_maximum_difference = max(packed_maximum_difference, difference)
    warp_options = dict(rest_positions=rest, length=scene.length, sweeps=2, local_relaxation=True,
                        packed_sweeps=True, warp_local_sweeps=True)
    warp, _, cold = repair_positions(second, trial, mass, fixed, **warp_options)
    repeated, _, warm = repair_positions(second, trial.clone(), mass, fixed, **warp_options)
    shifted = trial.clone()
    shifted[~fixed, 0] += .001
    _, _, changed = repair_positions(second, shifted, mass, fixed, **warp_options)
    assert not cold['reused_projection_geometry'] and warm['reused_projection_geometry']
    assert not changed['reused_projection_geometry']
    assert torch.equal(warp, repeated) and torch.equal(warp[~fixed], trial[~fixed])
    # Both phases prepare accepted-only side memory. Extra guard keys must
    # not alter the numerical witnesses of an existing force/neural row.
    q=reference.new_zeros(1,len(reference),4);q[...,3]=1
    state=State(reference[None],q,torch.zeros_like(reference)[None],torch.zeros_like(reference)[None])
    empty=initial_history(state,200000)
    previous=original.snapshot(x[frame-1],finite_overlap_length=scene.length,side_history=empty)
    guarded_previous=guarded.snapshot(x[frame-1],finite_overlap_length=scene.length,side_history=empty)
    first=original.snapshot(reference,finite_overlap_length=scene.length,side_history=previous.side_history)
    second=guarded.snapshot(reference,finite_overlap_length=scene.length,side_history=guarded_previous.side_history)
    equal(first,second)
    # Restoring local topology never overrides explicit authored exclusions.
    pair=second.guard_snapshot.pairs[0][0].tolist()
    excluded_cfg={**cfg,'particle_external_vertex_contact_filtering_map':{pair[0]:{pair[1]}}}
    excluded=SelfContactQuery(e.model,excluded_cfg,**options,guard_local_features=True).snapshot(reference,finite_overlap_length=scene.length)
    assert not bool((excluded.guard_snapshot.pairs[0]==torch.tensor(pair,device=a.device)).all(-1).any())
    try:
        SelfContactQuery(e.model,cfg,**{**options,'max_rows':len(second.contacts.kind)+1},
            guard_local_features=True).snapshot(reference,finite_overlap_length=scene.length)
    except ValueError as error:assert 'capacity' in str(error)
    else:raise AssertionError('An incomplete local guard was admitted')
    chunked=SelfContactQuery(e.model,cfg,**{**options,'broad_phase':'chunked'},guard_local_features=True).snapshot(reference,finite_overlap_length=scene.length)
    expected=guarded.snapshot(reference,finite_overlap_length=scene.length)
    equal(chunked,expected);equal_witnesses(chunked.guard_snapshot,expected.guard_snapshot)
    # A proposal can pass in F64 and fail at the following snapshot after
    # publication into Newton's FP32 state buffer. Exercise both paths.
    rest = reference.new_tensor([[0.,0.,.75],[.1,0.,.75],[0.,.1,.75],[.02,.02,.752]])
    endpoint = rest.clone()
    probes = torch.linspace(.74979, .74981, 512, dtype=rest.dtype, device=rest.device)
    below = probes.float().double() < probes
    endpoint[-1,2] = probes[below][0]
    halfway = (endpoint[-1,2] + endpoint[-1,2].float().double()) / 2
    length = float((rest[0,2] - halfway) / .001)
    row = SimpleNamespace(kind=9, separating_axis=rest.new_tensor([[0.,0.,1.]]))
    witness = SimpleNamespace(reference=rest, motion_budget=.004,
                              geometry=(row,), owners=(torch.arange(4,device=rest.device)[None],),
                              native_float32_positions=False)
    for fused in (False, True):
        witness.gpu_finite_self_contact_check = fused and rest.is_cuda
        witness.cpu_finite_self_contact_check = fused and not rest.is_cuda
        witness.native_float32_positions = False
        assert bool(bounded_path(witness,endpoint,rest,length))
        witness.native_float32_positions = True
        assert not bool(bounded_path(witness,endpoint,rest,length))
    report=dict(status='PASS',device=a.device,physics_and_neural_witnesses_bitexact=True,accepted_side_memory_preserves_original_witnesses=True,
        explicit_exclusions_preserved=True,incomplete_guard_rejected=True,chunked_and_tree_candidates_bitexact=True,
        prescribed_vertices_unchanged=True,observed_crossing_originally_admitted=True,observed_crossing_guard_repaired=True,
        packed_repair_maximum_difference_m=packed_maximum_difference,
        repeated_projection_geometry_bitexact=True, changed_repair_envelope_invalidated=True,
        native_float32_boundary_checked=True,
        diagnostic_repair=detail,rows=rows,native_dynamics_calls=0,neural_calls=0,
        scope='Geometry/coverage and bounded repair only; full autonomous GPU task gates remain necessary.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

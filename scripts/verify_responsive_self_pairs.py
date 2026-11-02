"""Verify complete response-participating self pairs and Dirichlet geometry scope."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_rows import begin,rows
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_system import ContactMetric
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    builder=newton.ModelBuilder()
    for height in (.5,.54,.51):
        builder.add_cloth_grid(pos=(0.,0.,height),rot=wp.quat_identity(),vel=(0.,0.,0.),dim_x=2,dim_y=2,
                               cell_x=.1,cell_y=.1,mass=.01,tri_ke=50.,tri_ka=50.,tri_kd=1.,edge_ke=10.,edge_kd=1.)
    model=builder.finalize(device='cpu');n=model.particle_count
    mobile=torch.zeros(n,dtype=torch.bool);mobile[9:18]=True
    flags=model.particle_flags.numpy();flags[~mobile.numpy()]&=~int(newton.ParticleFlags.ACTIVE);model.particle_flags.assign(flags)
    config={'particle_enable_self_contact':True,'particle_self_contact_margin':.05,'particle_self_contact_gap':.02,
            'particle_rest_shape_contact_exclusion_radius':0.,'particle_topological_contact_filter_threshold':2}
    positions=torch.from_numpy(model.particle_q.numpy().astype(float));cases=[];snapshots={}
    for phase,position in (('separated_boundaries',positions),('coincident_boundaries',positions.clone())):
        if phase=='coincident_boundaries':position[18:27]=position[:9]
        reference=SelfContactQuery(model,config,motion_budget=.01)
        expected=[]
        for kind in (9,10):
            pairs=reference._query_pairs(position,kind,200000)
            owners=reference._owners(kind,pairs)
            keep=torch.tensor([any(bool(mobile[i]) for i in row) for row in owners.tolist()],dtype=torch.bool)
            expected.append(pairs[keep])
        for method in ('chunked','kdtree'):
            query=SelfContactQuery(model,config,motion_budget=.01,broad_phase=method,responsive_particles=mobile)
            snapshot=query.snapshot(position)
            assert all(torch.equal(a,b) for a,b in zip(expected,snapshot.pairs))
            assert all(bool(mobile[owners].any(-1).all()) for owners in snapshot.owners)
            assert bool(snapshot.path_feasible(position))
            cases.append({'phase':phase,'broad_phase':method,'candidate_counts':list(map(len,snapshot.pairs)),
                          'ordered_pairs_match_independent_all_primitive_vertex_predicate':True})
            snapshots[phase]=snapshot
        if phase=='coincident_boundaries':
            try:reference.snapshot(position)
            except ValueError as error:assert 'positive separation' in str(error)
            else:raise AssertionError('Legacy strict geometry accepted intersecting boundary meshes')
    position=positions;full=SelfContactQuery(model,config,motion_budget=.01).snapshot(position)
    filtered=snapshots['separated_boundaries'];dtype=torch.float64;nodes=n+1
    x=torch.cat((position,position.new_zeros(1,3)))[None];q=x.new_zeros(1,nodes,4);q[...,3]=1
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x));com=x.new_zeros(nodes,3)
    material=lambda snapshot:state.x.new_full((len(snapshot.contacts.kind),),50.)
    def evaluate(snapshot):
        c=snapshot.contacts;k=material(snapshot)
        context=begin(c,state,com,1/120,k,k*0,k*0,.01)
        return rows(c,state,com,context)
    old=evaluate(full);new=evaluate(filtered)
    dof=torch.zeros(nodes,6,dtype=torch.bool);dof[:n,:3]=mobile[:,None]
    assert torch.equal(old['residual']*dof,new['residual']*dof)
    local=torch.eye(6,dtype=dtype)[None,None].repeat(1,nodes,1,1)
    basis=torch.eye(nodes*6,dtype=dtype).reshape(1,nodes,6,nodes*6)
    a=ContactMetric(local,[old['metric_term']],dof);b=ContactMetric(local,[new['metric_term']],dof)
    assert torch.equal(a(basis),b(basis)) and torch.equal(a.diagonal,b.diagonal)
    # Every retained boundary/mobile row keeps both reciprocal endpoint forces.
    lookup={tuple(owner):i for i,owner in enumerate(full.contacts.ports.owners.tolist())}
    kept=torch.tensor([lookup[tuple(owner)] for owner in filtered.contacts.ports.owners.tolist()])
    assert torch.equal(old['force'][:,kept],new['force'])
    boundary=(~mobile[filtered.contacts.ports.ids])&(filtered.contacts.ports.owners>=0)
    assert bool((new['force'].abs().sum()>0)) and bool(boundary.any())
    invalid=[];overlap=positions.clone();overlap[18:27]=overlap[:9]
    for label,mask,capacity in (
        ('responsive_overlap_still_rejected',torch.ones_like(mobile),200000),
        ('one_responsive_primitive_vertex_still_rejected',mobile|torch.tensor([i==0 for i in range(n)]),200000),
        ('complete_pair_capacity_overflow',mobile,1)):
        for method in ('chunked','kdtree'):
            try:SelfContactQuery(model,config,motion_budget=.01,broad_phase=method,responsive_particles=mask,max_rows=capacity).snapshot(overlap)
            except ValueError:invalid.append(label+'/'+method)
            else:raise AssertionError(label)
    for label,mask in (('mask_shape',mobile[:,None]),('mask_dtype',mobile.long()),('mask_device',mobile.to('meta'))):
        try:SelfContactQuery(model,config,motion_budget=.01,responsive_particles=mask)
        except ValueError:invalid.append(label)
        else:raise AssertionError(label)
    result={'status':'RESPONSIVE_SELF_PAIR_COMPLETENESS_MASKED_PHYSICS_AND_SCOPE_PASS','device':'cpu','cases':cases,
            'all_responsive_owner_primitive_pairs_retained':True,'masked_force_metric_operator_and_diagonal_bitexact':True,
            'every_retained_reciprocal_contact_force_unchanged':True,'invalid_cases_rejected':invalid,
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                      (ROOT/'src/wp_vbd/self_contact_query.py',ROOT/'src/wp_vbd/self_contact_spatial.py')},
            'scope':'Optional explicit response mask omits only pairs whose entire primitives have no response DOF. Prescribed surfaces remain colliders for all responsive particles. Their mutual separation and mutual reaction loads are outside this mode; responsive initial intersections still reject.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

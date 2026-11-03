"""Compare reciprocal self forces with fresh native directed candidate ownership.

This offline audit uses only native geometry queries and local force kernels.
It neither constructs a dynamics solver nor executes a learned prediction.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--reciprocal-native-topology',action='store_true',
                        help='Explicit offline counterfactual; preserve the original source comparison separately')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector
    from newton._src.solvers.vbd.particle_vbd_kernels import (
        accumulate_self_contact_force_and_hessian,NUM_THREADS_PER_COLLISION_PRIMITIVE,
    )
    from audit_elastic_rod_self_witnesses import source_rows
    from wp_vbd.elastic_rod_demo import build_asset
    from wp_vbd.elastic_rod_scene import export_model
    from wp_vbd.elastic_rod_data import convert
    from wp_vbd.reference_tape import read_tape,self_contact_arrays
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_refresh import contexts
    from wp_vbd.self_contact_rows import begin,rows
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No full VBD in candidate ownership audit')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No full VBD step in candidate ownership audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    tape=ROOT/'.local/elastic_rod_teacher_v225/default300';manifest=json.loads((tape/'manifest.json').read_text())
    asset,_=build_asset(newton,wp,**manifest['physical_parameters']);cfg=manifest['configuration'];dt=manifest['dt']
    scene=export_model(asset,cfg,manifest['id'],newton,dt,motion_budget=.02,full_surface=True)
    raw,_=next(read_tape(tape))
    start=convert(scene,*(raw['input__'+k] for k in ('particle_q','particle_qd','body_q','body_qd')))
    target=convert(scene,*(raw['output__'+k] for k in ('particle_q','particle_qd','body_q','body_qd')))
    query=SelfContactQuery(asset,cfg,motion_budget=.02);snapshot=query.snapshot(start.x[0,:asset.particle_count])
    own_keys=set((kind,int(a),int(b)) for kind,pairs in zip((9,10),snapshot.pairs) for a,b in pairs.tolist())
    native_filter=cfg['particle_external_edge_contact_filtering_map']
    if args.reciprocal_native_topology:
        native_filter={i:set(row) for i,row in enumerate(query.filter_sets[1]) if row}
    detector=TriMeshCollisionDetector(asset,init_collision_info=True,
        vertex_collision_buffer_pre_alloc=cfg['particle_vertex_contact_buffer_size'],
        edge_collision_buffer_pre_alloc=cfg['particle_edge_contact_buffer_size'],
        edge_edge_parallel_epsilon=cfg['particle_edge_parallel_epsilon'],
        topological_contact_filter_threshold=cfg['particle_topological_contact_filter_threshold'],
        external_vertex_triangle_filtering_map=cfg['particle_external_vertex_contact_filtering_map'],
        external_edge_edge_filtering_map=native_filter)
    contacts=snapshot.contacts
    material=[torch.full_like(contacts.margin,v) for v in (asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu)]
    context=begin(contacts,start,scene.body_com,dt,*material,cfg['friction_epsilon'])
    positions=[(f'teacher_fraction_{a}',start.x+(target.x-start.x)*a) for a in (0.,.25,.5,.75,1.)]
    for label,path in [('frozen_NN_first_output','reports/elastic_rod_v223/native_300frames_cpu.npz'),
                       ('refreshed_NN_first_output','reports/elastic_rod_geometry_v230/native_first20_cpu.npz')]:
        with np.load(ROOT/path,allow_pickle=False) as data:
            x=start.x.clone();x[0,:asset.particle_count]=torch.from_numpy(data['particle_q'][1].astype(float))
            positions.append((label,x))
    groups={'all':np.arange(asset.particle_count),'softbody':np.unique(asset.tet_indices.numpy())}
    groups['cloth']=np.setdiff1d(groups['all'],groups['softbody'])
    observations=[]
    with torch.no_grad():
        for label,x in positions:
            native_x=wp.array(x[0,:asset.particle_count].numpy(),dtype=wp.vec3,device='cpu')
            detector.refit(native_x)
            detector.vertex_triangle_collision_detection(query.margin+query.gap,
                min_query_radius=query.rest_radius,min_distance_filtering_ref_pos=asset.particle_q)
            detector.edge_edge_collision_detection(query.margin+query.gap,
                min_query_radius=query.rest_radius,min_distance_filtering_ref_pos=asset.particle_q)
            native=self_contact_arrays(SimpleNamespace(trimesh_collision_info=detector.collision_info))
            vf=set(tuple(int(v) for v in pair) for pair in native['vertex_colliding_triangles'])
            ee=set(tuple(int(v) for v in pair) for pair in native['edge_colliding_edges'])
            native_keys=set((9,a,b) for a,b in vf)|set((10,min(a,b),max(a,b)) for a,b in ee)
            union=sorted(own_keys|native_keys)
            kind=torch.tensor([k for k,a,b in union],dtype=torch.long)
            owner=torch.stack([query._owners(k,torch.tensor([[a,b]],dtype=torch.long))[0] for k,a,b in union])
            mask=torch.tensor([[((a,b) in vf)]*4 if k==9 else [(a,b) in ee]*2+[(b,a) in ee]*2
                               for k,a,b in union],dtype=torch.bool)
            n=len(union);triangles=owner[:,:3].int().numpy();edges=np.full((2*n,4),-1,np.int32)
            edges[0::2,2:]=owner[:,:2].numpy();edges[1::2,2:]=owner[:,2:].numpy()
            force=wp.zeros((n,4),dtype=wp.vec3,device='cpu');weights=wp.zeros((n,2,4),dtype=float,device='cpu');normal=wp.zeros(n,dtype=wp.vec3,device='cpu')
            wp.launch(source_rows,(n,4),inputs=[wp.array(kind.int().numpy(),dtype=int),wp.array(owner.int().numpy(),dtype=int),
                native_x,wp.array(start.x[0,:asset.particle_count].numpy(),dtype=wp.vec3),
                wp.array(triangles,dtype=int),wp.array(edges,dtype=int),query.margin,asset.soft_contact_ke,
                asset.soft_contact_kd,asset.soft_contact_mu,cfg['friction_epsilon'],dt,cfg['particle_edge_parallel_epsilon']],
                outputs=[force,weights,normal],device='cpu')
            raw_force=torch.from_numpy(force.numpy().astype(float))
            directed=raw_force*mask[...,None]
            assemble=lambda f:x.new_zeros(scene.n,3).index_add(0,owner.flatten(),f.flatten(0,1))
            canonical_reconstruction=assemble(directed)
            # Native EE evaluates e1->e2 and e2->e1 independently. Parallel
            # closest-point ties need not select the same material witnesses.
            reverse_owner=torch.where((kind==10)[:,None],owner[:,[2,3,0,1]],owner)
            reverse_edges=np.full((2*n,4),-1,np.int32)
            reverse_edges[0::2,2:]=reverse_owner[:,:2].numpy();reverse_edges[1::2,2:]=reverse_owner[:,2:].numpy()
            reverse_force=wp.zeros((n,4),dtype=wp.vec3,device='cpu')
            wp.launch(source_rows,(n,4),inputs=[wp.array(kind.int().numpy(),dtype=int),wp.array(reverse_owner.int().numpy(),dtype=int),
                native_x,wp.array(start.x[0,:asset.particle_count].numpy(),dtype=wp.vec3),
                wp.array(triangles,dtype=int),wp.array(reverse_edges,dtype=int),query.margin,asset.soft_contact_ke,
                asset.soft_contact_kd,asset.soft_contact_mu,cfg['friction_epsilon'],dt,cfg['particle_edge_parallel_epsilon']],
                outputs=[reverse_force,weights,normal],device='cpu')
            reverse_force=torch.from_numpy(reverse_force.numpy().astype(float))
            directed[:,2:]=torch.where((kind==10)[:,None,None],reverse_force[:,:2]*mask[:,2:,None],directed[:,2:])
            reconstructed_native=assemble(directed)
            accumulated=wp.zeros(asset.particle_count,dtype=wp.vec3,device='cpu')
            hessian=wp.zeros(asset.particle_count,dtype=wp.mat33,device='cpu')
            previous=wp.array(start.x[0,:asset.particle_count].numpy(),dtype=wp.vec3,device='cpu')
            colors=np.unique(asset.particle_colors.numpy());assert np.all(colors>=0)
            for color in colors:
                wp.launch(accumulate_self_contact_force_and_hessian,
                    max(asset.particle_count,asset.edge_count)*NUM_THREADS_PER_COLLISION_PRIMITIVE,
                    inputs=[dt,int(color),previous,native_x,asset.particle_colors,asset.tri_indices,
                        asset.edge_indices,detector.collision_info,query.margin,asset.soft_contact_ke,
                        asset.soft_contact_kd,asset.soft_contact_mu,cfg['friction_epsilon'],cfg['particle_edge_parallel_epsilon']],
                    outputs=[accumulated,hessian],device='cpu')
            native_force=x.new_zeros(scene.n,3)
            native_force[:asset.particle_count]=torch.from_numpy(accumulated.numpy().astype(float))
            assembly_error=float((native_force-reconstructed_native).norm()/native_force.norm().clamp_min(1e-30))
            assert assembly_error<1e-5,(label,assembly_error)
            own_mask=torch.tensor([key in own_keys for key in union])
            same_native_law=assemble(raw_force*own_mask[:,None,None])
            state=State(x,start.q,start.v,start.omega)
            live,_,live_context,_=contexts(contacts,state,scene.body_com,context,start)
            own_force=-rows(live,state,scene.body_com,live_context)['residual'][0,:,:3]
            constitutive_difference=float((own_force-same_native_law).norm()/same_native_law.norm().clamp_min(1e-30))
            assert constitutive_difference<1e-4,(label,constitutive_difference)
            active=raw_force.norm(dim=-1).sum(-1)>1e-12
            partial=mask.any(-1)&~mask.all(-1)
            missing=active&mask.any(-1)&~own_mask
            families={}
            for family,ids in groups.items():
                actual=own_force[ids];reference=native_force[ids];difference=actual-reference
                families[family]={'relative_force_error':float(difference.norm()/reference.norm().clamp_min(1e-30)),
                    'net_native_force_N':reference.sum(0).tolist(),'net_own_force_N':actual.sum(0).tolist(),
                    'maximum_force_difference_N':float(difference.abs().max())}
            observations.append({'pose':label,'native_VF_pairs':len(vf),'native_directed_EE_pairs':len(ee),
                'actual_native_accumulator_vs_local_ownership_relative_error':assembly_error,
                'independent_reverse_witness_effect_relative_force':float((native_force-canonical_reconstruction).norm()/native_force.norm().clamp_min(1e-30)),
                'native_active_one_sided_EE_pairs':int((active&partial).sum()),
                'source_active_pairs_excluded_by_reciprocal_scope':int(missing.sum()),
                'excluded_active_pairs':[union[i] for i in torch.where(missing)[0].tolist()],
                'own_vs_same_candidates_native_law_relative_error':constitutive_difference,'families':families})
    assert calls=={'construct':0,'step':0}
    result={'status':'NATIVE_DIRECTED_VERSUS_RECIPROCAL_SELF_ASSEMBLY_MEASURED',
        'native_topology_policy':'explicit_reciprocal_union_counterfactual' if args.reciprocal_native_topology else 'original_source_directional_filters',
        'own_complete_candidate_rows':len(own_keys),'native_geometry_queries':len(positions),
        'source_topology_asymmetric_EE_pairs':len(query.topology_asymmetric_pairs),'observations':observations,
        'full_vbd_calls':calls,'neural_predictions':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_kernel_wrapper_sha256':hashlib.sha256((ROOT/'scripts/audit_elastic_rod_self_witnesses.py').read_bytes()).hexdigest(),
        'scope':'Fresh pinned native geometry query and actual directed force ownership compared with current reciprocal physical contract. Pure local force audit, not dynamics, source convergence or complete learned quality. Native contact buffers and teacher poses are offline observations only.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'native_topology_policy':result['native_topology_policy'],
        'observations':[{'pose':r['pose'],'one_sided':r['native_active_one_sided_EE_pairs'],
                         'relative_force_errors':{k:v['relative_force_error'] for k,v in r['families'].items()}}
                        for r in observations]},indent=2))


if __name__=='__main__':main()

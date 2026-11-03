"""Compare frozen and refreshed self witnesses with pinned native row forces."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']

import warp as wp
from newton._src.geometry.kernels import triangle_closest_point
from newton._src.solvers.vbd.particle_vbd_kernels import (
    evaluate_edge_edge_contact,evaluate_vertex_triangle_collision_force_hessian,
)


@wp.kernel
def source_rows(kind:wp.array[int],owners:wp.array2d[int],position:wp.array[wp.vec3],previous:wp.array[wp.vec3],
                triangles:wp.array2d[int],edges:wp.array2d[int],margin:float,ke:float,kd:float,mu:float,
                epsilon:float,dt:float,parallel:float,force:wp.array2d[wp.vec3],
                weights:wp.array3d[float],normal:wp.array[wp.vec3]):
    row,slot=wp.tid()
    if kind[row]==9:
        f,h=evaluate_vertex_triangle_collision_force_hessian(owners[row,3],slot,row,position,previous,
            triangles,margin,ke,kd,mu,epsilon,dt)
        if slot==0:
            p,bary,feature=triangle_closest_point(position[owners[row,0]],position[owners[row,1]],
                                                position[owners[row,2]],position[owners[row,3]])
            normal[row]=wp.normalize(position[owners[row,3]]-p)
            for s in range(3):weights[row,0,s]=bary[s]
            weights[row,1,3]=1.0
    else:
        f,h=evaluate_edge_edge_contact(owners[row,slot],slot,2*row,2*row+1,position,previous,edges,
            margin,ke,kd,mu,epsilon,dt,parallel)
        if slot==0:
            st=wp.closest_point_edge_edge(position[owners[row,0]],position[owners[row,1]],
                                          position[owners[row,2]],position[owners[row,3]],parallel)
            a=position[owners[row,0]]+st[0]*(position[owners[row,1]]-position[owners[row,0]])
            b=position[owners[row,2]]+st[1]*(position[owners[row,3]]-position[owners[row,2]])
            normal[row]=wp.normalize(b-a)
            weights[row,0,0]=1.0-st[0];weights[row,0,1]=st[0]
            weights[row,1,2]=1.0-st[1];weights[row,1,3]=st[1]
    force[row,slot]=f


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import newton
    from wp_vbd.elastic_rod_demo import build_asset
    from wp_vbd.elastic_rod_scene import export_model
    from wp_vbd.elastic_rod_data import convert
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge
    from wp_vbd.self_contact_rows import SelfPointContacts,begin,rows
    from wp_vbd.self_contact_refresh import contexts,merit as refreshed_merit
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in local force audit')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in local force audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    tape=ROOT/'.local/elastic_rod_teacher_v225/default300';manifest=json.loads((tape/'manifest.json').read_text())
    asset,_=build_asset(newton,wp,**manifest['physical_parameters']);cfg=manifest['configuration'];dt=manifest['dt']
    scene=export_model(asset,cfg,manifest['id'],newton,dt,motion_budget=.02,full_surface=True)
    raw,_=next(read_tape(tape))
    start=convert(scene,*(raw['input__'+k] for k in ('particle_q','particle_qd','body_q','body_qd')))
    target=convert(scene,*(raw['output__'+k] for k in ('particle_q','particle_qd','body_q','body_qd')))
    query=SelfContactQuery(asset,cfg,motion_budget=.02);snapshot=query.snapshot(start.x[0,:asset.particle_count])
    contacts=snapshot.contacts;owners=contacts.ports.owners;n=len(owners)
    triangles=owners[:,:3].int().numpy();edges=np.full((2*n,4),-1,np.int32)
    edges[0::2,2:]=owners[:,:2].numpy();edges[1::2,2:]=owners[:,2:].numpy()
    material=[torch.full((n,),v,dtype=torch.float64) for v in (asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu)]
    def port(weights,normal):
        normal=normal/normal.norm(dim=-1,keepdim=True)
        return SelfPointContacts(PointPorts(owners,weights,contacts.ports.rigid,contacts.ports.local_points,
            contacts.ports.body_mask),normal,contacts.margin,contacts.kind)
    def evaluated(c,state):
        ctx=begin(c,start,scene.body_com,dt,*material,cfg['friction_epsilon'])
        return rows(c,state,scene.body_com,ctx)
    original_context=begin(contacts,start,scene.body_com,dt,*material,cfg['friction_epsilon'])
    outcomes=[]
    positions=[(f'teacher_fraction_{a}',start.x+(target.x-start.x)*a) for a in (0.,.25,.5,.75,1.)]
    with np.load(ROOT/'reports/elastic_rod_v223/native_300frames_cpu.npz',allow_pickle=False) as data:
        current=start.x.clone();current[0,:asset.particle_count]=torch.from_numpy(data['particle_q'][1].astype(float))
        positions.append(('independent_NN_first_output',current))
    with torch.no_grad():
        for label,x in positions:
            state=State(x,start.q,start.v,start.omega)
            force=wp.zeros((n,4),dtype=wp.vec3,device='cpu');weights=wp.zeros((n,2,4),dtype=float,device='cpu');normal=wp.zeros(n,dtype=wp.vec3,device='cpu')
            wp.launch(source_rows,(n,4),inputs=[wp.array(contacts.kind.int().numpy(),dtype=int),wp.array(owners.int().numpy(),dtype=int),
                wp.array(x[0,:asset.particle_count].numpy(),dtype=wp.vec3),wp.array(start.x[0,:asset.particle_count].numpy(),dtype=wp.vec3),
                wp.array(triangles,dtype=int),wp.array(edges,dtype=int),query.margin,asset.soft_contact_ke,asset.soft_contact_kd,
                asset.soft_contact_mu,cfg['friction_epsilon'],dt,cfg['particle_edge_parallel_epsilon']],outputs=[force,weights,normal],device='cpu')
            reference=torch.from_numpy(force.numpy().astype(float))
            reference_sum=x.new_zeros(scene.n,3).index_add(0,owners.flatten(),reference.flatten(0,1))
            pieces=[vertex_face(x[0,owners[contacts.kind==9]]),edge_edge(x[0,owners[contacts.kind==10]])]
            refreshed=port(torch.cat([g.weights for g in pieces]),torch.cat([g.normal for g in pieces]))
            native_witness=port(torch.from_numpy(weights.numpy()),torch.from_numpy(normal.numpy().astype(float)))
            row={'pose':label,'source_force_norm_N':float(reference_sum.norm()),'variants':{}}
            for name,c in [('frozen_query',contacts),('refreshed_F64',refreshed),('native_current_witness',native_witness)]:
                result=evaluated(c,state);actual=-result['residual'][0,:,:3]
                difference=actual-reference_sum
                row['variants'][name]={'maximum_assembled_force_difference_N':float(difference.abs().max()),
                    'relative_assembled_force_error':float(difference.norm()/reference_sum.norm().clamp_min(1e-30)),
                    'maximum_row_distance_vs_refreshed_F64_m':float((result['distance']-refreshed.geometry(state,scene.body_com,jacobian=False)[-1]).abs().max())}
            live,frozen,live_context,merit_context=contexts(contacts,state,scene.body_com,original_context,start)
            actual_rows=rows(live,state,scene.body_com,live_context)
            actual_rows.update(frozen_geometry=frozen,merit_context=merit_context)
            difference=-actual_rows['residual'][0,:,:3]-reference_sum
            relative=float(difference.norm()/reference_sum.norm().clamp_min(1e-30))
            assert relative<1e-4,(label,relative)
            with torch.enable_grad():
                increment=torch.zeros_like(state.x,requires_grad=True)
                trial=State(state.x+increment,state.q,state.v,state.omega)
                energy=refreshed_merit(contacts,trial,scene.body_com,original_context,actual_rows).sum()
                derivative,=torch.autograd.grad(energy,increment)
            gradient_error=float((derivative-actual_rows['residual'][...,:3]).abs().max())
            scale=max(1.,float(actual_rows['residual'].abs().max()))
            assert gradient_error<1e-8*scale,(label,gradient_error,scale)
            row['variants']['production_refresh']={'maximum_assembled_force_difference_N':float(difference.abs().max()),
                'relative_assembled_force_error':relative,'merit_gradient_maximum_error_N':gradient_error,
                'metric_ports_detached':not live.metric_ports.weights.requires_grad}
            outcomes.append(row)
    assert calls=={'construct':0,'step':0}
    result={'status':'SAME_COMPLETE_CANDIDATES_NATIVE_SELF_WITNESS_FORCE_DIFFERENCES_MEASURED',
        'candidate_rows':n,'cases':outcomes,'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Pinned local source force functions on one fixed complete primitive-pair set. Actual initial/first-output poses and interpolants; no dynamics solver or NN execution. Separates frozen geometry from constitutive differences, not global source candidate ownership or complete quality.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

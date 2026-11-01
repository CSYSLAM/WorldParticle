"""Pinned CPU kernels versus the model on actual nonlinear reference cells."""
import hashlib
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_volumetric_neo_hookean_force_and_hessian as tet
from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_neo_hookean_membrane_force_hessian as tri
from wp_vbd.physics import elastic_nodes
from wp_vbd.material_damping import damping_system


@wp.kernel
def reference(old:wp.array[wp.vec3],pos:wp.array[wp.vec3],ids:wp.array2d[int],dm3:wp.array[wp.mat33],dm2:wp.array[wp.mat22],area:wp.array[float],material:wp.array2d[float],arity:int,dt:float,force:wp.array[wp.vec3],blocks:wp.array[wp.mat33]):
    index=wp.tid();row=index//arity;slot=index%arity
    f=wp.vec3(0.0);h=wp.mat33(0.0)
    if arity==4:f,h=tet(row,slot,old,pos,ids,dm3[row],material[row,0],material[row,1],material[row,2],dt)
    else:f,h=tri(row,slot,pos,old,ids,dm2[row],area[row],material[row,0],material[row,1],material[row,2],dt)
    force[index]=f;blocks[index]=h


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--measure-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    results=[]
    for family,budget in (('softbody',512),('cloth',2048)):
        path=ROOT/'.local/shared_multitype_reference_v20'/f'{family}_train_{budget}.npz'
        with np.load(path) as archive:data={key:archive[key] for key in archive.files}
        metadata=json.loads(str(data['metadata']));key='tets' if family=='softbody' else 'triangles';arity=4 if key=='tets' else 3
        selected=np.linspace(0,len(data[key])-1,32,dtype=int);original_ids=data[key][selected]
        material=data['tet_material' if arity==4 else 'tri_material'][selected,:3].copy()
        def tensor(value,dtype=torch.float64):return torch.as_tensor(np.asarray(value).copy(),dtype=dtype)
        ids=np.arange(len(selected)*arity,dtype=np.int32).reshape(-1,arity)
        for step in (0,60,600,1200):
            pos=data['x'][step,original_ids].reshape(-1,3).copy();old=data['x'][max(step-1,0),original_ids].reshape(-1,3).copy()
            dm3=data['tet_Dm'][selected] if arity==4 else np.zeros((len(selected),3,3),np.float32)
            dm2=data['tri_Dm'][selected] if arity==3 else np.zeros((len(selected),2,2),np.float32)
            area=data['tri_area'][selected] if arity==3 else np.zeros(len(selected),np.float32)
            force=wp.zeros(len(pos),dtype=wp.vec3,device='cpu');blocks=wp.zeros(len(pos),dtype=wp.mat33,device='cpu')
            wp.launch(reference,len(pos),[wp.array(old,dtype=wp.vec3),wp.array(pos,dtype=wp.vec3),wp.array(ids,dtype=int),wp.array(dm3,dtype=wp.mat33),wp.array(dm2,dtype=wp.mat22),wp.array(area,dtype=float),wp.array(material,dtype=float),arity,metadata['dt'],force,blocks],device='cpu')
            values={'tets':tensor(ids if arity==4 else np.empty((0,4)),torch.long),'triangles':tensor(ids if arity==3 else np.empty((0,3)),torch.long),'bend_edges':tensor(np.empty((0,4)),torch.long)}
            values.update(tet_Dm=tensor(dm3),tet_material=tensor(material),tet_volume=1/(6*torch.linalg.det(tensor(dm3))) if arity==4 else tensor([]),tri_Dm=tensor(dm2),tri_material=tensor(material),tri_area=tensor(area),bend_material=tensor(np.empty((0,2))),bend_length=tensor([]),bend_angle=tensor([]))
            scene=SimpleNamespace(values=values,**values,n=len(pos),bending_indices=tensor([],torch.long),material_damping_flags=(arity==4 and bool((material[:,2]>0).any()),arity==3 and bool((material[:,2]>0).any()),False))
            x=tensor(pos)[None];previous=tensor(old)[None]
            gradient,diagonal=elastic_nodes(scene,x);dg,dh,_=damping_system(scene,x,previous,metadata['dt']);gradient+=dg;diagonal+=dh
            difference=gradient[0]+tensor(force.numpy());block_error=float((diagonal[0]-tensor(blocks.numpy())).abs().max()/diagonal.abs().max().clamp_min(1))
            mass=tensor(data['mass'][original_ids].reshape(-1));mobile=tensor(data['movable'][original_ids].reshape(-1),torch.bool)
            equivalent=difference[mobile].norm(dim=-1)*metadata['dt']**2/(mass[mobile]*float(data['reference_length']))
            position_error=float(equivalent.max());within=position_error<1e-5 and block_error<1e-4
            local=diagonal[0]+torch.diag_embed((mass/metadata['dt']**2)[:,None].expand(-1,3))
            local_error=float(torch.linalg.solve(local,difference[...,None])[mobile].norm(dim=(-2,-1)).max()/float(data['reference_length']))
            results.append({'family':family,'step':step,'cells':len(selected),'maximum_force_difference_N':float(difference.abs().max()),'force_difference_as_inertial_position_over_L':position_error,'relative_self_block_error':block_error,'within_original_limits':within,'local_metric_inverse_force_difference_over_L_diagnostic_only':local_error})
            if not args.measure_only:assert within,(family,step,position_error,block_error)
    report={'status':'PASS' if all(row['within_original_limits'] for row in results) else 'FAIL_ORIGINAL_INERTIAL_FORCE_BAND','checks':results,'limits':{'force_error_as_inertial_position_over_L':1e-5,'relative_self_block':1e-4},'newton_sha':'25298aea1691e060c86f95e8d2b773c898c006d3','source_files':{family:hashlib.sha256((ROOT/'.local/shared_multitype_reference_v20'/f'{family}_train_{budget}.npz').read_bytes()).hexdigest() for family,budget in (('softbody',512),('cloth',2048))},'scope':'Actual tet/membrane cells, conservative force plus objective damping and self blocks. Keep original inertial-band failures. Local inverse-metric diagnostics do not redefine that gate or certify full P1; bending, contacts and full trajectory accuracy remain separate.'}
    path=ROOT/'reports/shared_hierarchy_v20/material_rows.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

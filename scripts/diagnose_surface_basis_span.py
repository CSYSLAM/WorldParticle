"""Measure the actual material readout span on free training cloth nodes.

An unrestricted coefficient projection is an expressivity upper bound,
not a task certificate. No encoder, optimizer or dynamics are executed.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sources',nargs='+',help='Explicit training sources, including independently labeled own states')
    p.add_argument('--budget-factor',type=float,default=6.)
    p.add_argument('--velocity-budget-factor',type=float,default=1.)
    a=p.parse_args()
    if not 1<=a.budget_factor<=8 or not 1<=a.velocity_budget_factor<=8:
        p.error('Use the actual configured material and velocity budget factors within1..8')
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    from train_surface_consolidation import Files
    torch.set_num_threads(1);files=Files()
    manifest=json.loads(a.manifest.read_text());stats=collections.defaultdict(lambda:collections.Counter())
    if manifest['status']!='COMPLETE':raise ValueError('Complete source manifest required')
    selected=set(a.sources or {'own_held03_native',*(f'grasp_{i:02d}' for i in range(6))})
    observed=set();distributions=collections.defaultdict(lambda:collections.defaultdict(list))
    with torch.no_grad():
        for source in manifest['sources']:
            if source['source_id'] not in selected:continue
            if source['group']!='grasp' or source['mode']!='contact':raise ValueError('Audited material contact sources required')
            data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            for record in encoded['records']:
                if record['split']!='training':raise ValueError('Held-out sources cannot be used for material capacity diagnostics')
                sample=data['samples'][record['locator']['sample_index']];frame=sample['frame']
                if frame['provenance']['time_start']<2:continue
                batch=pack_graphs([frame],'cpu');scene=batch.scene
                contact,_,seed_velocity=restore(scene,sample['contact_packet'])
                output_ids=torch.where((scene.kind==1)&scene.movable)[0]
                ids,_,_,_,_,outputs=Decoder.graph(scene,output_ids)
                flags=Decoder.contact_flags(scene,batch.seed,contact)[:,ids].to(batch.features.nodes)
                _,_,normal=Decoder.normal_context(scene,batch.seed,batch.start,batch.features,ids,flags,contact)
                unit=lambda v:v/(v.square().sum(-1,keepdim=True)+1e-10).sqrt()
                basis=torch.cat((unit(batch.features.polar[:,output_ids]),
                    unit(batch.features.material_directions[:,output_ids]),normal[:,outputs]),-2)
                _,outer=Decoder.contact_neighborhood(scene,batch.seed,contact,output_ids,2,
                    outer_ring=True,minimum_depth=-.004)
                free=~outer
                if not free.any():continue
                observed.add(source['source_id'])
                u,s,vh=torch.linalg.svd(basis.transpose(-1,-2),full_matrices=False)
                need=batch.target.v[:,output_ids]-seed_velocity[:,output_ids,:3]
                supported=s>1e-6
                projected=(u*((u*need[...,None]).sum(-2)*supported)[...,None,:]).sum(-1)
                error=(need-projected).square().sum(-1)
                energy=need.square().sum(-1)
                name=source['source_id'] if a.sources else ('native_continuous' if source['source_id'].startswith('grasp_') else 'own_held')
                row=stats[name];row['queries']+=1;row['free_nodes']+=int(free.sum())
                row['target_energy']+=float(energy[free].sum());row['outside_span_energy']+=float(error[free].sum())
                for rank in range(4):row['rank'+str(rank)]+=int(((supported.sum(-1)==rank)&free).sum())
                # Full rank alone says nothing about a bounded tanh readout.
                # Invert its actual radial map to obtain a minimum-L2
                # coefficient requirement for ONE entire material field.
                # This omits the legacy velocity prior/contact map and is
                # therefore not a feasibility verdict on the whole solver.
                h=frame['dt'];gravity=scene.gravity.norm(dim=-1)
                if gravity.ndim==1 and len(gravity)==scene.n:gravity=gravity[output_ids]
                elif gravity.ndim==2 and gravity.shape[-1]==scene.n:gravity=gravity[:,output_ids]
                if gravity.ndim:gravity=gravity[...,None]
                scale=(seed_velocity[:,output_ids,:3]-batch.start.v[:,output_ids]).norm(dim=-1,keepdim=True)
                length=scene.length
                if isinstance(length,torch.Tensor) and length.ndim:
                    if length.shape[0]==scene.n:
                        length=length[output_ids]
                        if length.ndim==1:length=length[...,None]
                    elif length.ndim==3 and length.shape[1]==scene.n:length=length[:,output_ids]
                limit=a.budget_factor*a.velocity_budget_factor*(scale+gravity*h+1e-6*length/h)
                magnitude=need.norm(dim=-1,keepdim=True)
                below=magnitude[...,0]<limit[...,0]
                raw=need/(limit-magnitude).clamp_min(1e-12)
                coordinates=(u*raw[...,None]).sum(-2)/s.clamp_min(1e-12)
                coefficients=(vh.transpose(-1,-2)*coordinates[...,None,:]).sum(-1)
                norms=coefficients.norm(dim=-1)
                eligible=free&below
                row['target_exceeds_material_radial_budget']+=int((free&~below).sum())
                row['single_field_l2_necessary_bound_failures']+=int(((norms>math.sqrt(10))&eligible).sum())
                row['six_fields_l2_necessary_bound_failures']+=int(((norms>6*math.sqrt(10))&eligible).sum())
                distributions[name]['smallest_basis_singular_value'].append(s[..., -1][free])
                if bool(eligible.any()):
                    distributions[name]['minimum_radial_coefficient_l2'].append(norms[eligible])
                # A complete signed material normal reveals whether the
                # current two projected normals vanish in a planar limit.
                faces=scene.triangles;points=batch.seed.x[:,faces]
                area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
                n=torch.zeros_like(batch.seed.x).index_add(1,faces.flatten(),area[:,:,None].expand(-1,-1,3,-1).flatten(1,2))[:,output_ids]
                n=torch.nn.functional.normalize(n,dim=-1,eps=1e-12)
                complete=torch.cat((basis,n[:,:,None]),-2)
                cu,cs,_=torch.linalg.svd(complete.transpose(-1,-2),full_matrices=False)
                cp=(cu*((cu*need[...,None]).sum(-2)*(cs>1e-6))[...,None,:]).sum(-1)
                row['outside_span_with_normal']+=float((need-cp).square().sum(-1)[free].sum())
    if a.sources and observed!=selected:raise ValueError('Every requested training source needs actual held queries')
    result={name:{**dict(row),
        'outside_span_energy_fraction':row['outside_span_energy']/max(row['target_energy'],1e-30),
        'outside_span_with_normal_fraction':row['outside_span_with_normal']/max(row['target_energy'],1e-30)}
        for name,row in stats.items()}
    for name,values in distributions.items():
        result[name]['distributions']={key:dict(zip(('minimum','median','p95','maximum'),
            torch.quantile(torch.cat(parts).double(),torch.tensor([0.,.5,.95,1.],dtype=torch.float64)).tolist()))
            for key,parts in values.items()}
    report=dict(status='DIAGNOSTIC_COMPLETE',split='training',held_out_used=False,
        budget_factor=a.budget_factor,velocity_budget_factor=a.velocity_budget_factor,
        bounded_scope='Necessary coefficient-size conditions for the material field only; excludes legacy prior and contact filtering',
        measurements=result,encoder_calls=0,native_calls=0,optimizer_updates=0,scope=__doc__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

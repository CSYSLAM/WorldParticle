"""Check constitutive material descriptors under length/mass/time unit changes."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    from wp_vbd.surface_material_features import normalized_material
    torch.set_num_threads(1)
    rows=[]
    for length,mass,time in ((1.,1.,1.),(2.,1.,1.),(.5,3.,2.)):
        rest=torch.tensor([[0.,.01,0.],[0.,-.01,0.],[0.,0.,0.],[.01,0.,0.]],dtype=torch.float64)*length
        triangles=torch.tensor([[0,2,3],[1,3,2]])
        edges=rest[triangles[:,1:]]-rest[triangles[:,:1]]
        # This test asset's local rest chart, as stored by the Native builder.
        dm=torch.linalg.inv(torch.linalg.cholesky(edges@edges.transpose(-1,-2)).transpose(-1,-2))
        dt=.005*time
        membrane=torch.tensor([700.*mass/time**2,700.*mass/time**2,.004*mass/time],dtype=torch.float64)
        bending=torch.tensor([.00007*mass*length/time**2,.000008*mass*length/time],dtype=torch.float64)
        material=torch.zeros(1,3,9,dtype=torch.float64)
        material[0,:2,:3]=torch.log1p(membrane*dt**2)/10
        material[0,2,:2]=torch.log1p(bending*dt**2)/10
        scene=SimpleNamespace(n=4,mass=torch.full((4,),.0001*mass,dtype=torch.float64),rest_x=rest,
            kind=torch.ones(4,dtype=torch.long),triangles=triangles,tri_Dm=dm,
            layout=SimpleNamespace(relation_kind=torch.tensor([1,1,2]),
                incidence=torch.tensor([[0,2,3,-1],[1,3,2,-1],[0,1,2,3]])))
        features=SimpleNamespace(material=material)
        legacy=normalized_material(scene,features,dt).clone()
        physical=normalized_material(scene,features,dt,version=2).clone()
        assert torch.equal(legacy,normalized_material(scene,features,dt)), 'Version2 changed the legacy cache'
        # Change only the initial geometric reference, retaining the actual
        # constitutive metric. Material inputs must not acquire strain here.
        scene.rest_x[3,0]*=1.7
        assert torch.equal(physical,normalized_material(scene,features,dt,version=2))
        rows.append(dict(unit_scales=[length,mass,time],legacy=legacy.tolist(),physical=physical.tolist()))
    reference=torch.tensor(rows[0]['physical'])
    for row in rows[1:]:
        assert torch.allclose(torch.tensor(row['physical']),reference,rtol=1e-6,atol=1e-9)
    assert rows[0]['legacy']!=rows[1]['legacy'], 'The diagnostic should expose the old length gauge'
    result=dict(status='PASS',cases=rows,legacy_cache_unchanged=True,
        physical_material_units_invariant=True,independent_of_deformed_initial_reference=True,
        native_calls=0,encoder_calls=0,optimizer_updates=0,
        scope='Version2 descriptors only. Model migration and autonomous tasks are separate gates.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: material units, immutable constitutive rest lengths, legacy cache compatibility')


if __name__=='__main__':main()

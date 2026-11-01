"""Check whether moving the coordinate origin changes shared contact inference."""
from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from wp_vbd.data import State
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.rigid_contact_scene import RigidContactScene
from verify_rigid_contact_integration import fixture


def main():
    torch.set_num_threads(1)
    checkpoint=ROOT/'checkpoints/shared_contact_suite_v23/shared_coverage.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    base,start,contacts=fixture()
    def prepared(translation):
        values={key:value.detach().numpy().copy() for key,value in base.values.items()}
        values['rest_pose'][:,:3]+=translation.numpy()
        scene=RigidContactScene(values,copy.deepcopy(base.metadata),'cpu')
        x=start.x+translation*base.movable[None,:,None]
        state=State(x,start.q,start.v,start.omega)
        points=contacts.points+translation*(contacts.owners==base.world)[...,None]
        scene.candidates=replace(contacts,points=points)
        scene.geometry_oracle=SimpleNamespace(motion=lambda a,b:(torch.ones(len(a.x),dtype=torch.bool),(b.x-a.x).norm(dim=-1)))
        return scene,state
    output=[]
    with torch.no_grad():
        reference={}
        for learned in (False,True):
            scene,state=prepared(torch.zeros(3,dtype=torch.float64));reference[learned]=model(scene,state,1/300,learned=learned)[0]
        for magnitude in (1.,10.,100.):
            translation=torch.tensor([magnitude,-.7*magnitude,.3*magnitude],dtype=torch.float64)
            values={}
            for learned in (False,True):
                scene,state=prepared(translation);predicted,diagnostic=model(scene,state,1/300,learned=learned)
                assert bool(diagnostic['accepted'].all())
                error={key:float((getattr(predicted,key)-(translation*base.movable[None,:,None] if key=='x' else 0)-getattr(reference[learned],key)).abs().max())*(1/300 if key in ('v','omega') else 1.) for key in ('x','q','v','omega')}
                values['learned' if learned else 'physical_control']=error
            output.append({'translation':translation.tolist(),'scaled_errors':values})
    maximum=max(max(row['scaled_errors']['learned'].values()) for row in output)
    control=max(max(row['scaled_errors']['physical_control'].values()) for row in output)
    report={'status':'OBSERVED_ORIGIN_DEPENDENCE' if maximum>1e-9 else 'NO_ORIGIN_DEPENDENCE_IN_FIXTURE','maximum_scaled_learned_error':maximum,'maximum_scaled_physical_control_error':control,'results':output,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'scope':'Identical contact geometry, physical parameters and initial motion under a global translation. World contact points move; the universal fixed world DOF stays at zero. Diagnostic for coordinate leakage through the neural codec, not a new training admission or full scene accuracy claim.'}
    target=ROOT/'reports/shared_contact_suite_v23/origin_probe.json';target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

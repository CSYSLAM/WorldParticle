"""Check cross-object incidence, energy and reaction before coupled training."""

import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(ROOT/'src'))

import torch

from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.mixed_experiment import configure,load_sample,select
from wp_vbd.mixed_physics import attachment_system
from wp_vbd.mixed_state import MixedScene


def main():
    config=json.loads((ROOT/'configs/mixed_coupled_v3.json').read_text());configure(config);sys.modules['newton']=None
    scene,states=load_sample(ROOT/config['data_dir']/'mixed_00.npz')
    pairs=scene.attachments
    assert len(pairs)==2
    assert bool((scene.object_id[pairs[:,0]]!=scene.object_id[pairs[:,1]]).all())
    assert bool((scene.interaction_id[pairs[:,0]]==scene.interaction_id[pairs[:,1]]).all())
    assert len(scene.interaction_entities)==len(scene.object_entities)-1
    current=select(states,slice(0,1))
    x=current.x.clone();q=current.q.clone()
    body=int(pairs[0,1]);x[:,body]+=x.new_tensor([.003,-.002,.001]);q[:,body]=so3.multiply(so3.exp(x.new_tensor([.02,-.01,.03])),q[:,body])
    perturbed=State(x,q,current.v,current.omega)
    gradient,blocks,gap,jacobian=attachment_system(scene,perturbed)
    reaction=float(gradient[...,:3].sum(1).abs().max())
    moment=float((torch.linalg.cross(x,gradient[...,:3])+gradient[...,3:]).sum(1).abs().max())
    assert reaction<1e-5 and moment<1e-5,(reaction,moment)
    assert float(gradient[:,pairs[:,0],:3].norm())>0 and float(gradient[:,body].norm())>0
    assert float(blocks[:,body,3:,:3].abs().max())>0
    # The reaction must stay in its actual connected component.
    component=scene.interaction_id[body]
    assert torch.count_nonzero(gradient[:,scene.interaction_id!=component])==0
    disabled={key:value.clone() for key,value in scene.values.items()}
    disabled['attachment_stiffness'].zero_()
    separate=MixedScene(disabled,scene.metadata)
    no_force=attachment_system(separate,perturbed)[0]
    assert torch.count_nonzero(no_force)==0
    assert len(separate.interaction_entities)==len(separate.object_entities)
    assert bool((separate.interaction_id[pairs[:,0]]!=separate.interaction_id[pairs[:,1]]).all())
    fixed={key:value.clone() for key,value in scene.values.items()}
    fixed_nodes=torch.where((scene.kind==1)&~scene.movable)[0][:len(pairs)]
    fixed['attachments'][:,0]=fixed_nodes
    boundary=MixedScene(fixed,scene.metadata)
    assert len(boundary.interaction_entities)==len(boundary.object_entities)
    sl,selected=boundary.structural_slices['attachments']
    owners=boundary.layout.pool_component[boundary.layout.pool[sl]]
    assert bool((owners==boundary.interaction_id[body]).all()),'Static attachment endpoints must not relay coarse context'
    # Coupled paths share one geometric scale and objective decision even when
    # the body and particles have different physical DOFs.
    from wp_vbd.mixed_solver import geometry_scale
    update=torch.zeros(1,scene.n,6,device=scene.device);update[:,body,2]=-.3
    scale,valid=geometry_scale(scene,current,update)
    indices=torch.where(scene.interaction_id==component)[0]
    assert bool(valid.all()) and bool((scale[:,indices]==scale[:,indices[:1]]).all())
    report={'status':'PASS','cross_object_attachment_count':len(pairs),'interaction_components_including_fixed_world':len(scene.interaction_entities),'disabled_attachment_components_including_fixed_world':len(separate.interaction_entities),'both_endpoints_receive_force':True,'internal_force_balance_max_error':reaction,'internal_angular_balance_max_error':moment,'body_translation_rotation_cross_block':float(blocks[:,body,3:,:3].abs().max()),'no_reaction_outside_connected_component':True,'zero_stiffness_removes_force_and_connection':True,'shared_geometric_step_scale':True,'static_anchor_does_not_merge_or_relay_components':True,'newton_import_blocked':True,'scope':'Finite attachments only; dynamic interobject contact and self-contact remain disabled.'}
    directory=ROOT/config['report_dir'];(directory/'coupling_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

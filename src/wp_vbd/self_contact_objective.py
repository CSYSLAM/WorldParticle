"""Training-only Native-relative clearance supervision on cached VF/EE rows.

The frozen feature frame comes from the same accepted input as the teacher.
Matching its target support gap teaches contact-sensitive corrections without
adding a contact query, repair sweep, or neural invocation during inference.
This is not a continuous collision certificate or a closed-loop contact loss.
"""
from types import SimpleNamespace

import torch


def clearance_loss(scene,predicted,target,reference):
    from .self_contact_geometry import vertex_face,edge_edge
    from .self_contact_repair import tolerances
    from .multirate_objective import robust
    parts=[];matches=[];deficits=[];tails=[]
    for kind,compute,split in ((9,vertex_face,3),(10,edge_edge,2)):
        ids=scene.layout.incidence[scene.layout.relation_kind==kind]
        if not len(ids):continue
        if bool((ids<0).any()):raise ValueError('Complete four-particle self-contact ownership required')
        with torch.no_grad():
            geometry=compute(reference.x[:,ids].detach())
            axis=geometry.separating_axis
            if bool(((axis.square().sum(-1)-1).abs()>1e-8).any()):
                raise ValueError('Self-clearance labels need a defined unit feature frame')
            snapshot=SimpleNamespace(owners=(ids,),geometry=(geometry,))
            tolerance=tolerances(snapshot,scene.rest_x,scene.length)[0][None]
            projection=(target.x[:,ids]*axis[:,:,None]).sum(-1)
            expected=projection[:,:,split:].amin(-1)-projection[:,:,:split].amax(-1)
            # Preserve legitimate target motion that changes a frozen support
            # frame; do not impose a fictitious zero-gap teacher constraint.
            floor=torch.minimum(expected,.1*tolerance)
        projection=(predicted.x[:,ids]*axis[:,:,None]).sum(-1)
        gap=projection[:,:,split:].amin(-1)-projection[:,:,:split].amax(-1)
        match=robust(gap-expected,tolerance).mean()
        deficit=robust((floor-gap).clamp_min(0),tolerance)
        tail=deficit.topk(max(1,(len(ids)+99)//100),dim=-1).values.mean()
        matches.append(match);deficits.append(deficit.mean());tails.append(tail)
        parts.append(match+deficit.mean()+.25*tail)
    zero=predicted.x.sum()*0
    mean=lambda values:torch.stack(values).mean() if values else zero
    total=mean(parts)
    return total,dict(self_clearance=total,self_clearance_match=mean(matches),
        self_clearance_deficit=mean(deficits),self_clearance_tail=mean(tails))

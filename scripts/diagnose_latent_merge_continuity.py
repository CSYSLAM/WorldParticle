"""Probe hard latent pairing near a score crossing with actual saved attention."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.heterogeneous_backbone import merge_group,smooth_merge_group
    torch.set_num_threads(1);torch.manual_seed(20261124)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model']);model.requires_grad_(False)
    net=model.protected_response.hierarchy.double();width=net.width
    pvec=torch.sin(torch.arange(1,width+1,dtype=torch.float64));pvec=pvec/pvec.norm()
    orth=torch.cos(torch.arange(1,width+1,dtype=torch.float64)*.7)
    orth=orth-(orth*pvec).sum()*pvec;orth=orth/orth.norm()
    base=torch.tensor([-3.,-2.,-1.,0.,0.,1.,2.,3.],dtype=torch.float64)
    amplitude=torch.tensor([0.,0.,0.,3.,-3.,0.,0.,0.],dtype=torch.float64)
    def features(epsilon):
        score=base.clone();score[3]=-epsilon;score[4]=epsilon
        return (score[:,None]*pvec+amplitude[:,None]*orth)[None]
    def predict(local,rounds,*,smooth=False):
        pool=smooth_merge_group if smooth else merge_group
        coarse,sizes=pool(local,local.new_ones(1,len(base),1),rounds)
        for layer in net.encoder:coarse=layer(coarse,coarse,sizes)
        value=local
        for layer in net.decoder:value=layer(value,coarse,sizes)
        return .25*net.readout[1](value).tanh()
    rows=[]
    with torch.no_grad():
        for epsilon in (1e-2,1e-4,1e-6,1e-8):
            left,right=features(-epsilon),features(epsilon)
            own=predict(left,2);other=predict(right,2)
            smooth=predict(left,0);smooth_other=predict(right,0)
            continuous=predict(left,2,smooth=True);continuous_other=predict(right,2,smooth=True)
            rows.append(dict(epsilon=epsilon,input_maximum_difference=float((left-right).abs().max()),
                hard_merge_output_maximum_difference=float((own-other).abs().max()),
                continuous_pooling_output_maximum_difference=float((continuous-continuous_other).abs().max()),
                unmerged_output_maximum_difference=float((smooth-smooth_other).abs().max())))
    report=dict(status='DIAGNOSTIC',checkpoint=str(a.checkpoint),device='cpu',width=width,
        merge_rounds=2,synthetic_nodes=8,actual_saved_attention_weights=True,rows=rows,
        native_calls=0,production_model_changed=False,
        scope='Constructed latent-space crossing, not an actual cloth state and not proof of the observed grasp failure cause. Unmerged is a diagnostic, not a recommended higher-cost inference configuration.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

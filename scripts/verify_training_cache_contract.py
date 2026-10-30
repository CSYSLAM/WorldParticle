"""Check graph caching separates relation laws, contact reductions and geometry."""
from copy import deepcopy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.mixed_experiment import load_sample,training_layout_signature,copy_static
from wp_vbd.mixed_state import MixedScene

def main():
    torch.set_num_threads(2)
    scene,_=load_sample(ROOT/'.local/coupling_v3/data/mixed_00.npz',device='cpu')
    baseline=training_layout_signature(scene)
    values=lambda:{key:value.clone() for key,value in scene.values.items()}
    meta=deepcopy(scene.metadata);meta['box_sites']=[]
    contact=MixedScene(values(),meta)
    assert training_layout_signature(contact)!=baseline
    try:copy_static(contact,scene)
    except ValueError:pass
    else:raise AssertionError('Distinct plane-box contact reduction rules reused one graph')
    changed=values();changed['joint_tag'][torch.where(changed['joint_tag']==1)[0][0]]=2
    relation=MixedScene(changed,deepcopy(scene.metadata))
    assert training_layout_signature(relation)!=baseline
    try:copy_static(relation,scene)
    except ValueError:pass
    else:raise AssertionError('Distinct rod/fixed relation laws reused one graph')
    changed=values();changed['rest_x'][:,0]+=.1
    translated=MixedScene(changed,deepcopy(scene.metadata))
    assert training_layout_signature(translated)!=baseline
    manifest=json.loads((ROOT/'reports/official_demos/transport/data_manifest.json').read_text());signatures=set();count=0
    for row in manifest['scenes']:
        if row['split']!='train':continue
        sample,_=load_sample(ROOT/row['path'],device='cpu');signatures.add(training_layout_signature(sample));count+=1
    assert len(signatures)==6,len(signatures)
    report={'status':'PASS','relation_laws_separate_graphs':True,'contact_reduction_contracts_separate_graphs':True,'reference_geometry_separates_graphs':True,'trained_scenes_checked':count,'current_training_layout_count':len(signatures),'matches_completed_training_layout_count':True}
    (ROOT/'reports/official_demos/training_cache_contract_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

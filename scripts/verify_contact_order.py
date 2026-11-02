"""Check full real contact permutations and native slot preservation."""
import argparse
from dataclasses import fields,replace
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.contact_order import canonical_contacts
    from wp_vbd.mixed_contact_data import load_reference,query
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);torch.manual_seed(91)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    data=ROOT/'.local/mixed_contact_v33/soft_rigid_authored.npz'
    scene,states=load_reference(data,wp,newton,'cpu')
    query(scene,select(states,slice(600,601)),wp)
    packet=scene.candidates;count=len(packet.owners);assert count>0
    names=[f.name for f in fields(packet) if isinstance(getattr(packet,f.name),torch.Tensor)]
    permutation=torch.randperm(count)
    shuffled=replace(packet,**{name:getattr(packet,name)[permutation] for name in names})
    expected=canonical_contacts(packet);actual=canonical_contacts(shuffled)
    assert all(torch.equal(getattr(expected,name),getattr(actual,name)) for name in names)
    assert len(actual.owners)==count and actual.generation==packet.generation and actual.capacity==packet.capacity
    # Duplicate feature IDs with different geometry must remain two rows.
    first=replace(packet,**{name:getattr(packet,name)[:1].repeat(2,*([1]*(getattr(packet,name).ndim-1))) for name in names})
    first.points=first.points.clone();first.points[1,0,0]+=.01
    first.source_slots=torch.tensor([101,102])
    reverse=replace(first,**{name:getattr(first,name).flip(0) for name in names})
    left,right=canonical_contacts(first),canonical_contacts(reverse)
    assert len(left.owners)==2 and all(torch.equal(getattr(left,name),getattr(right,name)) for name in names)
    assert sorted(left.source_slots.tolist())==[101,102]
    empty=replace(packet,**{name:getattr(packet,name)[:0] for name in names})
    assert canonical_contacts(empty) is empty
    result={'status':'COMPLETE_CONTACT_ORDER_AND_NATIVE_SLOTS_CPU_PASS','real_candidates':count,
            'all_tensor_fields_permuted_together':names,'duplicate_geometry_tie_break_preserves_both_rows':True,
            'native_slot_mapping_preserved':True,'empty_set_supported':True,'new_optimizer_updates':0,
            'full_vbd_prediction_calls':0,'new_training_admissions':0,
            'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
            'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('contact_order.py','mixed_contact_runtime.py')},
            'scope':'Real complete935+/3750+ candidate rows, arbitrary permutation, duplicate features and native readout slots. Sorting only; no candidate filtering, truncation, geometry or material edits. CUDA repeatability and full native behavior are separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

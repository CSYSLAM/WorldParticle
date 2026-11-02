"""Verify complete late-fold snapshots at explicit candidate capacities."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.mixed_experiment import select
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.general_joint_data import set_controls
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    data=ROOT/'.local/cloth_self_contact_v64/twist_authored.npz'
    scene,states=load_reference(data,wp,newton)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during capacity qualification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    source=scene.geometry_oracle.source_model
    def prepare(capacity):
        scene.metadata.update(self_contact_max_rows=capacity,self_contact_broad_phase='kdtree')
        scene.geometry_oracle=SelfContactCollisionOracle(source,scene,wp,newton)
    results=[]
    for index in (2304,2627,2950,3273,3597):
        set_controls(scene,states,index)
        current=apply_pin_input(scene,select(states,slice(index,index+1)),states,index)
        history={k:v.clone() for k,v in current.history.items()}
        prepare(400000);query(scene,current,wp);a=scene.candidates.self_snapshot
        prepare(800000);query(scene,current,wp);b=scene.candidates.self_snapshot
        assert all(torch.equal(x,y) for x,y in zip(a.pairs,b.pairs))
        assert all(torch.equal(x,y) for x,y in zip(a.owners,b.owners))
        for first,second in zip(a.geometry,b.geometry):
            assert first.kind==second.kind
            assert all(torch.equal(value,getattr(second,key)) for key,value in vars(first).items() if torch.is_tensor(value))
        assert torch.equal(a.contacts.ports.owners,b.contacts.ports.owners)
        assert torch.equal(a.contacts.ports.weights,b.contacts.ports.weights)
        assert torch.equal(a.contacts.normal,b.contacts.normal)
        assert bool(a.path_feasible(current.x[0,:len(a.reference)]))
        assert all(torch.equal(current.history[k],v) for k,v in history.items())
        row={'index':index,'candidate_rows':sum(len(p) for p in a.pairs),'capacity400k_vs800k_ordered_geometry_bitexact':True}
        results.append(row);print(json.dumps(row),flush=True)
    index=3273;current=apply_pin_input(scene,select(states,slice(index,index+1)),states,index)
    prepare(200000)
    try:query(scene,current,wp)
    except ValueError as error:assert 'capacity exceeded' in str(error)
    else:raise AssertionError('Old capacity must reject this complete late snapshot')
    result={'status':'COMPLETE_SELF_CAPACITY_CPU_PASS','device':'cpu','cases':results,
        'old_capacity200k_late_snapshot_rejects_without_truncation':True,
        'runtime_capacity400k_explicit_in_scene_metadata':True,'physical_states_and_history_unchanged':True,
        'material_margin_gap_motion_budget_and_filters_unchanged':True,
        'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
        'full_vbd_prediction_calls':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Source-state query completeness and capacity invariance only. No physical prediction, new training admission or GPU/memory/performance certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

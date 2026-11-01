"""Check complete expanded bundle contacts against a larger independent buffer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rigid_contact_runtime import CollisionOracle
    from wp_vbd.rod_contact_data import load_reference
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,configs,_=make_example('cable.example_cable_bundle_hysteresis',reference=False,preserve_defaults=True)
    scene=export_model(example.model,configs[0][1],'cable.example_cable_bundle_hysteresis',newton,example.sim_dt,'cpu')
    oracle=CollisionOracle(example.model,scene,wp,newton);capacity=len(oracle.contacts.rigid_contact_shape0)
    larger=CollisionOracle(example.model,scene,wp,newton)
    larger.pipeline=newton.CollisionPipeline(larger.query_model,deterministic=True,rigid_contact_max=2*capacity)
    larger.contacts=larger.pipeline.contacts()
    _,states=load_reference(ROOT/'.local/rod_memory_v52/bundle_fresh_authored.npz',wp,newton,'cpu')
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden during geometry capacity verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    rows=[]
    for name,state in [('initial',scene.initial_state(example.model,wp)),('loading',select(states,slice(300,301))),('released',select(states,slice(2000,2001)))]:
        small=oracle.query(state);big=larger.query(state)
        for key in ('owners','shapes','points','offsets','normal','margins','surface_velocity','material','damping','mu','physical_margin','point_ids'):
            assert torch.equal(getattr(small,key),getattr(big,key)),(name,key)
        rows.append({'input':name,'candidate_count':small.source_count,'snapshot_fields_bitexact_to_double_capacity':True})
    assert capacity==80940 and rows[0]['candidate_count']>15620
    result={'status':'PASS','capacity':capacity,'capacity_policy':oracle.capacity_policy,'inputs':rows,
            'pair_bound':'c*(c-1)+c*s+s*(s-1)/2+2*c*p+s*p; primitive witnesses from the pinned narrow phase',
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/rigid_contact_runtime.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'No candidate truncation or motion-budget change; initial, loaded and released bundle queries equal twice-capacity results. This primitive all-pair bound uses quadratic buffer memory and is not a general mesh-capacity or scalability claim.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

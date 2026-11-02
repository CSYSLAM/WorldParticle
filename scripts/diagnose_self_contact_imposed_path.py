"""Separate boundary travel, imposed-only and joint native-endpoint path failures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--responsive-self-only',action='store_true')
    parser.add_argument('--motion-budget',type=float)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge,path_feasible
    from wp_vbd.mixed_experiment import select
    from wp_vbd.mixed_contact_data import apply_pin_input
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(args.data,wp,newton,'cpu');n=scene.metadata['particle_count'];pins=scene.fixed_particle_ids
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in recorded path diagnosis')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    i=args.index;state=select(states,slice(i,i+1));reference=state.x[0,:n].clone()
    reference[pins]=state.history['pin_x_prev'][0]
    commanded=apply_pin_input(scene,state,states,i).x[0,:n];target=states['x'][i+1,:n]
    budget=scene.metadata['self_contact_motion_budget'] if args.motion_budget is None else args.motion_budget
    query=SelfContactQuery(scene.geometry_oracle.source_model,scene.metadata['solver_configuration'],motion_budget=budget,
                           max_rows=1000000,broad_phase='kdtree',responsive_particles=scene.movable[:n] if args.responsive_self_only else None)
    snapshot=query.snapshot(reference);cases=[]
    for owners,geometry,compute in zip(snapshot.owners,snapshot.geometry,(vertex_face,edge_edge)):
        command_ok=path_feasible(geometry,commanded[owners]);target_ok=path_feasible(geometry,target[owners])
        current_geometry=compute(commanded[owners])
        cases.append({'kind':geometry.kind,'candidates':len(owners),'imposed_only_feature_certificate_failures':int((~command_ok).sum()),
                      'native_joint_endpoint_feature_certificate_failures':int((~target_ok).sum()),
                      'commanded_closest_feature_distance_minimum_m':float(current_geometry.distance.min()) if len(owners) else None,
                      'commanded_endpoint_nonpositive_separation_certificates':int((current_geometry.separation_lower_bound<=0).sum())})
    all_pin_travel=(states['input_pin_x']-states['history__pin_x_prev'][:-1]).norm(dim=-1)
    result={'status':'RECORDED_BOUNDARY_AND_JOINT_PATH_DIAGNOSED','demo':scene.metadata['official_demo'],'index':i,
            'responsive_self_pairs_only':args.responsive_self_only,'motion_budget_m':budget,
            'maximum_command_travel_this_step_m':float((commanded-reference).norm(dim=-1).max()),
            'maximum_native_endpoint_travel_this_step_m':float((target-reference).norm(dim=-1).max()),
            'maximum_prescribed_pin_travel_entire_trace_m':float(all_pin_travel.max()),
            'imposed_only_path_feasible':bool(snapshot.path_feasible(commanded)),
            'native_joint_endpoint_path_feasible':bool(snapshot.path_feasible(target)),'cases':cases,
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Recorded path diagnostics only. Feature certificates are sufficient tests; their failure is not a claim of actual intersection. Numerical closest distances are reported separately. No motion-budget change is admitted to a training course.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

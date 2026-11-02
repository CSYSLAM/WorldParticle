"""Inspect all source features that fail the initial separation certificate."""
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
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--max-rows',type=int,default=1000000)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.self_contact_geometry import vertex_face,edge_edge
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(args.data,wp,newton,'cpu')
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in initial geometry diagnosis')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    scene.metadata.update(self_contact_max_rows=args.max_rows,self_contact_broad_phase='kdtree')
    oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    query=oracle.self_query;state=select(states,slice(args.index,args.index+1))
    positions=state.x[0,:query.particle_count].detach().clone()
    positions[scene.fixed_particle_ids]=state.history['pin_x_prev'][0]
    remaining=args.max_rows;rows=[]
    for kind,compute in ((9,vertex_face),(10,edge_edge)):
        pairs=query._query_pairs(positions,kind,remaining);remaining-=len(pairs)
        owners=query._owners(kind,pairs);geometry=compute(positions[owners])
        invalid=geometry.separation_lower_bound<=0
        responsive=scene.movable[owners]
        weighted_responsive=responsive&(geometry.weights>0).any(1)
        bad=torch.where(invalid)[0]
        row={'kind':kind,'full_candidate_count':len(pairs),'invalid_certificate_count':len(bad),
             'exactly_zero_distance_count':int((invalid&(geometry.distance==0)).sum()),
             'invalid_with_any_responsive_primitive_vertex':int((invalid&responsive.any(-1)).sum()),
             'invalid_with_any_responsive_weighted_port':int((invalid&weighted_responsive.any(-1)).sum()),
             'examples':[{'pair':pairs[i].tolist(),'owners':owners[i].tolist(),'positions':positions[owners[i]].tolist(),
                          'movable':responsive[i].tolist(),'weights':geometry.weights[i].tolist(),
                          'distance':float(geometry.distance[i]),'separation_lower_bound':float(geometry.separation_lower_bound[i])}
                         for i in bad[:8].tolist()]}
        rows.append(row)
    result={'status':'INITIAL_SELF_FEATURE_CERTIFICATES_DIAGNOSED','demo':scene.metadata['official_demo'],
            'index':args.index,'cases':rows,'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'No filtering or repair. Complete queried features include nonresponsive vertices; this diagnoses the existing fail-closed certificate without asserting new geometry or training admission.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({**{k:v for k,v in result.items() if k!='cases'},'cases':[{k:v for k,v in r.items() if k!='examples'} for r in rows]},indent=2))


if __name__=='__main__':main()

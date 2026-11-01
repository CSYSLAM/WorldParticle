"""Measure mixed material ranges without treating them as causal diagnosis."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def signature(path):
    with np.load(path,allow_pickle=False) as d:
        tri=d['tri_material'];tri=tri[tri.sum(-1)>0]
        bend=d['bend_material'];bend=bend[bend.sum(-1)>0]
        return {'friction':float(np.max(d['site_mu'])),'cloth_mu':float(np.max(tri[:,0])),
            'cloth_lambda':float(np.max(tri[:,1])),'cloth_bend':float(np.max(bend[:,0]))}

def main():
    directory=ROOT/'reports/shared_vector_v19';manifest=json.loads((directory/'data_manifest.json').read_text());rows=[]
    for row in manifest['scenes']:
        if row.get('demo'):continue
        rows.append({'dataset':row['dataset_id'],'split':row['split'],'path':row['path'],'parameters':signature(ROOT/row['path'])})
    bounds={key:{'minimum':min(r['parameters'][key] for r in rows if r['split']=='train'),
                 'maximum':max(r['parameters'][key] for r in rows if r['split']=='train')} for key in rows[0]['parameters']}
    outside=[]
    for row in rows:
        if row['split']=='train':continue
        for key,value in row['parameters'].items():
            if value<bounds[key]['minimum']-1e-8 or value>bounds[key]['maximum']+1e-8:
                outside.append({'dataset':row['dataset'],'split':row['split'],'parameter':key,'value':value,'training_bounds':bounds[key]})
    result={'status':'PARAMETER_RANGES_MEASURED','training_ranges':bounds,'episodes':rows,'validation_and_development_outside_training_range':outside,
        'scope':'Measured scalar material/friction ranges only. Does not prove the cause of any regression or certify coverage of combinations, geometry, state distributions or reference accuracy. This audit never changes weights or test splits.'}
    (directory/'parameter_coverage.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'training_ranges':bounds,'outside':outside},indent=2))

if __name__=='__main__':main()

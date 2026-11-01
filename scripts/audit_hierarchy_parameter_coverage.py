"""Measure admitted parameter ranges by demo, without certifying interpolation."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'reports/shared_hierarchy_v20'


def ranges(values):
    out={}
    for key,value in values.items():
        flat=np.asarray(value,dtype=np.float64).reshape(-1)
        if len(flat):
            assert np.isfinite(flat).all(),key
            out[key]={'minimum':float(flat.min()),'maximum':float(flat.max())}
    return out


def main():
    manifest=json.loads((DIRECTORY/'data_manifest.json').read_text());episodes=[]
    for row in manifest['scenes']:
        if row['split']=='test':continue
        path=ROOT/row['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        with np.load(path,allow_pickle=False) as d:
            metadata=json.loads(str(d['metadata']));parameters={'dt':[metadata['dt']],'reference_length':d['reference_length']}
            for kind in range(4):
                active=(d['kind']==kind)&d['movable']
                parameters[f'kind{kind}.mass']=d['mass'][active]
                if kind>=2:parameters[f'kind{kind}.inertia_eigenvalues']=np.linalg.eigvalsh(d['inertia'][active])
            for key in ('tet_material','tri_material','bend_material','joint_material','joint_stiffness'):
                for col in range(d[key].shape[1]):parameters[f'{key}[{col}]']=d[key][:,col]
            parameters['site_mu']=d['site_mu'];parameters['attachment_stiffness']=d.get('attachment_stiffness',np.empty(0))
            episodes.append({'dataset':row.get('dataset_id',str(row['index'])),'demo':row.get('demo','mixed_replay'),'split':row['split'],'path':row['path'],'data_layout':metadata.get('data_layout','complete_episode'),'declared_variant_factor':row.get('parameter_factor'),'variant_factor_semantics':'initial angular velocity, excluded from these static ranges' if row.get('demo')=='basic.example_basic_dzhanibekov' else 'material factor when declared','parameters':ranges(parameters)})
    groups={}
    for name in sorted({row['demo'] for row in episodes}):
        selected=[row for row in episodes if row['demo']==name and row['split']=='train']
        keys=sorted({key for row in selected for key in row['parameters']})
        groups[name]={key:{'minimum':min(row['parameters'][key]['minimum'] for row in selected if key in row['parameters']),'maximum':max(row['parameters'][key]['maximum'] for row in selected if key in row['parameters'])} for key in keys}
    outside=[]
    for row in episodes:
        if row['split']!='validation':continue
        bounds=groups[row['demo']]
        for key,value in row['parameters'].items():
            if key not in bounds or value['minimum']<bounds[key]['minimum']-max(1e-9,abs(bounds[key]['minimum'])*1e-6) or value['maximum']>bounds[key]['maximum']+max(1e-9,abs(bounds[key]['maximum'])*1e-6):
                outside.append({'dataset':row['dataset'],'parameter':key,'validation':value,'training_bounds':bounds.get(key)})
    report={'status':'PARAMETER_RANGES_MEASURED','training_ranges_by_demo':groups,'episodes':episodes,'validation_outside_training_ranges':outside,'source_manifest_sha256':hashlib.sha256((DIRECTORY/'data_manifest.json').read_bytes()).hexdigest(),'fresh_holdout_read':False,'scope':'Static scalar/channel and inertia-spectrum ranges only, including physical zeros in existing relations. Missing contact/material branches are absent, not encoded as zero. No coverage of parameter combinations, new topology, velocity distributions, learned dynamics quality or interpolation is certified.'}
    (DIRECTORY/'parameter_coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'train_demo_groups':list(groups),'validation_outside_range_count':len(outside)},indent=2))


if __name__=='__main__':main()

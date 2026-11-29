"""Audit actual saved native query coverage, source splits and causal history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.native_endpoint_audit import audit_cloth_rigid_endpoints
    torch.set_num_threads(1)
    manifest=json.loads(a.manifest.read_text());proofs={};rows=[];references={'training':set(),'validation':set()}
    for row in manifest['items']:
        if row.get('cache_status')!='COMPLETE' or row.get('native_audit')!='PASS':
            raise ValueError('Every source must be complete and independently audited: '+row['id'])
        path=Path(row['cache']);data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if not data['valid_for_training'] or data['native_calls_during_extraction']!=0:
            raise ValueError('Unexpected diagnostic data or online native dynamics')
        if Path(data['reference']).resolve()!=Path(row['reference']).resolve():raise ValueError('Reference mismatch')
        source=Path(data['parent_checkpoint'])
        if str(source) not in proofs:proofs[str(source)]=hashlib.file_digest(source.open('rb'),'sha256').hexdigest()
        if proofs[str(source)]!=data['parent_checkpoint_sha256']:raise ValueError('Changed cache parent')
        samples=data['samples'];expected=row.get('expected_queries')
        if expected is not None and len(samples)!=expected:raise ValueError('Query count mismatch: '+row['id'])
        keys=set();times=[]
        for sample in samples:
            current=sample['frame']['provenance']
            if current['label_kind']!='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT':raise ValueError('Independent continuous endpoint required')
            if Path(current['reference']).resolve()!=Path(row['reference']).resolve():raise ValueError('Mixed trajectory labels')
            key=int(current['native_index'])
            if key in keys:raise ValueError('Duplicate interval within source: '+row['id'])
            keys.add(key);times.append(current['time'])
            for past in sample['context_frames']:
                metadata=past['provenance']
                if metadata['time_end']>current['time_start']+1e-10:raise ValueError('Future context')
                if Path(metadata['reference']).resolve()!=Path(current['reference']).resolve():raise ValueError('Mixed trajectory history')
        old_keys=set()
        if row.get('previous_cache'):
            old=torch.load(row['previous_cache'],map_location='cpu',weights_only=True,mmap=True)
            if Path(old['reference']).resolve()==Path(row['reference']).resolve():
                old_keys={int(s['frame']['provenance']['native_index']) for s in old['samples']}
            del old
        references[row['split']].add(str(Path(row['reference']).resolve()))
        rows.append(dict(id=row['id'],split=row['split'],case=row['case'],queries=len(samples),device=data.get('device'),
            novel_native_intervals_vs_previous_cache=len(keys-old_keys),
            repeated_native_intervals_vs_previous_cache=len(keys&old_keys),
            minimum_query_time_s=min(times),maximum_query_time_s=max(times),
            rigid_endpoint_audit=audit_cloth_rigid_endpoints(data)))
        del data,samples
    if references['training']&references['validation']:raise ValueError('Whole-trajectory source leakage')
    cloth=[r for r in rows if r['case']=='cloth']
    report=dict(status='PASS',sources=len(rows),cloth_queries=sum(r['queries'] for r in cloth),
        cloth_novel_native_intervals=sum(r['novel_native_intervals_vs_previous_cache'] for r in cloth),
        queries_by_split={split:sum(r['queries'] for r in rows if r['split']==split) for split in references},
        whole_trajectory_split_disjoint=True,causal_context_checked=True,parent_checkpoint_sha256=proofs,
        native_dynamics_during_audit=0,items=rows,
        scope='Saved-data coverage and rigid endpoint validity, not autonomous inference quality or additional native trajectory generation.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('items','parent_checkpoint_sha256')},indent=2))


if __name__=='__main__':main()

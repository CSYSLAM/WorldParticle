"""Remove exactly the inactive messages already omitted by the backbone.

CPU-only migration; states, raw per-node physics and partitions are retained.
A small journal makes replacing each shard and its manifest hash recoverable.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.cached_dynamics import compact_frame,RELATION_FIELDS
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    m=json.loads(a.manifest.read_text());old_status=m['status'];journal=a.manifest.parent/'compaction_journal.json'
    config=m.get('settings',{}).get('checkpoint_config',m.get('checkpoint_config',{}))
    if old_status=='RUNNING':raise ValueError('Stop this cache writer before migrating')
    if not config.get('compact_neural_relations',False):raise ValueError('The model does not omit inactive neural messages')
    def recover(entry):
        row=next(r for r in m['items'] if r['path']==entry['path']);path=Path(row['path'])
        current=digest(path)
        if current==entry['before_sha256']:
            pending=Path(entry['pending']);assert digest(pending)==entry['sha256'];pending.replace(path)
        elif current!=entry['sha256']:raise ValueError('Cache changed during compaction recovery')
        row.update({k:v for k,v in entry.items() if k not in ('before_sha256','pending')})
        write(a.manifest,m);journal.unlink(missing_ok=True)
    if journal.exists():recover(json.loads(journal.read_text()))
    before=sum(r['cache_bytes'] for r in m['items']);started=time.monotonic();details=[]
    for row in m['items']:
        if row.get('neural_active_only'):continue
        path=Path(row['path']);old_bytes=row['cache_bytes']
        if digest(path)!=row['sha256']:raise ValueError('Unexpected cache bytes: '+str(path))
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True);frames=[]
        for source in data['frames']:
            frame=compact_frame(source)
            assert frame['features']['active'].bool().all()
            # Every non-relation input/state is retained verbatim, not
            # reconstructed from the surviving layout's smaller degree.
            for key in source['features'].keys()-set(RELATION_FIELDS):assert frame['features'][key] is source['features'][key]
            for key in ('seed','start','target'):assert frame[key] is source[key]
            assert frame['scene']['values'] is source['scene']['values']
            frames.append(frame)
        pending=path.with_suffix('.compact.pending.pt');atomic_save({**data,'frames':frames},pending)
        entry=dict(path=str(path),pending=str(pending),before_sha256=row['sha256'],sha256=digest(pending),cache_bytes=pending.stat().st_size,
            raw_relation_max=max(f['raw_relation_count'] for f in frames),relation_max=max(len(f['scene']['layout']['incidence']) for f in frames),neural_active_only=True)
        write(journal,entry);recover(entry);details.append(dict(dataset=row['dataset'],before_bytes=old_bytes,
            after_bytes=entry['cache_bytes'],raw_relation_max=entry['raw_relation_max'],relation_max=entry['relation_max']))
        del frames,data,frame,source
    after=sum(r['cache_bytes'] for r in m['items']);m['total_cache_bytes']=after
    report=dict(status='COMPLETED',shards=len(m['items']),bytes_before=before,bytes_after=after,
        reduction_fraction=1-after/before,seconds=time.monotonic()-started,cache_generation_status=old_status,
        scope='Exact existing compact-backbone message selection; full node physics, states, partitions and labels retained. Full data collection/training are separate.',items=details)
    m['neural_cache_compaction']={k:v for k,v in report.items() if k!='items'};write(a.manifest,m);write(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='items'}),flush=True)


if __name__=='__main__':main()

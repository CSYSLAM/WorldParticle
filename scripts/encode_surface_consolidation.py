"""Encode frozen baseline histories once; keep native labels in source shards."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--course',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--extra-bag-data',type=Path,nargs='*',default=[])
    p.add_argument('--extra-grasp-data',type=Path,nargs='*',default=[],help='Audited own-input native labels at training material settings')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=a.resume)
    if a.device.startswith('cuda'):
        from wp_vbd.gpu_ownership import claim_cuda
        ownership=claim_cuda(a.device,ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,encode,frame_group_key,frame_chunks
    from wp_vbd.temporal_dynamics import PREFIX
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).to(a.device).eval();model.load_state_dict(saved['model'],strict=True)
    for parameter in model.parameters():parameter.requires_grad_(False)
    temporal=model.direct_response.temporal
    course=json.loads(a.course.read_text())
    if course['status']!='COMPLETE':raise ValueError('Complete current-prefix course required')
    sources=[];replaced=[]
    for path,group,all_windows in [
        (ROOT/'outputs/official_twist_v49/combined_native_manifest.json','twist',True),
        (ROOT/'outputs/direct_v42/native_cache/manifest.json','replay',False)]:
        manifest=json.loads(path.read_text())
        for row in manifest['items']:
            if group=='replay' and 'cloth_twist' in row['dataset']:
                replaced.append(dict(dataset=row['dataset'],split=row['split'],reason='Replaced by disjoint dense original-twist course'))
                continue
            sources.append(dict(path=row['path'],sha256=row['sha256'],mode='raw',group=group,
                source_id=row['dataset'],split=row['split'],all_windows=all_windows))
    for row in course['jobs']:
        sources.append(dict(path=str((a.course.parent/row['file']).resolve()),sha256=row['file_sha256'],
            mode='contact',group=row['group'],source_id=row['name'],split=row['split']))
    for name,split in [('grasp_01','training'),('grasp_03','training'),('grasp_06','development')]:
        path=ROOT/('outputs/cloth_v48/mid_lift_onpolicy/grasp_03_native_pairs.pt' if name=='grasp_03'
                   else 'outputs/cloth_v48/stable_parent_onpolicy/'+name+'_native_pairs.pt')
        if path.exists():sources.append(dict(path=str(path),sha256=digest(path),mode='contact',group='grasp',
            source_id='own_'+name,split=split))
    for path in a.extra_bag_data:
        sources.append(dict(path=str(path.resolve()),sha256=digest(path),mode='contact',group='bag',
            source_id=path.stem,split='by_actual_time',development_start=4.5))
    for path in a.extra_grasp_data:
        extra=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        parent=json.loads(Path(extra['run']).read_text())
        material=parent['physical_parameters']
        course_path=ROOT/'outputs/cloth_v46/course/manifest.json'
        matched=[]
        keys=('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping','cloth_resolution','rest_shape','friction')
        for row in json.loads(course_path.read_text())['items']:
            if row['case']!='cloth':continue
            candidate=json.loads((ROOT/row['reference']/'run.json').read_text())['physical_parameters']
            if all(material[k]==candidate[k] for k in keys):matched.append(row)
        if len(matched)!=1 or matched[0]['split']!='training':
            raise ValueError('Extra grasp labels must use a distinct training-course material, never held-out grasp06/07')
        sources.append(dict(path=str(path.resolve()),sha256=digest(path),mode='contact',group='grasp',
            source_id=path.stem,split='training',training_material_id=matched[0]['id']))
        del extra
    report=dict(status='RUNNING',schema='frozen_surface_consolidation_v1',checkpoint=str(a.checkpoint.resolve()),
        checkpoint_sha256=digest(a.checkpoint),sources=[],skipped=[],replaced=replaced,counts={},packing_checks=[],
        scope='Frozen v43 baseline encoder/history/readouts; final latents only. Source labels remain identified native VBD; bag zero-residual preservation is an additional explicit behavioral constraint.')
    if a.resume and (a.output/'manifest.json').exists():
        previous=json.loads((a.output/'manifest.json').read_text())
        if previous['checkpoint_sha256']!=report['checkpoint_sha256']:raise ValueError('Frozen encoding checkpoint differs')
        report=previous;report['status']='RUNNING'
    def source_key(source):return tuple(source[k] for k in ('path','sha256','mode','group','source_id','split'))+(source.get('development_start'),)
    completed={source_key(row):row for row in report['sources']}
    skipped={source_key(row) for row in report['skipped']}
    def save():(a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,source in enumerate(sources):
        path=Path(source['path'])
        if digest(path)!=source['sha256']:raise ValueError('Changed source: '+str(path))
        key=source_key(source)
        if key in completed:
            row=completed[key]
            if digest(row['encoded_path'])!=row['encoded_sha256']:raise ValueError('Changed frozen representation')
            continue
        if key in skipped:continue
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        queries=[]
        if source['mode']=='raw':
            sequences=data['sequences']
            selected=range(len(sequences)) if source['all_windows'] else [int(hashlib.sha256(source['source_id'].encode()).hexdigest()[:8],16)%len(sequences)]
            for sequence_id in selected:
                sequence=sequences[sequence_id];indices=sequence['frames']
                for j in range(sequence['context'],len(indices)):
                    queries.append((data['frames'][indices[j]],[data['frames'][i] for i in indices[max(0,j-temporal.slots):j]],
                        dict(frame_index=indices[j],sequence=sequence_id)))
        else:
            if not data.get('valid_for_training',False):raise ValueError('Unqualified native contact data: '+str(path))
            for index,sample in enumerate(data['samples']):
                kind=sample['frame']['provenance']['label_kind']
                if kind not in ('PURE_NATIVE_VBD_SAME_OWN_START','PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT'):
                    raise ValueError('Non-native endpoint in native group')
                queries.append((sample['frame'],sample['context_frames'][-temporal.slots:],dict(sample_index=index)))
        first=queries[0][0]
        surface=(first['scene']['values']['kind']==1)&first['scene']['values']['movable']
        if not bool(surface.any()):
            report['skipped'].append(dict(**source,reason='No movable surface: frozen baseline output cannot be changed by the additive branch'))
            save();continue
        frames={id(frame):frame for query,past,_ in queries for frame in [*past,query]}
        query_ids={id(q[0]) for q in queries};spatial={};projected={};groups=collections.defaultdict(list)
        for frame in frames.values():groups[frame_group_key(frame)].append(frame)
        with torch.no_grad():
            for members in groups.values():
                checked=False;fallback=False
                for chunk in frame_chunks(members,maximum_nodes=8192,maximum_relations=40000):
                    batch=pack_graphs(chunk,a.device);z=encode(model,batch);tokens=temporal.project(z)
                    if len(chunk)>1 and not checked:
                        alone=encode(model,pack_graphs([chunk[0]],a.device))
                        error=float((alone-z[:,:batch.offsets[1]]).abs().max())
                        fallback=error>2e-5;checked=True
                        report['packing_checks'].append(dict(source=source['source_id'],latent_max_abs=error,unbatched=fallback))
                    if fallback:
                        parts=[encode(model,pack_graphs([f],a.device)) for f in chunk]
                        z=torch.cat(parts,1);tokens=temporal.project(z)
                    for i,frame in enumerate(chunk):
                        sl=slice(batch.offsets[i],batch.offsets[i+1])
                        projected[id(frame)]=tokens[:,sl].cpu().clone()
                        if id(frame) in query_ids:spatial[id(frame)]=z[:,sl].cpu().clone()
            records=[]
            for frame,past,locator in queries:
                begin=frame['provenance']['time_start']
                if any(f['provenance']['time_end']>begin+1e-10 for f in past):raise ValueError('Future context')
                batch=pack_graphs([frame],a.device);current=spatial[id(frame)].to(a.device)
                template=current.new_zeros(1,batch.scene.n,temporal.hidden)
                padding=temporal.slots-len(past)
                tokens=torch.stack([template]*padding+[projected[id(f)].to(a.device) for f in past],2)
                ages=tokens.new_tensor([[0.]*padding+[max(0.,begin-f['provenance']['time_end']) for f in past]])
                valid=torch.tensor([[False]*padding+[True]*len(past)],device=a.device)
                history={PREFIX+'tokens':tokens,PREFIX+'age':ages,PREFIX+'valid':valid}
                final,_=temporal(current,batch.features,batch.start,frame['dt'],history)
                split=source['split']
                if split=='by_actual_time':split='development' if begin>=source.get('development_start',3.35 if source['source_id']=='bag_own' else 4.) else 'training'
                records.append(dict(locator=locator,split=split,final_latent=final.cpu().clone()))
        identifier=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()[:16]
        filename=f'{number:04d}_{source["group"]}_{identifier}.pt'
        destination=a.output/filename
        torch.save(dict(source=source,records=records,checkpoint_sha256=report['checkpoint_sha256']),destination)
        report['sources'].append(dict(**source,encoded_path=str(destination.resolve()),encoded_sha256=digest(destination),queries=len(records)))
        for record in records:
            key=source['group']+'/'+record['split'];report['counts'][key]=report['counts'].get(key,0)+1
        save();print('ENCODED',number+1,'/',len(sources),source['group'],source['source_id'],len(records),flush=True)
        del frames,spatial,projected,groups,records,data
    report['status']='COMPLETE';save()
    print(json.dumps(report['counts']),flush=True)


if __name__=='__main__':main()

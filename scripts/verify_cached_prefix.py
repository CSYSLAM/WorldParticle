"""Compare cached neural proposals to a live A1 boundary on the same device."""
import argparse,functools,json,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def semantic_record(record):
    """Compare every attributed relation independent of GPU append order."""
    import copy,torch
    from wp_vbd.cached_dynamics import compact_frame
    result=copy.deepcopy(compact_frame(record));layout=result['scene']['layout'];inc=layout['incidence']
    for slot,(rows,nodes) in enumerate(layout['slots']):
        expected=torch.where(inc[:,slot]>=0)[0]
        assert torch.equal(rows,expected) and torch.equal(nodes,inc[expected,slot]),'Inconsistent relation slots'
    fields=('relation','material','mask','active','strain_relation','volume_relation')
    names=[k for k in fields if k in result['features']]
    attributes=(torch.cat([result['features'][k].transpose(0,1).reshape(len(inc),-1).double() for k in names],1)
                if len(inc) else torch.empty(0,0,dtype=torch.float64))
    keys=[tuple([int(layout['relation_kind'][i]),*inc[i].tolist(),*attributes[i].tolist()]) for i in range(len(inc))]
    order=torch.tensor(sorted(range(len(inc)),key=keys.__getitem__),dtype=torch.long)
    layout['incidence']=inc[order];layout['relation_kind']=layout['relation_kind'][order]
    for key in names:result['features'][key]=result['features'][key][:,order]
    ids=result['scene']['values']['interaction_id'];canonical=torch.empty_like(ids)
    for value in torch.unique(ids):
        members=torch.where(ids==value)[0];canonical[members]=members.min()
    result['scene']['values']['interaction_id']=canonical
    return result


def compare_records(a,b,sections):
    import torch
    a=semantic_record(a);b=semantic_record(b)
    for key in ('incidence','relation_kind'):
        assert torch.equal(a['scene']['layout'][key],b['scene']['layout'][key]),'Physical graph changed'
    for key in a['scene']['values']:
        assert torch.allclose(a['scene']['values'][key],b['scene']['values'][key],atol=2e-6,rtol=0),key
    maximum=0.
    for section in sections:
        assert a[section].keys()==b[section].keys()
        for key in a[section]:
            x,y=a[section][key],b[section][key]
            assert x.shape==y.shape,(section,key)
            if x.numel():maximum=max(maximum,float((x.double()-y.double()).abs().max()))
    return maximum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--official-manifest',type=Path)
    a=p.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda('cuda:0',ROOT)
    import torch,warp as wp,newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.augmentation_data import load_reference,advance
    from wp_vbd.multirate_data import load_reference as official_load,advance as official_advance
    from wp_vbd.mixed_experiment import select
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.full_demo_course import device_window
    from wp_vbd.cached_dynamics import cache_frame,pack_graphs,predict,capture_prefix,CapturedPrefix,move_proposal,device_values
    torch.set_num_threads(1);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args,**kwargs):raise AssertionError('Native solvers or learned layers in the physical prefix are forbidden')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        old=cls.__init__
        @functools.wraps(old)
        def blocked(*args,**kwargs):return forbid()
        cls.__init__=blocked;cls.step=forbid
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).cuda().eval();model.load_state_dict(saved['model'],strict=True)
    rows={r['dataset_id']:r for r in json.loads(a.collection.read_text())['scenes']};cases=[]
    official_rows={r['dataset_id']:r for r in json.loads(a.official_manifest.read_text())['scenes']} if a.official_manifest else {}
    for item in json.loads(a.manifest.read_text())['items']:
        data=torch.load(item['path'],map_location='cpu',weights_only=True);frame=data['frames'][0]
        native=item['dataset'] not in rows;row=(official_rows if native else rows)[item['dataset']]
        scene,states=(official_load(row,wp,newton,'cuda:0') if native else load_reference(row['path'],wp,newton,'cuda:0',state_device='cpu'))
        idx=frame['provenance']['index'];dt=frame['dt'];span=frame['provenance'].get('stride',1);window=device_window(states,idx,span,'cuda:0')
        initial=select(window,slice(0,1));target=select(window,slice(span,span+1))
        if native:
            from wp_vbd.multirate_window import reference_grid
            grid,_=reference_grid(row['path'],row['reference_dt']);durations=(grid.times[idx+1:idx+span+1]-grid.times[idx:idx+span]).tolist()
        else:durations=[dt/span]*span
        actions=inputs_for_span(window,0,span,durations=durations)
        call=lambda:official_advance(model,row,scene,initial.clone(),actions,dt,wp) if native else advance(model,scene,initial.clone(),actions,dt,wp)
        original=model.direct_response.forward;result={}
        def verify(backbone,sc,seed,start,h,**kwargs):
            record=cache_frame(backbone,sc,seed,start,h,target,frame['provenance'],kwargs,model.config)
            result['cache_reconstruction_max_error']=compare_records(frame,record,('features','seed','start','target'))
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                direct=original(backbone,sc,seed.detach(),start.detach(),h,**kwargs,apply_contact=False)
                velocity=model.direct_response.last_velocity
                if sc.metadata.get('history_contract')=='rod_compliant_alm_v1':
                    from wp_vbd.rod_solver import move
                elif not hasattr(sc,'geometry_oracle'):
                    from wp_vbd.mixed_solver import apply_update as move
                else:
                    from wp_vbd.rigid_contact_solver import move
                test=torch.randn_like(seed.x).repeat(1,1,2)
                test[...,:3]*=.002*sc.length;test[...,3:]*=.005;test=(test*sc.dof[None]).requires_grad_()
                trial=move(sc,seed.detach(),test,torch.ones_like(seed.x[...,0]))
                fit_x,fit_q=move_proposal(sc,seed.detach(),test,device_values(record['motion'],'cuda:0'))
                g0=torch.autograd.grad(trial.x.square().mean()+trial.q.square().mean(),test)[0]
                g1=torch.autograd.grad(fit_x.square().mean()+fit_q.square().mean(),test)[0]
                result['nonzero_geometry_max_error']=max(float((trial.x-fit_x).abs().max()),float((trial.q-fit_q).abs().max()))
                result['nonzero_geometry_gradient_max_error']=float((g0-g1).abs().max())
                result['proposal_geometry_mode']=record['motion']['mode']
                pose=move(sc,seed.detach(),direct,torch.ones_like(seed.x[...,0]))
                direct_value=direct.detach().clone();velocity_value=velocity.detach().clone()
                pose_x,pose_q=pose.x.detach().clone(),pose.q.detach().clone()
                (direct.square().mean()+velocity.square().mean()+pose.x.square().mean()+.1*pose.q.square().mean()).backward()
                grad=model.protected_response.hierarchy.encoder[0].query.weight.grad.detach().clone()
                model.zero_grad(set_to_none=True)
                model.direct_response.forward=original
                cached,cached_delta,cached_velocity=predict(model,pack_graphs([record],'cuda:0'))
                (cached_delta.square().mean()+cached_velocity.square().mean()+cached.x.square().mean()+.1*cached.q.square().mean()).backward()
                cached_grad=model.protected_response.hierarchy.encoder[0].query.weight.grad
            result.update(proposal_max_error=float((direct_value-cached_delta.detach()).abs().max()),
                velocity_max_error=float((velocity_value-cached_velocity.detach()).abs().max()),
                decoded_position_max_error=float((pose_x-cached.x.detach()).abs().max()),
                decoded_orientation_max_error=float((pose_q-cached.q.detach()).abs().max()),
                encoder_gradient_max_error=float((grad-cached_grad).abs().max()))
            result['record']=record
            raise CapturedPrefix()
        model.direct_response.forward=verify
        try:
            with torch.no_grad():call()
        except CapturedPrefix:pass
        finally:model.direct_response.forward=original
        with torch.no_grad():
            model.protected_response.hierarchy.encoder[0].query.weight.add_(.1)
            model.direct_response.local[-1].weight.add_(.1)
        hooks=[module.register_forward_pre_hook(forbid) for module in model.modules() if isinstance(module,(torch.nn.Linear,torch.nn.LayerNorm))]
        try:
            with torch.no_grad():
                other=capture_prefix(model,call,target,frame['provenance'])
        finally:
            for hook in hooks:hook.remove()
        baseline=result.pop('record')
        result['contact_row_order_changed']=not torch.equal(baseline['scene']['layout']['incidence'],other['scene']['layout']['incidence'])
        result['prefix_weight_change_max_error']=compare_records(baseline,other,('features','seed','start'))
        print(item['family'],result,flush=True)
        assert result['cache_reconstruction_max_error']<2e-6,result
        assert result['proposal_max_error']<2e-6 and result['velocity_max_error']<2e-6,result
        assert result['decoded_position_max_error']<2e-6 and result['decoded_orientation_max_error']<2e-6,result
        assert result['nonzero_geometry_max_error']<2e-6 and result['nonzero_geometry_gradient_max_error']<2e-6,result
        assert result['encoder_gradient_max_error']<2e-6 and result['prefix_weight_change_max_error']<2e-6,result
        cases.append(dict(family=item['family'],**result));model.load_state_dict(saved['model'],strict=True)
    report=dict(status='PASS',device='cuda:0',cases=cases,
        native_solver_calls=0,neural_layers_in_cached_prefix=0,
        scope='Same-device live A1 and pre-contact neural proposal/gradient equivalence. Online contact filtering, candidate acceptance and autonomous task quality are not replaced by this cache test.')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()

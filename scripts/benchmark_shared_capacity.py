"""Measure configurable shared response capacity on complete recorded assets.

Larger candidates are freshly initialized. Their timing/gradients do not
certify learned behavior or inherit the selected checkpoint's coverage.
"""
import argparse
import copy
import hashlib
import json
import os
import resource
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--probe-updates',type=int,default=0,
                        help='Actual small training probe for fresh candidates only; never selected coverage')
    parser.add_argument('--widths',type=int,nargs='+',default=[32,64,128,256],choices=(32,64,128,256,648))
    parser.add_argument('--save-probe-dir',type=Path)
    parser.add_argument('--data',type=Path,nargs='+',default=[ROOT/'.local/coupling_v3/data/mixed_08.npz',ROOT/'.local/shared_multitype_reference_v20/softbody_train_512.npz'])
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if args.probe_updates<0:parser.error('Nonnegative probe update count required')
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs,loss
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    settings={32:('baseline32',32,4,3,2),64:('candidate64',64,4,3,2),
              128:('candidate128',128,8,4,2),256:('candidate256',256,8,6,4),
              648:('candidate648',648,12,6,4)}
    rows=[]
    for width in args.widths:
        label,width,heads,enc,dec=settings[width]
        torch.manual_seed(20261102)
        config=copy.deepcopy(stored['config']['model'])
        config.update(protected_width=width,hierarchy_heads=heads,
                      hierarchy_encoder_layers=enc,hierarchy_decoder_layers=dec)
        model=MixedSolver(config).to(args.device).eval()
        if width==32:
            model.load_state_dict(stored['model'])
            implicit=MixedSolver(stored['config']['model'])
            implicit.load_state_dict(stored['model'])
            assert model.state_dict().keys()==implicit.state_dict().keys()
            assert all(torch.equal(value.cpu(),implicit.state_dict()[name]) for name,value in model.state_dict().items())
            del implicit
        for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
        probe=[]
        if width!=32 and args.probe_updates:
            scene,states=load_sample(args.data[0],args.device)
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.)
            for step in range(args.probe_updates):
                optimizer.zero_grad(set_to_none=True)
                index=60+step
                current=controlled_start(scene,select(states,slice(index,index+1)),states,index)
                predicted,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
                assert bool(diagnostic['accepted'].all())
                objective=loss(scene,predicted,select(states,slice(index+1,index+2)))
                objective.backward()
                parameters=[p for p in model.parameters() if p.requires_grad and p.grad is not None]
                assert parameters and all(bool(torch.isfinite(p.grad).all()) for p in parameters)
                coverage={key:sum(int(torch.count_nonzero(p.grad)) for name,p in model.named_parameters()
                              if name.startswith('protected_response.'+key) and p.grad is not None)
                          for key in ('hierarchy.encoder','hierarchy.decoder','hierarchy.readout','hierarchy.material','coarse_response','encoder','ports','factor','transport')}
                torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                optimizer.step()
                probe.append({'update':step+1,'index':index,'loss':float(objective.detach()),
                              'nonzero_gradient_scalars_by_module':coverage})
                print(json.dumps({'candidate':label,'training_probe':probe[-1]}),flush=True)
            del scene,states,current,predicted,objective,optimizer,parameters
        row={'label':label,'width':width,'heads':heads,'encoder_layers':enc,'decoder_layers':dec,
             'active_neural_parameters':sum(p.numel() for p in model.protected_response.parameters()),
             'hierarchy_parameters':sum(p.numel() for p in model.protected_response.hierarchy.parameters()),
             'current_shared_head_parameters':sum(p.numel() for p in model.protected_response.coarse_response.parameters()),
             'initialization':'selected_checkpoint' if width==32 else 'fresh_before_probe',
             'probe_optimizer_updates':len(probe),'training_probe':probe,'new_training_admissions':0,'cases':[]}
        if probe and args.save_probe_dir:
            args.save_probe_dir.mkdir(parents=True,exist_ok=True)
            destination=args.save_probe_dir/(label+'_probe.pt')
            if destination.exists():raise FileExistsError(destination)
            torch.save({'model':model.state_dict(),'model_config':config,'probe':probe,
                        'selected_official_demo_count':0,'scope':'Fresh capacity training probe only; no inherited official coverage or production selection.'},destination)
            row['probe_checkpoint']=str(destination)
            row['probe_checkpoint_sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
        for path in args.data:
            scene,states=load_sample(path,args.device)
            index=60
            current=controlled_start(scene,select(states,slice(index,index+1)),states,index)
            def sync():
                if args.device.startswith('cuda'):torch.cuda.synchronize()
            model.zero_grad(set_to_none=True)
            if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
            sync();begin=time.perf_counter()
            predicted,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
            sync();forward=time.perf_counter()-begin
            objective=loss(scene,predicted,select(states,slice(index+1,index+2)))
            sync();begin=time.perf_counter();objective.backward();sync()
            backward=time.perf_counter()-begin
            gradients=[p.grad for p in model.protected_response.parameters() if p.grad is not None]
            assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
            assert bool(torch.isfinite(objective))
            case={'path':str(path),'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'nodes':scene.n,'relations':len(scene.layout.incidence),
                  'forward_seconds':forward,'backward_seconds':backward,
                  'accepted':bool(diagnostic['accepted'].all()),'finite_gradients':True,
                  'nonzero_gradient_scalars':sum(int(torch.count_nonzero(g)) for g in gradients),
                  'loss_diagnostic_not_quality_comparison':float(objective.detach())}
            if args.device.startswith('cuda'):case['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
            row['cases'].append(case)
            print(json.dumps({'candidate':label,**case}),flush=True)
            del scene,states,current,predicted,objective,gradients
        row['process_peak_host_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        rows.append(row);del model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    report={'status':'CAPACITY_FORWARD_BACKWARD_MEASURED','device':args.device,
            'parent_checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'candidates':rows,'default_configuration_state_dict_bitexact':True if 32 in args.widths else None,
            'probe_optimizer_updates':sum(r['probe_optimizer_updates'] for r in rows),'new_training_admissions':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Complete recorded assets, one physical prediction and real backward per candidate/case. Optional real optimizer probes are reported separately and discarded after measurement; no production checkpoint or trained official coverage. Single concurrent-host observations are not isolated speed, generalization, full-rollout or realtime certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'parameters':{r['label']:r['active_neural_parameters'] for r in rows}}),flush=True)


if __name__=='__main__':main()

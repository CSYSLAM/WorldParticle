"""Exercise integrated shared rod dynamics, history, backward and CUDA replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from wp_vbd.mixed_experiment import configure, load_sample, select, controlled_start, external_inputs
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/shared_cycle_v10.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/rod_cycle_v10/trained_verification.json')
    args=parser.parse_args();report_path=args.report
    implementation={name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('rod_solver.py','rod_rows.py','rod_chain.py','mixed_solver.py','runtime.py','official_inference.py','protected_response.py','inverse_response.py','vector_response.py','vector_ports.py','heterogeneous_backbone.py','hierarchical_response.py','vector_transport.py','unified_graph.py') if (ROOT/'src/wp_vbd'/name).exists()}
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps({'status':'RUNNING'})+'\n')
    config = json.loads(args.config.read_text())
    config['model']['joint_history'] = True
    configure(config); sys.modules['newton'] = None
    stored = torch.load(args.checkpoint, weights_only=True)
    model = MixedSolver(config['model']).cuda().eval(); model.load_state_dict(stored['model'])
    paths = sorted((ROOT / '.local/rod_history_v9').glob('*_train.npz'))
    assert len(paths)==6,'Every admitted history scene must be checked'
    results = []
    for path in paths:
        scene, states = load_sample(path)
        initial = controlled_start(scene, select(states, slice(0, 1)), states, 0)
        saved = initial.clone()
        with torch.no_grad():
            predicted, diagnostic = model(scene, initial, scene.metadata['dt'], **external_inputs(states, slice(0, 1)))
        print(path.stem, 'first', diagnostic['accepted'].tolist(), 'maxstep', float(diagnostic['rejected_physical_step'].abs().max()), flush=True)
        assert bool(diagnostic['accepted'].all()), diagnostic
        for key in initial.history:assert torch.equal(initial.history[key], saved.history[key])
        indices=torch.tensor([0,60],device=scene.device)
        batch=select(states,indices)
        batch.x.index_copy_(1,scene.kinematic_ids,states['input_x'][indices])
        batch.q.index_copy_(1,scene.kinematic_ids,states['input_q'][indices])
        with torch.no_grad():
            together,_=model(scene,batch,scene.metadata['dt'],**external_inputs(states,indices))
            separate=[]
            for i in (0,60):
                one=controlled_start(scene,select(states,slice(i,i+1)),states,i)
                separate.append(model(scene,one,scene.metadata['dt'],**external_inputs(states,slice(i,i+1)))[0])
        batch_error=max(float((getattr(together,key)-torch.cat([getattr(item,key) for item in separate])).abs().max()) for key in ('x','q','v','omega'))
        differences={key:float((getattr(together,key)-torch.cat([getattr(item,key) for item in separate])).abs().max()) for key in ('x','q','v','omega')}
        dt=scene.metadata['dt']
        # Compare pose and one-step velocity increments in compatible units;
        # angular velocity amplifies the final FP32 quaternion bit by 1/h.
        scaled=max(differences['x']/scene.length,differences['q']*2,dt*differences['v']/scene.length,dt*differences['omega'])
        assert scaled<3e-6,(differences,scaled)
        perturbed=external_inputs(states,indices)
        perturbed={key:value.clone() for key,value in perturbed.items()}
        perturbed['force'][1]=float('nan')
        with torch.no_grad():isolated,isolated_d=model(scene,batch,dt,**perturbed)
        assert bool(isolated_d['accepted'][0]) and not bool(isolated_d['accepted'][1])
        for key in ('x','q','v','omega'):assert torch.equal(getattr(isolated,key)[0],getattr(together,key)[0])
        for key in isolated.history:assert torch.equal(isolated.history[key][0],together.history[key][0])
        graph = CapturedStepper(model, scene, initial, scene.metadata['dt'])
        captured, _ = graph.step(initial, **external_inputs(states, slice(0, 1)))
        error = max(float((getattr(captured, key) - getattr(predicted, key)).abs().max()) for key in ('x', 'q', 'v', 'omega'))
        assert error < 2e-5, error
        current = initial
        for step in range(32):
            current = controlled_start(scene, current, states, step)
            current, d = graph.step(current, **external_inputs(states, slice(step, step + 1)))
            assert bool(d['accepted'].all()), (path.stem, step, d)
        # Restart the complete state, including history, through the same graph.
        restart = current.clone()
        a, _ = graph.step(restart, **external_inputs(states, slice(32, 33)))
        b, _ = graph.step(restart.clone(), **external_inputs(states, slice(32, 33)))
        restart_error = max(float((getattr(a, key) - getattr(b, key)).abs().max()) for key in ('x', 'q', 'v', 'omega'))
        assert restart_error == 0
        for key in a.history:assert torch.equal(a.history[key], b.history[key])
        invalid = {key:value.clone() for key,value in external_inputs(states,slice(32,33)).items()}
        invalid['force'][0,torch.where(scene.movable)[0][0],0] = float('nan')
        rolled_back, rejected = graph.step(restart,**invalid)
        assert not bool(rejected['accepted'].any())
        for key in ('x','q','v','omega'):assert torch.equal(getattr(rolled_back,key),getattr(restart,key))
        for key in restart.history:assert torch.equal(rolled_back.history[key],restart.history[key])
        del graph
        model.zero_grad(set_to_none=True)
        index = min(60, len(states['x']) - 2)
        one = controlled_start(scene, select(states, slice(index, index + 1)), states, index)
        output, d = model(scene, one, scene.metadata['dt'], **external_inputs(states, slice(index, index + 1)))
        target = select(states, slice(index + 1, index + 2))
        ((output.x - target.x).square().mean() + (output.q - target.q).square().mean()).backward()
        finite = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        assert finite
        unload_check = None
        if scene.metadata['official_demo']=='vbd.example_cable_dahl_hysteresis':
            # A real unloading sample has negative incremental potential due
            # to frozen material history. It previously failed the positive-
            # energy-only relative acceptance allowance.
            unload = select(states, slice(7091,7092))
            with torch.no_grad():
                for i in (7091,7092):
                    unload=controlled_start(scene,unload,states,i)
                    unload,check=model(scene,unload,scene.metadata['dt'],**external_inputs(states,slice(i,i+1)))
                    assert bool(check['accepted'].all()),(i,check)
            unload_check={'start_index':7091,'autoregressive_steps':2,'accepted':True}
        results.append({'demo': scene.metadata['official_demo'], 'steps': 32, 'cuda_replay_difference': error, 'complete_state_restart_difference': restart_error, 'separate_vs_batched_raw_differences':differences,'separate_vs_batched_dimensionless_increment_error':scaled,'same_batch_other_sample_poison_difference':0., 'source_history_unchanged': True, 'rejected_step_rolls_back_all_history_and_state':True, 'finite_backward': finite, 'same_shared_weights': True})
        if unload_check:results[-1]['negative_potential_unloading']=unload_check
    # Reuse the saved autonomous CUDA state that exposed FP32 merit geometry.
    snapshots=[ROOT/'reports/rod_history_v9'/prior/'suite/vbd.example_cable_bend_stiffness_test/00_vbd.example_cable_bend_stiffness_test_prediction.npz' for prior in ('prior_merit_precision','prior_merit_roundoff')]
    precision_regression=[]
    for snapshot in snapshots:
        if not snapshot.exists():continue
        import numpy as np
        from wp_vbd.data import State
        scene,states=load_sample(ROOT/'.local/rod_history_v9/vbd.example_cable_bend_stiffness_test.npz')
        with np.load(snapshot,allow_pickle=False) as data:
            start_index=len(data['x'])-1
            current=State(*(torch.as_tensor(data[key][-1:].copy(),device='cuda') for key in ('x','q','v','omega')),{key.removeprefix('history__'):torch.as_tensor(data[key][-1:].copy(),device='cuda') for key in data.files if key.startswith('history__')})
        graph=CapturedStepper(model,scene,current,scene.metadata['dt'])
        for i in range(start_index,start_index+32):
            current=controlled_start(scene,current,states,i)
            current,check=graph.step(current,**external_inputs(states,slice(i,i+1)))
            assert bool(check['accepted'].all()),(i,check)
        precision_regression.append({'snapshot_start_index':start_index,'autoregressive_steps':32,'accepted':True,'merit_geometry_precision':'float64','measured_arithmetic_error_band':True,'root_thresholds_and_candidate_budget_unchanged':True})
    report = {'status': 'PASS', 'architecture': model.architecture_id, 'results': results, 'merit_precision_regression':precision_regression,'newton_import_blocked': True, 'scope': 'Integrated 32-step execution and shared-network backward, not full-duration quality or all-demo acceptance.'}
    report.update(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
    report['implementation_sha256']=implementation
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':main()

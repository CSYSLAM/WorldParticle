"""Measure actual cached GPU optimizer steps, including batch assembly/upload."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import statistics

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--batch-sequences',type=int,default=4);a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda('cuda:0',ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import sequence_loss
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    budget=GpuBudget('cuda:0',12.)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).cuda().train();model.load_state_dict(saved['model'],strict=True)
    for name,param in model.named_parameters():param.requires_grad_(name.startswith(('protected_response.hierarchy.','direct_response.')))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-6)
    manifest=json.loads(a.manifest.read_text());items=[];loaded=time.perf_counter()
    for row in manifest['items']:
        data=torch.load(row['path'],map_location='cpu',weights_only=True)
        for seq in data['sequences']:items.append(dict(frames=[data['frames'][i] for i in seq['frames']],context=seq['context']))
    loading=time.perf_counter()-loaded;chosen=[items[i%len(items)] for i in range(a.batch_sequences)]
    rows=[]
    for iteration in range(a.repeats+1):
        torch.cuda.synchronize();began=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        value,detail=sequence_loss(model,chosen,'cuda:0',backward=True,balance=1.)
        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite cached optimizer gradient')
        optimizer.step();model.direct_response.project_parameters();torch.cuda.synchronize()
        rows.append(dict(iteration=iteration,seconds=time.perf_counter()-began,loss=float(value),gradient_norm=float(norm),
                         supervised_frames=detail['supervised_frames'],reference_context_frames=detail['reference_context_frames']))
        budget.observe();print(json.dumps(rows[-1]),flush=True)
    report=dict(status='PASS',device=torch.cuda.get_device_name(),batch_sequences=len(chosen),
        cache_load_seconds=loading,cache_build_seconds=manifest['cache_build_seconds'],
        warmup=rows[0],steps=rows[1:],median_optimizer_seconds=statistics.median(r['seconds'] for r in rows[1:]),
        native_calls_in_optimizer_loop=0,gpu=budget.report(),
        scope='Pilot cached teacher-conditioned proposals. Includes CPU batch assembly, upload, current shared encoding, past encoding, backward and optimizer. Cache build/load reported separately; not an autonomous task or full-course ETA.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print('Cached GPU benchmark complete',flush=True)


if __name__=='__main__':main()

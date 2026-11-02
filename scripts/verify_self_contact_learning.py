"""Check optimizer isolation and empty native geometry array conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.native_array import native_tensor
    from wp_vbd.self_contact_learning import configure_parameters,assert_frozen,EMBEDDING,HEAD
    torch.set_num_threads(1)
    wp.init()
    arrays=[]
    for dtype in (wp.int32,wp.float32,wp.vec3,wp.quat,wp.transform):
        for length in (0,2):
            array=wp.zeros(length,dtype=dtype,device='cpu')
            converted=native_tensor(wp,array)
            assert converted.shape==array.numpy().shape
            assert np.array_equal(converted.numpy(),array.numpy())
            if length:assert torch.equal(converted,wp.to_torch(array))
            arrays.append({'dtype':str(dtype),'length':length,'shape':list(converted.shape)})
    checkpoint=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=MixedSolver(stored['config']['model']);model.load_state_dict(stored['model'])
    before={name:value.clone() for name,value in model.state_dict().items()}
    groups,effective=configure_parameters(model,typed_self=True)
    optimizer=torch.optim.AdamW(groups,lr=1e-4)
    trainable=dict((n,p) for n,p in model.named_parameters() if p.requires_grad)
    untouched=[k for k in range(16) if k not in (9,10)]
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        # Deliberately request nonzero gradients at every embedding row.
        objective=sum((p+1.).square().sum() for p in trainable.values())
        objective.backward()
        gradient=trainable[EMBEDDING].grad
        assert torch.count_nonzero(gradient[untouched])==0
        assert all(float(gradient[k].norm())>0 for k in (9,10))
        optimizer.step()
        assert_frozen(model,before,typed_self=True)
    changed={str(k):float((model.state_dict()[EMBEDDING][k]-before[EMBEDDING][k]).norm()) for k in (9,10)}
    assert all(value>0 for value in changed.values())
    assert any(not torch.equal(before[n],v) for n,v in model.state_dict().items() if n.startswith(HEAD))
    # A nonzero decay would move rows even if their gradient was zero.
    probe=torch.nn.Parameter(before[EMBEDDING].clone())
    bad=torch.optim.AdamW([probe],lr=1e-4,weight_decay=.1)
    probe.grad=torch.zeros_like(probe);bad.step()
    assert not torch.equal(probe[untouched],before[EMBEDDING][untouched])
    result={'status':'PASS','empty_and_nonempty_native_array_cases':arrays,
            'effective_trainable_parameters':effective,
            'pytorch_trainable_parameter_storage':sum(p.numel() for p in trainable.values()),
            'optimizer_steps_in_isolated_probe':3,'unrelated_fourteen_rows_bitexact':True,
            'all_other_nn_tensors_bitexact':True,'typed_row_change_norms':changed,
            'nonzero_decay_counterexample_confirmed':True,
            'production_checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'production_checkpoint_updates':0,'new_training_admissions':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'CPU array ABI and optimizer isolation only. Artificial gradients do not establish physical VF/EE learning or selected production updates.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

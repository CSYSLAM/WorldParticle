"""Check the new physical memory finalizer on actual authored rod substeps."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch

from wp_vbd.joint_history import DahlMemory, begin_dahl, commit_dahl
from wp_vbd.reference_tape import read_tape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, default=ROOT / '.local/official_substeps_smoke/vbd.example_cable_dahl_hysteresis')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/official_substeps/dahl_tape_verification.json')
    args = parser.parse_args()
    with np.load(args.tape / 'static.npz', allow_pickle=False) as data:
        values = {key.removeprefix('solver0__'): torch.as_tensor(data[key].copy()) for key in data.files if data[key].dtype.kind in 'biuf'}
    # The tape records actual cached/rest geometry and material slot layout;
    # these are labels for this independent check, not runtime model inputs.
    types = values['model__joint_type']
    starts = values['definition__joint_constraint_start'].long()
    material = values['definition__joint_material_k']
    enabled = values['model__joint_enabled']
    eps = values['definition__joint_dahl_eps_max']
    tau = values['definition__joint_dahl_tau']
    # ROD is the six-DOF, four-structural-slot path. FREE roots have zero slots.
    rod = values['definition__joint_constraint_dim'] == 4
    ids = torch.where(rod)[0]
    stiffness = torch.stack((material[starts[ids] + 2], material[starts[ids] + 2], material[starts[ids] + 3]), -1)
    errors, count, live_history = {}, 0, 0
    for arrays, metadata in read_tape(args.tape):
        if metadata['solver_slot'] != 0:
            raise ValueError('This material-law verifier requires a single VBD slot')
        before = lambda key: torch.from_numpy(arrays['aux_before__' + key])[ids]
        after = lambda key: torch.from_numpy(arrays['aux_after__' + key])[ids]
        memory = DahlMemory(before('joint_kappa_prev'), before('joint_dkappa_prev'), before('joint_sigma_prev'))
        # These scenes have fixed roots and prescribed twist tips. The pinned
        # Dahl begin kernel reads solver.body_q_prev, so its start strain is
        # the preceding finalizer's saved kappa (also on moved kinematic tips).
        # A first/reset step rebases to that step's actual start geometry;
        # the default initial cantilevers have zero strain.
        reset = bool(arrays['aux_before___rigid_pose_rebaseline_mask'].any())
        current = torch.zeros_like(memory.kappa) if reset else memory.kappa
        frozen, sigma, tangent = begin_dahl(memory, current, stiffness, eps[ids], tau[ids], enabled[ids], torch.full_like(enabled[ids], reset))
        predicted = commit_dahl(frozen, after('joint_kappa_prev'), stiffness, eps[ids], tau[ids], enabled[ids])
        checks = {'begin_stress': (sigma, after('joint_sigma_start')), 'begin_tangent': (tangent, after('joint_C_fric')), 'final_stress': (predicted.stress, after('joint_sigma_prev')), 'final_increment': (predicted.increment, after('joint_dkappa_prev'))}
        for key, (actual, expected) in checks.items():
            errors[key] = max(errors.get(key, 0.), float((actual - expected).abs().max()))
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=4e-6)
        live_history += int(after('joint_sigma_prev').abs().max() > 0)
        count += 1
    assert count > 0 and live_history > 0
    report = {'status': 'PASS', 'authored_substeps_checked': count, 'nonzero_history_substeps': live_history, 'max_absolute_errors': errors, 'scope': 'Actual authored Dahl cantilever trace; begin-state geometry is restricted to its unchanged previous-pose convention. Not a full new-model rod rollout.'}
    report['device'] = 'cpu'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

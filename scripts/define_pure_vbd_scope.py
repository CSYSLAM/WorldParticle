"""Freeze current pure-VBD scope separately from the historical51 inventory."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
NEWTON=Path('/home/oem/code/engine/newton')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'configs/pure_vbd_demo_scope.json')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    inventory=json.loads((ROOT/'reports/official_demos/coverage.json').read_text())
    excluded={
        'cloth.example_cloth_franka':'Featherstone robot and externally integrated VBD cloth',
        'softbody.example_softbody_franka':'Featherstone robot and externally integrated VBD soft body',
        'multiphysics.example_franka_cable_ik_pick_place':'MuJoCo rigid entry and VBD cable in proxy coupling',
        'multiphysics.example_mujoco_franka_vbd_cable_admm_solver':'MuJoCo/VBD ADMM coupling',
        'multiphysics.example_mujoco_vbd_admm_solver':'MuJoCo/VBD ADMM coupling',
        'multiphysics.example_mujoco_vbd_coupled_solver':'MuJoCo/VBD proxy coupling',
        'multiphysics.example_proxy_joint_gripper':'MuJoCo/VBD proxy joint coupling',
        'multiphysics.example_vbd_mpm_coupled_solver':'VBD/MPM coupling',
        'multiphysics.example_xpbd_vbd_coupled_solver':'XPBD/VBD proxy coupling'}
    ids={row['id'] for row in inventory['examples']}
    assert len(ids)==51 and set(excluded)<ids
    evidence={}
    for row in inventory['examples']:
        path=NEWTON/row['source'];raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row['source_sha256']
        source=raw.decode();tree=ast.parse(source);calls=[]
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call):continue
            name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
            if name.startswith('Solver'):
                calls.append({'symbol':name,'line':node.lineno})
        evidence[row['id']]={'source':row['source'],'sha256':row['source_sha256'],'solver_constructor_symbols':calls,
            'classification':'excluded_external_dynamics' if row['id'] in excluded else 'standalone_vbd_path',
            'reason':excluded.get(row['id'],'Use the VBD branch and one VBD dynamics owner; no external physics backend is stepped.'),
            'optional_non_vbd_comparison_branches_excluded':True}
    result={'scope':'pure_vbd_only','user_instruction':'只用把纯VBD的相关demo全部拿过来训练；带其他求解器耦合的先不要放',
        'newton_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=NEWTON,text=True).strip(),
        'historical_inventory_count':51,'target_demo_count':len(ids-set(excluded)),
        'target_demos':sorted(ids-set(excluded)),'excluded_demos':sorted(excluded),
        'exclusion_reasons':excluded,'source_evidence':evidence,
        'scope_note':'Pure means the executed dynamics path. Basic demos with optional MuJoCo comparisons and multiphysics demos with a standalone VBD branch remain eligible on their standalone VBD path. The nine explicitly external-coupling examples, including their alternative baselines, are excluded. Same-model inter-object coupling and self-contact remain required.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('scope','historical_inventory_count','target_demo_count','excluded_demos')},indent=2))


if __name__=='__main__':main()

"""Declare independent native cloth trajectories and scene-level holdouts."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('New manifest required')
    rows=[]
    materials=[(400.,.00003,.004,.000004),(600.,.00008,.008,.00001),
               (1000.,.0002,.012,.00003),(800.,.0004,.015,.00006)]
    for m,(mem,bend,md,bd) in enumerate(materials):
        for j,angle in enumerate((-180.,-120.,120.,180.,240.)):
            length=(.32,.40,.45)[(m+j)%3]
            rows.append(dict(id=f'twist_train_{m:02d}_{j:02d}',case='twist',split='training',
                parameters=dict(resolution=16,length=length,width=(.16,.20,.24)[j%3],span=length*(.86 if j%2 else .9),
                    membrane=mem,bending=bend,membrane_damping=md,bending_damping=bd,density=(.18,.25,.35)[m%3],
                    angle=angle,turn_time=(1.2,1.6,2.,2.4,3.2)[j],hold_time=.6,settle_time=.6)))
    for j,angle in enumerate((210.,-150.,150.,-210.)):
        length=.42 if j%2==0 else .38
        rows.append(dict(id=f'twist_val_{j:02d}',case='twist',split='validation',parameters=dict(
            resolution=16,length=length,width=.22 if j%2==0 else .18,span=length*.88,membrane=800. if j%2==0 else 450.,
            bending=.00005 if j<2 else .00013,membrane_damping=.006,bending_damping=.000008,
            density=.24,angle=angle,turn_time=2.,hold_time=.6,settle_time=.6)))
    for j,(mem,bend,md,bd) in enumerate([(400.,.00002,.003,.000003),(600.,.00005,.004,.000006),
            (800.,.0001,.008,.000012),(1000.,.0002,.012,.000025),(600.,.0003,.015,.00005),
            (1000.,.0006,.03,.0002),(700.,.00007,.006,.000008),(900.,.00014,.01,.00002)]):
        rows.append(dict(id=f'grasp_{j:02d}',case='cloth',split='training' if j<6 else 'validation',parameters=dict(
            membrane_stiffness=mem,bending_stiffness=bend,membrane_damping=md,bending_damping=bd)))
        if j==7:rows[-1]['reference_iterations']=60
    result=dict(schema='independent_native_cloth_material_course_v46',status='DECLARED',
        checkpoint='outputs/cloth_v45/train_own_expert_stable/best.pt',iterations=40,refinement=4,
        grasp_source='outputs/cloth_v45/own_expert_evaluation/recordings/cloth',items=rows,
        split_contract='Entire native trajectories held out, including all their causal contexts and labels; no phase leakage',
        scope='24 twist/untwist and 8 matched Franka grasp native trajectories. Material parameters, dimensions and motion rates vary; no rigid or softbody source is removed.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Declared',len(rows),'native trajectories;',sum(r['split']=='training' for r in rows),'train;',sum(r['split']=='validation' for r in rows),'held out')


if __name__=='__main__':main()

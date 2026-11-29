"""Validate slow robot/cloth reference endpoints before cached supervision.

The limits describe the cloth manipulation course, not every Newton task.
Checking cloth geometry alone misses native rigid/mimic numerical failures.
"""
import torch


def audit_cloth_rigid_endpoints(data):
    if data.get('case')!='cloth':return {'applicable':False}
    report=dict(applicable=True,samples=0,maximum_speed_m_s=0.,
        maximum_angular_speed_rad_s=0.,maximum_step_m=0.)
    for index,sample in enumerate(data['samples']):
        frame=sample['frame'];mask=frame['scene']['values']['body'].bool()
        if not bool(mask.any()):continue
        target=frame['target'];start=frame['start']
        fields=(target['v'][:,mask],target['omega'][:,mask],target['x'][:,mask]-start['x'][:,mask])
        if not all(bool(torch.isfinite(field).all()) for field in fields):
            raise ValueError(f'Nonfinite native rigid reference at sample {index}')
        speed,angular,step=(float(field.norm(dim=-1).max()) for field in fields)
        if speed>=5 or angular>=50 or step>=.02:
            raise ValueError(f'Unsafe slow-cloth native rigid endpoint at sample {index}: '
                f'speed={speed:g} m/s, angular={angular:g} rad/s, step={step:g} m')
        report['samples']+=1
        report['maximum_speed_m_s']=max(report['maximum_speed_m_s'],speed)
        report['maximum_angular_speed_rad_s']=max(report['maximum_angular_speed_rad_s'],angular)
        report['maximum_step_m']=max(report['maximum_step_m'],step)
    return report

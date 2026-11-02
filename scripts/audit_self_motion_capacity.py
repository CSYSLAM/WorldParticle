"""Measure complete recorded particle-step and imposed-boundary travel."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_self_reference_paths import sha, visualization_units


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    with np.load(args.data,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata']));n=metadata['particle_count']
        x=archive['x'];velocity=archive['v'];commands=archive['input_pin_x'];previous=archive['history__pin_x_prev']
        reference_length=float(archive['reference_length'])
        mobile=archive['movable'][:n].astype(bool)
    maximum=0.;location=None;pin_maximum=0.;speed_dt=0.;additive_slack=0.;slack_location=None
    for first in range(0,len(x)-1,128):
        end=min(first+128,len(x)-1)
        displacement=np.linalg.norm(x[first+1:end+1,:n]-x[first:end,:n],axis=-1)
        assert np.isfinite(displacement).all()
        value=float(displacement.max(initial=0.))
        if value>maximum:
            maximum=value;step,particle=np.unravel_index(displacement.argmax(),displacement.shape)
            location={'physical_step':first+int(step),'particle':int(particle)}
        pin_travel=np.linalg.norm(commands[first:end]-previous[first:end],axis=-1)
        assert np.isfinite(pin_travel).all()
        pin_maximum=max(pin_maximum,float(pin_travel.max(initial=0.)))
        drift=np.linalg.norm(velocity[first:end,:n],axis=-1)*metadata['dt']
        speed_dt=max(speed_dt,float(drift.max(initial=0.)))
        needed=np.where(mobile[None],np.maximum(displacement-drift,0.),0.)
        extra=float(needed.max(initial=0.))
        if extra>additive_slack:
            additive_slack=extra;step,particle=np.unravel_index(needed.argmax(),needed.shape)
            slack_location={'physical_step':first+int(step),'particle':int(particle)}
    units=visualization_units(metadata['official_demo'])
    scale=units['source_to_render_length_scale']
    result={'status':'COMPLETE_RECORDED_SELF_PARTICLE_MOTION_CAPACITY_AUDITED','schema':'source_coordinates_v2',
            'demo':metadata['official_demo'],'units':units,
            'physical_steps':len(x)-1,'reference_length_source_units':reference_length,'physical_dt':metadata['dt'],
            'maximum_native_particle_endpoint_travel_source_units':maximum,'maximum_native_particle_endpoint_travel_location':location,
            'maximum_travel_particle_is_mobile':bool(mobile[location['particle']]) if location else None,
            'maximum_prescribed_command_travel_source_units':pin_maximum,'maximum_native_speed_times_dt_source_units':speed_dt,
            'maximum_responsive_additive_velocity_slack_needed_source_units':additive_slack,
            'maximum_responsive_additive_velocity_slack_location':slack_location,
            'recorded_query_motion_budget_source_units':metadata['self_contact_motion_budget'],
            'necessary_recorded_endpoint_envelope_source_units':max(maximum,pin_maximum),
            'render_coordinates':None if scale is None else {
                'reference_length_m':reference_length*scale,
                'maximum_native_particle_endpoint_travel_m':maximum*scale,
                'maximum_prescribed_command_travel_m':pin_maximum*scale,
                'maximum_responsive_additive_velocity_slack_needed_m':additive_slack*scale},
            'recorded_final_particle_metrics':{
                'maximum_speed_source_units_per_s':float(np.linalg.norm(velocity[-1,:n],axis=-1).max(initial=0.)),
                'bounding_box_diagonal_source_units':float(np.linalg.norm(np.ptp(x[-1,:n],axis=0))),
                'minimum_z_source_units':float(x[-1,:n,2].min())},
            'data_sha256':sha(args.data),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Necessary capacity for these recorded native endpoints and boundary commands, not a sufficient path certificate or a model prediction/resource admission. This audit changes no source state, label or query setting. Lengths retain source coordinates; visualization conversion does not imply mass units or a rescaling of any physical array.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

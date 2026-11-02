"""Replay causal prescribed-pose history against a full immutable source tape."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    from wp_vbd import math3d as so3,prescribed_motion as prescribed
    from wp_vbd.data import State
    from wp_vbd.reference_tape import read_tape
    torch.set_num_threads(1)
    manifest_path=args.tape/'manifest.json';manifest=json.loads(manifest_path.read_text())
    assert manifest['status']=='PHYSICAL_SUBSTEP_TRACE_READY' and manifest['vbd_instances']==1
    static_path=args.tape/manifest['static']['path']
    assert hashlib.sha256(static_path.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static_path,allow_pickle=False) as source:
        prefix='solver0__model__'
        mass=source[prefix+'body_mass'];flags=source[prefix+'body_flags']
        com=torch.as_tensor(source[prefix+'body_com'].copy(),dtype=torch.float64)
        assert len(mass)>0 and np.all(mass==0) and np.all(source[prefix+'body_inv_mass']==0)
        assert np.all(flags==1),'This audit requires explicit dynamic-flagged massless boundary ownership'
    count=len(mass);scene=SimpleNamespace(prescribed_ids=torch.arange(count))
    def state(pose,velocity,history):
        pose=torch.as_tensor(pose,dtype=torch.float64);velocity=torch.as_tensor(velocity,dtype=torch.float64)
        q=so3.normalize(pose[:,3:]);x=pose[:,:3]+so3.rotate(q,com)
        return State(x[None],q[None],velocity[None,:,:3],velocity[None,:,3:],history)
    previous=None;history=None;calls=0;command_changes=0;incoming_velocity_edits=0
    maximum_velocity_error=0.;maximum_angular_error=0.;maximum_command_travel=0.;first_velocity=None
    for data,timing in read_tape(args.tape):
        assert timing['sequence']==calls and timing['solver_slot']==0
        assert np.array_equal(data['model_input__body_flags'],flags)
        incoming_pose=data['input__body_q'];incoming_velocity=data['input__body_qd']
        output_pose=data['output__body_q'];output_velocity=data['output__body_qd']
        assert np.array_equal(incoming_pose,output_pose),'A prescribed body changed during the physical solve'
        current=state(incoming_pose,incoming_velocity,history)
        if history is None:
            history=prescribed.initialize(scene,current);current.history=history
            first_velocity=output_velocity.tolist()
        else:
            assert np.array_equal(data['aux_before__body_q_prev'],previous[0])
            command_changes+=int(not np.array_equal(incoming_pose,previous[0]))
            incoming_velocity_edits+=int(not np.array_equal(incoming_velocity,previous[1]))
            last=state(previous[0],previous[1],history)
            maximum_command_travel=max(maximum_command_travel,float((current.x-last.x).norm(dim=-1).max()))
        rebaseline=data['aux_before___rigid_pose_rebaseline_mask']
        assert np.array_equal(rebaseline,np.full(count,calls==0)),'Unexpected mid-episode native pose rebaseline'
        old=prescribed.previous(scene,current)
        context=SimpleNamespace(material_start=old,dt=timing['dt'])
        history,linear,angular=prescribed.commit(scene,current,current,context,torch.ones(1,dtype=torch.bool),
                                                dict(history),current.v,current.omega)
        target=state(output_pose,output_velocity,history)
        maximum_velocity_error=max(maximum_velocity_error,float((linear-target.v).abs().max()))
        maximum_angular_error=max(maximum_angular_error,float((angular-target.omega).abs().max()))
        assert maximum_velocity_error<2e-6 and maximum_angular_error<2e-6
        assert torch.equal(history['prescribed_x_prev'],target.x) and torch.equal(history['prescribed_q_prev'],target.q)
        assert np.array_equal(data['aux_after__body_q_prev'],output_pose)
        assert not np.any(data['aux_after___rigid_pose_rebaseline_mask'])
        previous=(output_pose.copy(),output_velocity.copy());calls+=1
    assert calls==manifest['physical_vbd_calls'] and calls>2
    result={'status':'COMPLETE_PRESCRIBED_RIGID_POSE_HISTORY_SOURCE_AUDITED','demo':manifest['id'],
            'physical_calls':calls,'body_count':count,'source_body_flags':flags.tolist(),
            'source_body_mass':mass.tolist(),'prescribed_pose_outputs_bitexact_to_commands':True,
            'command_changes_between_calls':command_changes,'incoming_velocity_edits_between_calls':incoming_velocity_edits,
            'first_call_rebaseline_output_velocities':first_velocity,'maximum_prescribed_command_travel_m':maximum_command_travel,
            'maximum_causal_history_linear_velocity_error':maximum_velocity_error,
            'maximum_causal_history_angular_velocity_error':maximum_angular_error,
            'accepted_com_pose_history_matches_native_auxiliary':True,
            'source_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'chunk_hashes_verified':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/prescribed_motion.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Full source-pose/history audit for explicit massless prescribed boundaries. This does not integrate mixed-scene prescribed history, qualify neural training data, validate contact response or certify native rollout quality.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

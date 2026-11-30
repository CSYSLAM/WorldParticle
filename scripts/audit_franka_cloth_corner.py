"""Check accepted one-corner cloth lift, contact and deformation; no dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--reference',type=Path,help='Matched pure VBD reference for descriptive/appearance comparisons, audit only')
    p.add_argument('--appearance-reference',type=Path,
                   help='Additional pure VBD appearance baseline; intersects, never relaxes, the matched-reference envelope')
    p.add_argument('--drape-fidelity', action='store_true',
                   help='Require the settled drape to stay close to the matched VBD reference')
    p.add_argument('--native-reference',action='store_true',help='Audit a declared continuous pure-VBD teacher; never certify it as model inference')
    p.add_argument('--acquisition-only',action='store_true',help='Screen a short pickup prefix; passing never certifies the full grasp/drape task')
    a=p.parse_args()
    if a.acquisition_only and a.reference:p.error('Acquisition-only screening has no late-drape reference comparison')
    if a.appearance_reference and not a.reference:p.error('An extra appearance baseline requires the matched physical reference')
    if a.drape_fidelity and not a.reference:
        p.error('Drape fidelity requires a matched pure VBD reference')
    run=json.loads((a.recording/'run.json').read_text())
    if a.native_reference:
        if (run['mode']!='continuous_pure_vbd_teacher' or run.get('learning_enabled',True)
                or run.get('nn_backbone_calls',-1)!=0 or run.get('native_dynamics_calls',0)<=0):
            raise ValueError('An independent continuous pure-VBD teacher is required')
    elif run['mode']!='shared_network_inference' or any(run['forbidden_solver_calls'].values()) or run['teacher_trajectory_reads']:
        raise ValueError('An independent shared-model recording is required')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    if newton_revision()!=run['newton_source']['revision']:
        raise ValueError('Use the recording Newton revision')
    import numpy as np
    import torch
    import warp as wp
    import newton
    from scipy.spatial.transform import Rotation
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options,TABLE_TOP,DURATION,TOOL_OFFSET
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.w1_bag_scene import deformation_metrics
    from wp_vbd.cloth_drape_metrics import drape_metrics
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):raise AssertionError('Saved-state audit executes no dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbid;cls.step=forbid
    style=run.get('grasp_style','side')
    e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
    if run['solver_configuration'].get('particle_enable_self_contact'):
        from wp_vbd.self_contact_scene import export_model as export_self
        scene=export_self(e.model,run['solver_configuration'],'research.franka_cloth_corner',newton,run['physical_dt'],'cpu',
            motion_budget=.012,full_surface=True,allow_mimic=True,broad_phase='kdtree')
    else:scene=export_model(e.model,run['solver_configuration'],'research.franka_cloth_corner',newton,run['physical_dt'],'cpu')
    scene.metadata['detection_motion_budget']=.012
    oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    with np.load(a.recording/'trajectory.npz') as z:
        x=z['particle_position'].astype(np.float64);bodies=z['body_pose'];times=z['physical_time'];faces=z['faces']
        material_rest=z['particle_material_rest'].astype(np.float64) if 'particle_material_rest' in z else z['particle_rest'].astype(np.float64)
    if len(times)<2:raise ValueError('Nonempty model rollout required')
    triangles=x[:,faces]
    edges=triangles[:,:,1:]-triangles[:,:,:1]
    area=np.linalg.norm(np.cross(edges[:,:,0],edges[:,:,1]),axis=-1)
    reference=material_rest[faces];reference_edges=reference[:,1:]-reference[:,:1]
    area_ratio=area/np.linalg.norm(np.cross(reference_edges[:,0],reference_edges[:,1]),axis=-1)[None]
    rest_gram=reference_edges@reference_edges.swapaxes(-1,-2)
    whitened=np.linalg.solve(np.linalg.cholesky(rest_gram)[None],edges)
    stretch=np.sqrt(np.linalg.eigvalsh(whitened@whitened.swapaxes(-1,-2)).clip(0))
    shapes=[deformation_metrics(x[0],value) for value in x]
    fingers=[i for i,label in enumerate(e.model.body_label) if 'finger' in label]
    wrist=next(i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1]=='fr3_link7')
    tools=Rotation.from_quat(bodies[:,wrist,3:]).apply(np.broadcast_to(TOOL_OFFSET,(len(times),3)).copy())+bodies[:,wrist,:3]
    axis=Rotation.from_quat(bodies[:,wrist,3:]).apply(np.tile([0.,0.,1.],(len(times),1)))
    downward_cosine=-axis[:,2]
    held=times>=(2.1 if style=='side' else 2.0)-1e-8
    if a.acquisition_only:held=times>=float(times[-1])-.25-1e-8
    settled=times>=max(2.1 if style=='side' else 2.0,float(times[-1])-.4)-1e-8
    drape=[drape_metrics(x[0],points,faces,e.corner_id) for points in x]
    rows=[]
    for i,(points,body) in enumerate(zip(x,bodies)):
        e.state_0.particle_q.assign(points.astype(np.float32));e.state_0.body_q.assign(body)
        state,com,_=native_state(e.model,e.state_0,wp)
        contacts=oracle.query(state)
        depth=contacts.soft.geometry(state,com)[-1][0]
        eligible=contacts.soft.mesh_force_filter(state,com)[0] if contacts.soft.mesh_force_filter is not None else torch.ones_like(depth,dtype=torch.bool)
        owners=contacts.soft.ports.owners[:,0]-e.model.particle_count
        dynamic=eligible&(owners>=0)&(owners<e.model.body_count)
        overlap=depth-contacts.soft.shape_margin
        patch=torch.isin(contacts.soft.corners,torch.tensor(e.patch_ids)).any(-1)
        active=eligible&(depth>0)
        rows.append(dict(time=float(times[i]),
            maximum_robot_cloth_overlap_m=max(0.,float(overlap[dynamic].max())) if bool(dynamic.any()) else 0.,
            finger_contact_rows=[int((active&(owners==finger)).sum()) for finger in fingers],
            patch_finger_contact_rows=[int((active&patch&(owners==finger)).sum()) for finger in fingers],
            corner_tool_distance_m=float(np.linalg.norm(points[e.corner_id]-tools[i])),
            minimum_cloth_vertex_z_m=float(points[:,2].min())))
        if i%60==0:print('geometry',i,'/',len(times)-1,flush=True)
    bilateral=np.array([all(count>0 for count in row['patch_finger_contact_rows']) for row in rows])
    finite=bool(np.isfinite(x).all() and np.isfinite(bodies).all() and np.isfinite(stretch).all())
    no_pins=bool((e.model.particle_mass.numpy()>0).all())
    reasons=[]
    if run['status']!='COMPLETE' or times[-1]<(1.1 if a.acquisition_only else e.duration)-1e-8:reasons.append('incomplete acquisition prefix' if a.acquisition_only else 'incomplete authored timeline')
    if not finite:reasons.append('nonfinite recorded state')
    if not no_pins:reasons.append('cloth contains fixed particles')
    if style=='overhead' and downward_cosine.min()<np.cos(np.deg2rad(10.)):
        reasons.append('gripper did not maintain its downward orientation')
    if x[-1,e.corner_id,2]-x[0,e.corner_id,2]<(.10 if a.acquisition_only else .22):reasons.append('corner did not lift by the required acquisition height' if a.acquisition_only else 'corner did not lift by 22 cm')
    if not a.acquisition_only and (not held.any() or (x[held,:,2].min()-.0015-TABLE_TOP)<.005):reasons.append('whole cloth is not clear of the table during hold')
    if held.any() and bilateral[held].mean()<.9:reasons.append('corner is not held by both fingers')
    if held.any() and max(rows[i]['corner_tool_distance_m'] for i in np.flatnonzero(held))>.05:reasons.append('corner lost gripper tracking')
    if area_ratio.min()<.25 or stretch.max()>1.6:reasons.append('excessive cloth collapse or stretch')
    if max(row['maximum_robot_cloth_overlap_m'] for row in rows)>.004:reasons.append('large robot-cloth overlap')
    if max(value['rms_m'] for value in shapes)<.008:reasons.append('cloth deformation is not visible')
    # These are scenario-specific appearance checks, not universal cloth
    # admissibility conditions. A rolled sheet can preserve all its areas.
    drape_width=min((drape[i]['panel_width_ratio'] for i in np.flatnonzero(settled)),default=None)
    drape_coherence=min((drape[i]['panel_normal_coherence'] for i in np.flatnonzero(settled)),default=None)
    width_lower=.55;width_upper=None;coherence_lower=.60;reference_summary=None
    fidelity=None
    if a.reference:
        ref_run=json.loads((a.reference/'run.json').read_text())
        if ref_run['mode']!='continuous_pure_vbd_teacher' or ref_run['status']!='COMPLETE':raise ValueError('Complete pure VBD reference required')
        if bool(ref_run['solver_configuration'].get('particle_enable_self_contact'))!=bool(run['solver_configuration'].get('particle_enable_self_contact')):
            raise ValueError('Reference self-contact policy must match')
        if run['solver_configuration'].get('particle_enable_self_contact'):
            for key in ('particle_self_contact_radius','particle_self_contact_margin','particle_self_contact_gap',
                        'particle_topological_contact_filter_threshold','particle_rest_shape_contact_exclusion_radius',
                        'particle_external_vertex_contact_filtering_map','particle_external_edge_contact_filtering_map'):
                if ref_run['solver_configuration'].get(key)!=run['solver_configuration'].get(key):
                    raise ValueError('Reference self-contact geometry/filter policy differs: '+key)
        if recorded_build_options(ref_run)!=recorded_build_options(run):raise ValueError('Reference material and asset parameters must match')
        with np.load(a.reference/'trajectory.npz') as z:
            rx=z['particle_position'];rt=z['physical_time']
            if not np.array_equal(faces,z['faces']) or not np.array_equal(x[0].astype(np.float32),rx[0]):raise ValueError('Reference initial mesh must match')
            ri=np.flatnonzero(rt>=max(2.1,float(times[-1])-.4)-1e-8)[::3]
            rd=[drape_metrics(rx[0],rx[i],faces,e.corner_id) for i in ri]
        widths=[d['panel_width_ratio'] for d in rd];coherence=[d['panel_normal_coherence'] for d in rd]
        # A soft native sheet itself fails the former broad-panel heuristic.
        # Use a loose two-sided native envelope to catch both bundling and
        # excessive flatness; do not demand a rigid, broad hanging panel.
        width_lower=.6*min(widths);width_upper=1.8*max(widths);coherence_lower=max(0.,min(coherence)-.2)
        reference_summary=dict(recording=str(a.reference.resolve()),late_width_range=[min(widths),max(widths)],
            late_normal_coherence_range=[min(coherence),max(coherence)],comparison_is_offline_only=True)
        if a.drape_fidelity:
            late=np.flatnonzero(settled)
            native_hinges=max(d['severe_panel_hinges']/max(1,d['panel_hinges']) for d in rd)
            own_hinges=max(drape[i]['severe_panel_hinges']/max(1,drape[i]['panel_hinges']) for i in late)
            native_span=float(np.ptp(rx[ri,:,2],axis=1).min())
            own_span=float(np.ptp(x[late,:,2],axis=1).min())
            width_lower=max(width_lower,.7*min(widths))
            width_upper=min(width_upper,1.35*max(widths))
            coherence_lower=max(coherence_lower,min(coherence)-.10)
            fidelity=dict(maximum_severe_hinge_fraction=1.75*native_hinges+.003,
                          minimum_vertical_span_m=.8*native_span,
                          observed_severe_hinge_fraction=own_hinges, observed_minimum_vertical_span_m=own_span)
            if own_hinges>fidelity['maximum_severe_hinge_fraction']:
                reasons.append('too many sharp late folds relative to VBD')
            if own_span<fidelity['minimum_vertical_span_m']:
                reasons.append('cloth does not extend downward like the matched VBD panel')
    if a.appearance_reference:
        prior_run=json.loads((a.appearance_reference/'run.json').read_text())
        if prior_run['mode']!='continuous_pure_vbd_teacher' or prior_run['status']!='COMPLETE':
            raise ValueError('Additional appearance baseline must be a complete pure VBD reference')
        if recorded_build_options(prior_run)!=recorded_build_options(run):
            raise ValueError('Additional appearance baseline must preserve the material and authored asset')
        with np.load(a.appearance_reference/'trajectory.npz') as z:
            prior_x=z['particle_position'];prior_t=z['physical_time']
            if not np.array_equal(faces,z['faces']) or not np.array_equal(x[0].astype(np.float32),prior_x[0]):
                raise ValueError('Additional appearance baseline initial mesh differs')
            if prior_t[-1]<times[-1]-1e-8:raise ValueError('Additional appearance baseline timeline is incomplete')
            indices=np.flatnonzero(prior_t>=max(2.1,float(times[-1])-.4)-1e-8)[::3]
            prior=[drape_metrics(prior_x[0],prior_x[i],faces,e.corner_id) for i in indices]
        lower=.6*min(d['panel_width_ratio'] for d in prior)
        upper=1.8*max(d['panel_width_ratio'] for d in prior)
        coherence=max(0.,min(d['panel_normal_coherence'] for d in prior)-.2)
        width_lower=max(width_lower,lower);width_upper=min(width_upper,upper)
        coherence_lower=max(coherence_lower,coherence)
        reference_summary['additional_appearance_baseline']=dict(recording=str(a.appearance_reference.resolve()),
            minimum_width_ratio=lower,maximum_width_ratio=upper,minimum_normal_coherence=coherence,
            combination='intersection_of_envelopes; cannot relax the prior appearance gate',
            contact_filter_may_differ=True,comparison_is_offline_only=True)
    if not a.acquisition_only and drape_width is not None and drape_width<width_lower:reasons.append('late cloth panel is too narrowly bundled')
    if not a.acquisition_only and width_upper is not None and max(drape[i]['panel_width_ratio'] for i in np.flatnonzero(settled))>width_upper:
        reasons.append('late cloth panel remains too broad relative to the matched soft VBD reference')
    if not a.acquisition_only and drape_coherence is not None and drape_coherence<coherence_lower:reasons.append('late cloth panel has excessive conflicting folds')
    self_depth=None
    crossing_index=None
    if run['solver_configuration'].get('particle_enable_self_contact'):
        from audit_cloth_twist import crossings
        crossing_index,self_depth=max(
            ((i,crossings(points,faces)[1]) for i,points in enumerate(x)), key=lambda row:row[1])
        if self_depth>.002:reasons.append('large saved-frame nonadjacent cloth self-crossing')
    peak_index=np.unravel_index(np.argmax(stretch),stretch.shape)
    distorted=(stretch.max(axis=(1,2))>1.6)|(area_ratio.min(axis=1)<.25)
    first_distorted=np.flatnonzero(distorted)
    result=dict(status=('PASS_ACQUISITION_ONLY' if a.acquisition_only else 'PASS') if not reasons else 'FAIL',reasons=reasons,
        acquisition_only=a.acquisition_only,full_task_certified=not a.acquisition_only and not reasons,
        recording=str(a.recording.resolve()),physical_seconds=float(times[-1]),saved_states_checked=len(times),
        grasp_style=style,minimum_downward_tool_axis_cosine=float(downward_cosine.min()),
        fixed_cloth_particles=int((e.model.particle_mass.numpy()==0).sum()),cloth_attachments=0,
        corner_lift_m=float(x[-1,e.corner_id,2]-x[0,e.corner_id,2]),
        final_cloth_vertical_span_m=float(np.ptp(x[-1,:,2])),
        minimum_whole_cloth_surface_table_clearance_during_hold_m=float(x[held,:,2].min()-.0015-TABLE_TOP) if held.any() else None,
        bilateral_corner_contact_fraction_during_hold=float(bilateral[held].mean()) if held.any() else None,
        maximum_held_corner_tool_distance_m=max((rows[i]['corner_tool_distance_m'] for i in np.flatnonzero(held)),default=None),
        nonrigid_rms_peak_m=max(value['rms_m'] for value in shapes),
        minimum_triangle_area_ratio=float(area_ratio.min()),maximum_triangle_area_ratio=float(area_ratio.max()),
        minimum_principal_stretch=float(stretch.min()),maximum_principal_stretch=float(stretch.max()),
        distortion_diagnostics=dict(peak_stretch_time_s=float(times[peak_index[0]]),
            peak_stretch_face=int(peak_index[1]),
            first_distorted_time_s=float(times[first_distorted[0]]) if len(first_distorted) else None,
            distorted_saved_state_fraction=float(distorted.mean())),
        maximum_robot_cloth_surface_overlap_m=max(row['maximum_robot_cloth_overlap_m'] for row in rows),
        minimum_late_panel_width_ratio=drape_width,minimum_late_panel_normal_coherence=drape_coherence,
        maximum_late_panel_width_ratio=max((drape[i]['panel_width_ratio'] for i in np.flatnonzero(settled)),default=None),
        final_severe_panel_hinges=drape[-1]['severe_panel_hinges'],
        drape_appearance_thresholds=dict(minimum_width_ratio=width_lower,maximum_width_ratio=width_upper,minimum_normal_coherence=coherence_lower,
            interval='last 0.4 seconds after the authored lift; excludes initial fold and immediate grip patch'),
        reference_comparison=reference_summary,maximum_sampled_self_crossing_depth_m=self_depth,
        drape_fidelity=fidelity,
        self_crossing_saved_frames_checked=len(x) if crossing_index is not None else 0,
        peak_self_crossing_time_s=float(times[crossing_index]) if self_depth else None,
        trajectory_sha256=hashlib.sha256((a.recording/'trajectory.npz').read_bytes()).hexdigest(),
        native_dynamics_calls=0,teacher_reads=0,optimizer_updates=0,
        recording_backend='pure_vbd_reference' if a.native_reference else 'shared_model',
        recording_native_dynamics_calls=run.get('native_dynamics_calls',0),
        scope='Saved-state task/shape geometry, all saved self-contact frames and offline matched-VBD comparison. No between-frame intersection guarantee.',samples=rows)
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()

"""Explicit experimental assembly of elastic, surface, joint and VF/EE rows."""
from .general_joint_export import export_spec, read_controls
from .mixed_contact_scene import export_model as export_elastic
from .self_contact_query import interaction_geometry
from .surface_joint_scene import SurfaceJointScene

CONTRACT = 'elastic_surface_joint_self_contact_v58'


def export_model(model, configuration, identifier, newton, dt, device='cpu', *, motion_budget=None):
    if not configuration['particle_enable_self_contact']:
        raise ValueError('An enabled original self-contact configuration is required')
    allowed = {int(getattr(newton.GeoType, name)) for name in
               ('PLANE', 'SPHERE', 'BOX', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID')}
    if any(int(value) not in allowed for value in model.shape_type.numpy()):
        raise ValueError('Self-contact assembly has no mesh shape force contract')
    interaction_geometry(configuration)
    spec = export_spec(model, configuration, newton, device)
    spec.owners = spec.owners+model.particle_count
    base = export_elastic(model, configuration, identifier, newton, dt, device,
                          finite_joint_export=True, self_contact_export=True)
    metadata = {**base.metadata, 'contract': CONTRACT,
                'contacts': 'analytic_rigid_weighted_soft_and_reciprocal_particle_VF_EE',
                'mixed_finite_joints': True, 'joint_history_contract': 'single_axis_winding_v26',
                'self_contact_EE_topology_rule': 'union_of_source_directional_exclusions',
                'self_contact_motion_budget': .05*base.length if motion_budget is None else float(motion_budget),
                'scope': 'Experimental complete self-contact assembly; no training, large-scene, external ownership or realtime claim.'}
    scene = SurfaceJointScene(base.values, metadata, spec)
    scene.joint_controls = read_controls(spec, model.control(clone_variables=False))
    return scene

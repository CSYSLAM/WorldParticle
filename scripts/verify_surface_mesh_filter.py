"""Check real Franka mesh packets, frozen ownership and matched contact work."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--tangent-support-scale',type=float,default=1.)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    sys.path.append('/home/oem/code/engine/newton/.venv/lib/python3.12/site-packages')
    from wp_vbd.franka_vbd_scene import build
    from wp_vbd.soft_surface_ports import SoftSurfacePorts,native_state
    from wp_vbd import surface_contact_rows as surface,math3d as so3
    from wp_vbd.data import State
    from wp_vbd.inference_kinematics import StepKinematics
    from wp_vbd.surface_mesh_filter import select_mesh_forces
    from newton._src.geometry.soft_contacts_mesh import _make_soft_contact_filter_data
    torch.set_num_threads(1);torch.manual_seed(306)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    e=build(wp,newton,device='cpu',initialize_controls=False)
    with np.load(a.recording/'trajectory.npz') as z:
        if not 0 <= a.frame < len(z['particle_position']):
            raise ValueError('Frame index lies outside the saved trajectory')
        e.state_0.particle_q.assign(z['particle_position'][a.frame])
        e.state_0.body_q.assign(z['body_pose'][a.frame])
    def forbidden(*unused,**kwargs):raise AssertionError('No dynamics solver in geometry verification')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbidden;cls.step=forbidden
    pipeline=newton.CollisionPipeline(e.model,deterministic=True,enable_rigid_soft_full_surface_contact=True)
    contacts=pipeline.contacts();pipeline.collide(e.state_0,contacts)
    snapshot=SoftSurfacePorts.snapshot(e.model,contacts,wp)
    assert snapshot.mesh_force_filter is not None and bool((snapshot.rigid_primitive>=0).any())
    state,com,_=native_state(e.model,e.state_0,wp)
    eligible=snapshot.mesh_force_filter(state,com)
    raw_data=_make_soft_contact_filter_data(e.model,contacts,e.state_0.particle_q,e.state_0.body_q)
    raw_enabled=wp.empty(len(snapshot.shape),dtype=wp.int32,device='cpu')
    wp.launch(select_mesh_forces,dim=len(snapshot.shape),inputs=[raw_data,raw_enabled],device='cpu')
    assert torch.equal(eligible,wp.to_torch(raw_enabled).bool()[None])
    # Frozen records must survive another producer reusing its contact arrays.
    contacts._soft_contact_mesh_features.fill_(wp.vec3i(-1,-1,-1))
    contacts.soft_contact_count.zero_()
    assert torch.equal(eligible,snapshot.mesh_force_filter(state,com))
    changed=[]
    for offset in (.01,.03,.10):
        position=state.x.clone();position[:,:e.model.particle_count,0]+=offset
        moved=State(position,state.q,state.v,state.omega)
        changed.append(int((snapshot.mesh_force_filter(moved,com)!=eligible).sum()))
    assert max(changed)>0,'Eligibility must be recomputed from current geometry'
    with torch.no_grad(), StepKinematics() as cache:
        live = State(state.x.clone(), state.q, state.v, state.omega)
        assert torch.equal(snapshot.mesh_force_filter(live, com), eligible)
        assert torch.equal(snapshot.mesh_force_filter(live, com), eligible)
        live.x[:, :e.model.particle_count, 0].add_(.10)
        updated = snapshot.mesh_force_filter(live, com)
        assert int((updated != eligible).sum()) == changed[-1]
        assert cache.hits['surface_mesh_force_eligibility'] == 1
        assert cache.misses['surface_mesh_force_eligibility'] == 2
    n,b=e.model.particle_count,e.model.body_count
    inverse=torch.zeros(1,n+b+1,6,6,dtype=torch.float64)
    inv_mass=torch.cat((wp.to_torch(e.model.particle_inv_mass),wp.to_torch(e.model.body_inv_mass),torch.zeros(1))).double()
    inverse[...,:3,:3]=inv_mass[None,:,None,None]*torch.eye(3,dtype=torch.float64)
    rotation=so3.matrix(state.q[:,n:n+b])
    inverse[:,n:n+b,3:,3:]=rotation@wp.to_torch(e.model.body_inv_inertia).double()@rotation.transpose(-1,-2)
    material=surface.export_material(e.model,snapshot,wp,newton)
    baseline=surface.begin(snapshot,state,com,inverse,1/240,material,.01)
    context=surface.begin(snapshot,state,com,inverse,1/240,material,.01,tangent_support_scale=a.tangent_support_scale)
    assert torch.equal(context.rho_n,baseline.rho_n)
    assert torch.equal(context.rho_t,baseline.rho_t*a.tangent_support_scale)
    displacement=torch.randn(1,n+b+1,6,dtype=torch.float64)*1e-6
    current=State(state.x+displacement[...,:3],so3.multiply(so3.exp(displacement[...,3:]),state.q),state.v,state.omega)
    delta=torch.zeros_like(displacement,requires_grad=True)
    trial=State(current.x+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),current.q),state.v,state.omega)
    result=surface.rows(snapshot,trial,com,context)
    gradient,=torch.autograd.grad(surface.merit(snapshot,trial,com,context,result).sum(),delta)
    error=float((gradient-result['residual']).abs().max())
    assert error<1e-8*max(1.,float(result['residual'].abs().max())),error
    assert not bool(result['active'][~eligible].any())
    assert not bool(result['force'][~eligible].any())
    friction_limit=material.friction[None]*result['normal_load']
    assert bool((result['tangent_force'].norm(dim=-1)<=friction_limit+1e-10).all())
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps({'status':'PASS','raw_soft_rows':len(snapshot.shape),
        'mesh_primitive_rows':int((snapshot.rigid_primitive>=0).any(-1).sum()),
        'force_eligible_rows':int(eligible.sum()),'geometry_changes_in_eligibility':changed,
        'raw_buffer_reuse_preserves_snapshot':True,'native_force_predicate_matches':True,
        'pose_cache_reuses_exact_result_and_invalidates_on_mutation':True,
        'contact_merit_residual_gradient_max_error':error,'tangent_support_scale':a.tangent_support_scale,
        'normal_support_unchanged':True,'physical_coulomb_limit_respected':True,
        'full_vbd_calls':0,'featherstone_calls':0},indent=2)+'\n')
    print(a.report.read_text())


if __name__=='__main__':main()

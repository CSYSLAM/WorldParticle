"""Verify physical/provenance invariance of full-surface row ordering.

Uses a real robot/cloth mesh collision snapshot, native force eligibility,
and virtual-work pullback. Runs no neural or native dynamics solver.
"""
import argparse
import copy
from dataclasses import fields,replace
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['WP_VBD_NEWTON_ROOT']=str(ROOT/'.local/newton_pinned_25298')
os.environ['WP_VBD_STATE_RESIDENCY']='native'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd.contact_order import canonical_surface_contacts
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args,**kwargs):raise AssertionError('Ordering verification must not run neural/native dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbid
        cls.step=forbid
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    network=MixedSolver(configure(saved['model_config'],'assembly')).to(a.device).eval()
    network.protected_response.hierarchy.forward=forbid
    env=ClothReferenceWindow(a.reference,network,wp,newton,a.device)
    state=env.reset(0)
    env.command(1)
    env.runtime.oracle.query(state)
    oracle=env.runtime.oracle
    raw=SoftSurfacePorts.snapshot(oracle.query_model,oracle.contacts,wp)
    assert len(raw.shape)>1 and raw.mesh_force_filter is not None
    canonical=canonical_surface_contacts(raw)
    assert len(canonical.shape)==len(raw.shape)

    def permute(packet,index):
        ports=copy.copy(packet.ports)
        for name in ('owners','ids','weights','rigid','local_points'):
            setattr(ports,name,getattr(packet.ports,name)[index])
        tensors={f.name:getattr(packet,f.name)[index] for f in fields(packet)
                 if isinstance(getattr(packet,f.name),torch.Tensor)}
        return replace(packet,ports=ports,mesh_force_filter=packet.mesh_force_filter.reordered(index),**tensors)

    generator=torch.Generator(device=a.device).manual_seed(20261125)
    random_order=torch.randperm(len(raw.shape),generator=generator,device=a.device)
    shuffled=permute(raw,random_order)
    restored=canonical_surface_contacts(shuffled)
    for f in fields(raw):
        left,right=getattr(canonical,f.name),getattr(restored,f.name)
        if isinstance(left,torch.Tensor):assert torch.equal(left,right),f.name
    for name in ('owners','ids','weights','rigid','local_points','body_mask'):
        assert torch.equal(getattr(canonical.ports,name),getattr(restored.ports,name)),name
    assert canonical_surface_contacts(canonical) is canonical
    torch.testing.assert_close(canonical.ports.weights,raw.ports.weights[canonical.source_slots],rtol=0,atol=0)
    eligibility=[]
    for shift in (0.,.001):
        probe=state.clone()
        probe.x[:,:env.e.model.particle_count,2]+=shift
        original=raw.mesh_force_filter(probe,env.scene.body_com)
        ordered=canonical.mesh_force_filter(probe,env.scene.body_com)
        assert torch.equal(ordered,original[:,canonical.source_slots])
        assert torch.equal(original,raw.mesh_force_filter(probe,env.scene.body_com)), 'Original filter mutated'
        eligibility.append(dict(shift_m=shift,eligible=int(original.sum())))
    # This asset may emit only analytic/convex witnesses at frame zero.
    # Exercise a nonuniform native eligibility mask as well: unresolved
    # mesh signs must stay disabled after record permutation. This changes
    # only a private diagnostic filter, never the source model or query.
    from newton._src.geometry.soft_contacts_mesh import _MESH_FEATURE_SIGN_UNKNOWN
    variant=raw.mesh_force_filter.reordered(torch.arange(len(raw.shape),device=a.device))
    native_features=wp.to_torch(variant.owned['features']).clone()
    native_features[::2,0]=int(_MESH_FEATURE_SIGN_UNKNOWN)
    variant.owned['features']=wp.from_torch(native_features,dtype=variant.owned['features'].dtype)
    variant.data.features=variant.owned['features']
    mixed=replace(raw,mesh_force_filter=variant)
    mixed_ordered=canonical_surface_contacts(mixed)
    original_mask=variant(state,env.scene.body_com)
    assert original_mask.any() and (~original_mask).any()
    assert torch.equal(mixed_ordered.mesh_force_filter(state,env.scene.body_com),
                       original_mask[:,mixed_ordered.source_slots])
    pair_force=torch.randn(1,len(raw.shape),2,3,generator=generator,device=a.device,dtype=state.x.dtype)
    _,raw_j,_=raw.geometry(state,env.scene.body_com)
    _,ordered_j,_=canonical.geometry(state,env.scene.body_com)
    before=raw.ports.pullback(raw_j,pair_force)
    after=canonical.ports.pullback(ordered_j,pair_force[:,canonical.source_slots])
    torch.testing.assert_close(before,after,rtol=1e-12,atol=1e-12)
    report=dict(status='PASS',contact_rows=len(raw.shape),mesh_filter_provenance_preserved=True,
        source_slot_mapping_preserved=True,barycentric_weights_bit_identical=True,
        permutation_invariant_packet=True,idempotent=True,eligibility_checks=eligibility,
        mixed_native_eligibility_preserved=True,mixed_eligible_rows=int(original_mask.sum()),
        maximum_pullback_difference=float((before-after).abs().max()),
        encoder_calls=0,native_solver_calls=0,
        scope='Real native mesh eligibility and physical pullback under a row permutation; not autonomous task qualification')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

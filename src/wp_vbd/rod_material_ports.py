"""Six constant material-strain fields from batched local affine prefixes."""
import torch


def fields(scene, jacobian, profile=None):
    """Solve each child 6x6 block, then compose its affine parent map.

    A child tangent satisfies Jc*z_child = strain-Jp*z_parent. Parallel
    doubling integrates these local equations over the authored rod forest.
    The result has six material columns per interaction component, independent
    of rod length. It is a basis construction, not a global dynamics solve.
    """
    ids = scene.rod.joints; batch = len(jacobian)
    parent, child = ids.unbind(-1)
    # Per-row material frames own the six coefficients. Segment scaling keeps
    # long chains numerically comparable before H normalization.
    length = (scene.rest_x[child]-scene.rest_x[parent]).norm(dim=-1).clamp_min(1e-12)
    size = length/scene.length
    if profile is None:
        desired = torch.diag_embed(torch.cat((length[:, None].expand(-1, 3), size[:, None].expand(-1, 3)), -1))[None].expand(batch,-1,-1,-1)
    else:
        if profile.shape != jacobian.shape[:3]:raise ValueError('Six per-row material strain profiles required')
        desired = torch.diag_embed(profile.detach())
    rhs = torch.cat((-jacobian[..., 0, :], desired), -1)
    solved = torch.linalg.solve_ex(jacobian[..., 1, :], rhs, check_errors=False)
    a = torch.eye(6, device=scene.device, dtype=jacobian.dtype)[None, None].expand(batch, scene.n, -1, -1).clone()
    b = jacobian.new_zeros(batch, scene.n, 6, 6)
    a = a.index_copy(1, child, solved.result[..., :6]); b = b.index_copy(1, child, solved.result[..., 6:])
    for ancestors in scene.rod_prefix_ancestors:
        b, a = b+a@b[:, ancestors], a@a[:, ancestors]
    valid = (solved.info == 0).all(-1) & torch.isfinite(a).flatten(1).all(-1) & torch.isfinite(b).flatten(1).all(-1)
    return b*scene.dof[None, :, :, None], valid

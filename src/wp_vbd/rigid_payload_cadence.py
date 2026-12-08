"""Admission of a coarse interval while opposed, loaded rigid witnesses persist."""

import torch


def opposed_rigid_load(witnesses):
    contacts, pairs, slot, driver, rows, points, depth, _ = witnesses
    loaded = depth > 2e-5
    normal = contacts.normal[rows] * (2 * slot[rows, None] - 1)
    pads = driver[rows]
    closest = depth.argmax(-1)
    aligned = normal[closest] @ normal.T
    first = (pads == pads[closest, None]) & (aligned > .65)
    second = (pads != pads[closest, None]) & (aligned < -.65)
    if not bool(((loaded & first).any(-1) & (loaded & second).any(-1)).all()):
        return None
    return contacts, rows, points[:, rows], depth, first, second, loaded


def retains_rigid_load(scene, result, proof):
    """Check both actual pad pressures and the material-point tangential travel."""
    contacts, rows, start_points, start_depth, first, second, loaded = proof
    points, depth = contacts.geometry(scene, result)[-2:]
    end_depth = depth[:, rows] - contacts.physical_margin[rows]
    pair_travel = points[:, rows] - start_points
    relative = pair_travel[:, :, 1] - pair_travel[:, :, 0]
    normal = contacts.normal[rows]
    tangent = relative - (relative * normal).sum(-1, keepdim=True) * normal
    retained = loaded & (end_depth >= .35 * start_depth) & (tangent.norm(dim=-1) <= .00035)
    return bool(((retained & first).any(-1) & (retained & second).any(-1)).all())

"""Measure material energy changes in saved shell trajectories."""


def sampled_energy(scene, positions, velocities, times, *, scope):
    import torch
    from wp_vbd.shell_contact_stability import _shell_elastic_energy

    with torch.no_grad():
        points, rates = (torch.as_tensor(value, dtype=torch.float64) for value in (positions, velocities))
        if points.shape != rates.shape or len(times) != len(points):
            raise ValueError('Shell energy requires saved positions and velocities at each recorded time')
        count = points.shape[1]
        mass = scene.mass[:count].double()
        gravity = torch.broadcast_to(scene.gravity, scene.rest_x.shape)[:count].double()
        membrane, hinge = (value[0] for value in _shell_elastic_energy(scene, points[None], components=True))
        membrane, hinge = membrane - membrane[0], hinge - hinge[0]
        elastic = membrane + hinge
        kinetic = .5 * (rates.square().sum(-1) * mass).sum(-1)
        gravity_change = -((points - points[:1]) * gravity * mass[:, None]).sum((1, 2))
        total = elastic + kinetic + gravity_change
        if not bool(torch.isfinite(total).all()):
            raise ValueError('Nonfinite recorded shell energy')
        peak = int(total.argmax())
        return dict(samples=len(times), peak_kinetic_j=float(kinetic.max()),
                    peak_elastic_change_j=float(elastic.max()), final_elastic_change_j=float(elastic[-1]),
                    peak_membrane_change_j=float(membrane.max()), final_membrane_change_j=float(membrane[-1]),
                    peak_bending_change_j=float(hinge.max()), final_bending_change_j=float(hinge[-1]),
                    peak_mechanical_relative_initial_potential_j=float(total[peak]),
                    peak_mechanical_time_s=float(times[peak]), scope=scope)

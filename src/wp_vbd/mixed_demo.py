"""Five-object mixed fixture. Solver selection belongs to the external runner."""

from copy import deepcopy

from .assets import build_asset


def build_mixed(spec, device, newton, wp):
    if spec["family"] != "mixed":
        raise ValueError("Expected an explicit mixed asset")
    families = {part["family"] for part in spec["objects"]}
    if families != {"joint","rigid","softbody","cloth","rod"}:
        raise ValueError("Mixed fixture requires all five requested object families")
    builder = newton.ModelBuilder(gravity=tuple(spec["gravity"]))
    groups = []
    plane = spec["plane"]
    for part in spec["objects"]:
        part = deepcopy(part)
        part.update(gravity=spec["gravity"],contacts=False,_directory=spec.get("_directory","."))
        template, params = build_asset(part,device,newton,wp,builder_only=True)
        template.particle_radius[:] = [plane["activation_radius"]]*len(template.particle_q)
        for i in range(template.shape_count):
            template.shape_material_ke[i] = plane["ke"]
            template.shape_material_kd[i] = plane["kd"]
            template.shape_material_mu[i] = part.get("friction",plane["particle_mu"])
        entry={"name":part["name"],"family":part["family"],"particle_start":builder.particle_count,"body_start":builder.body_count,"params":params}
        builder.add_builder(template,label_prefix=part["name"]+"/")
        entry.update(particle_end=builder.particle_count,body_end=builder.body_count)
        groups.append(entry)
    builder.add_ground_plane(height=plane["height"],cfg=newton.ModelBuilder.ShapeConfig(ke=plane["ke"],kd=plane["kd"],mu=plane["ground_mu"],margin=plane["rigid_margin"]))
    builder.color()
    model=builder.finalize(device=device)
    model.soft_contact_ke=plane["ke"]
    model.soft_contact_kd=plane["kd"]
    model.soft_contact_mu=plane["particle_mu"]
    return model,groups

"""Device-side search of the existing 27-cell surface tangent history."""

import torch
import warp as wp


wp.set_module_options({'enable_backward': False, 'enable_fma': False})


@wp.kernel
def _search(
    feature: wp.array(dtype=wp.int64), code: wp.array2d(dtype=wp.int64),
    anchor: wp.array(dtype=wp.vec3d), weights: wp.array(dtype=wp.vec3d), normal: wp.array(dtype=wp.vec3d),
    history_key: wp.array(dtype=wp.int64), history_slot: wp.array(dtype=wp.int64),
    history_anchor: wp.array(dtype=wp.vec3d), history_weights: wp.array(dtype=wp.vec3d),
    history_normal: wp.array(dtype=wp.vec3d), bins: int, cell_size: wp.float64,
    nearest: wp.array(dtype=wp.int64), cost: wp.array(dtype=wp.float64), live: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    best_cost = wp.float64(wp.inf)
    best_slot = wp.int64(0)
    found = wp.int32(0)
    cells = wp.int64(bins)
    for dx in range(-1, 2):
        x = code[row, 0] + wp.int64(dx)
        for dy in range(-1, 2):
            y = code[row, 1] + wp.int64(dy)
            for dz in range(-1, 2):
                z = code[row, 2] + wp.int64(dz)
                if x >= 0 and x < cells and y >= 0 and y < cells and z >= 0 and z < cells:
                    key = ((feature[row] * cells + x) * cells + y) * cells + z
                    lower = int(0)
                    upper = history_key.shape[0]
                    while lower < upper:
                        middle = (lower + upper) // 2
                        if history_key[middle] < key:
                            lower = middle + 1
                        else:
                            upper = middle
                    if lower < history_key.shape[0] and history_key[lower] == key:
                        slot = history_slot[lower]
                        weight_distance = wp.length_sq(weights[row] - history_weights[slot])
                        anchor_distance = wp.length(anchor[row] - history_anchor[slot])
                        alignment = wp.dot(normal[row], history_normal[slot])
                        if weight_distance < wp.float64(.05) and anchor_distance < wp.float64(.008) and alignment > wp.float64(.85):
                            value = weight_distance + anchor_distance * anchor_distance / (cell_size * cell_size)
                            value += wp.float64(.1) * (wp.float64(1.) - alignment)
                            if value < best_cost:
                                best_slot = slot
                                best_cost = value
                                found = 1
    nearest[row] = best_slot
    cost[row] = best_cost
    live[row] = found


def search(feature, code, anchor, weights, normal, sorted_key, sorted_slots, old_anchor, old_weights, old_normal,
           bins, cell_size):
    def vector(value):
        return wp.from_torch(value.contiguous(), dtype=wp.vec3d)

    nearest = torch.empty_like(feature)
    cost = anchor.new_empty(len(feature))
    live = feature.new_empty(len(feature), dtype=torch.int32)
    stream = wp.stream_from_torch(torch.cuda.current_stream(feature.device)) if feature.is_cuda else None
    wp.launch(_search, len(feature), device=str(feature.device), stream=stream, inputs=[wp.from_torch(feature.contiguous()),
        wp.from_torch(code.contiguous()), vector(anchor), vector(weights), vector(normal),
        wp.from_torch(sorted_key), wp.from_torch(sorted_slots), vector(old_anchor), vector(old_weights), vector(old_normal),
        bins, cell_size, wp.from_torch(nearest), wp.from_torch(cost), wp.from_torch(live)])
    return nearest, cost, live.bool()

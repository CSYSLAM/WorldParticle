"""Retain the fine grip mesh while coarsening the unsupported cloth panel."""

from functools import wraps
import numpy as np


def corner_mesh(resolution, patch_rows, patch_columns, *, diagonal_cells=0):
    """Make a conforming triangulation on the original material grid."""
    if resolution % 2 or not 1 <= min(patch_rows, patch_columns) <= max(patch_rows, patch_columns) < resolution // 2:
        raise ValueError('Use a positive local refinement patch inside an even source grid')
    if not 0 <= diagonal_cells <= resolution // 2:
        raise ValueError('The fine material diagonal must fit inside the source grid')

    def fine(row, column):
        patch = 0 <= row < 2 * patch_rows and 0 <= column < 2 * patch_columns
        diagonal = 0 <= row == column < 2 * diagonal_cells
        return patch or diagonal

    faces = []
    for row in range(0, resolution, 2):
        for column in range(0, resolution, 2):
            def square(i, j, step):
                return ((i, j), (i + step, j), (i + step, j + step), (i, j + step))

            if fine(row, column):
                for r in (row, row + 1):
                    for c in (column, column + 1):
                        a, b, d, e = square(r, c, 1)
                        faces.extend(((a, b, d), (a, d, e)))
                continue
            edge = []
            corners = square(row, column, 2)
            neighbors = ((row, column - 2), (row + 2, column),
                         (row, column + 2), (row - 2, column))
            for i, point in enumerate(corners):
                other = corners[(i + 1) % 4]
                edge.append(point)
                if fine(*neighbors[i]):
                    edge.append(((point[0] + other[0]) // 2, (point[1] + other[1]) // 2))
            if len(edge) == 4:
                a, b, d, e = edge
                faces.extend(((a, b, d), (a, d, e)))
            else:
                center = row + 1, column + 1
                faces.extend((center, value, edge[(i + 1) % len(edge)]) for i, value in enumerate(edge))
    faces = np.asarray(faces, dtype=np.int32)
    dense_ids = faces[..., 0] * (resolution + 1) + faces[..., 1]
    selected, inverse = np.unique(dense_ids, return_inverse=True)
    return selected, inverse.reshape(-1, 3).astype(np.int32)


def with_refined_corner(build, size, origin, patch_rows, patch_columns, *, diagonal_cells=0):
    @wraps(build)
    def refined(wp, newton, **kwargs):
        resolution = kwargs.get('resolution', 8)
        if (kwargs.get('rest_shape') != 'flat' or kwargs.get('grasp_style') != 'overhead'
                or kwargs.get('directional_bending') is not None):
            raise ValueError('The refined corner trial uses the overhead cloth and its flat material rest state')
        selection, faces = corner_mesh(resolution, patch_rows, patch_columns, diagonal_cells=diagonal_cells)
        rows, columns = np.divmod(selection, resolution + 1)
        flat = np.column_stack((rows * (size / resolution), columns * (size / resolution),
                                np.zeros(len(rows))))
        underlying = newton.ModelBuilder
        provenance = {}

        class RefinedMeshBuilder(underlying):
            def add_cloth_mesh(self, *args, **options):
                if args or len(options['vertices']) != (resolution + 1)**2 or provenance:
                    raise ValueError('Expected a single explicitly authored corner cloth mesh')
                folded = [options['vertices'][int(index)] for index in selection]
                first = len(self.particle_q)
                provenance['rest'] = np.asarray(origin, dtype=np.float32) + flat.astype(np.float32)
                options['vertices'] = [tuple(point) for point in flat]
                options['indices'] = faces.flatten().tolist()
                report = super().add_cloth_mesh(**options)
                for i, point in enumerate(folded):
                    self.particle_q[first+i] = wp.vec3(*(origin + point))
                return report

        newton.ModelBuilder = RefinedMeshBuilder
        try:
            example = build(wp, newton, **{**kwargs, 'rest_shape': 'folded'})
        finally:
            newton.ModelBuilder = underlying
        example.material_rest = provenance['rest']
        example.rest_shape = 'flat'
        return example

    return refined

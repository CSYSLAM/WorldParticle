"""Check variable-size trace ownership, exact dtypes and corruption rejection."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from wp_vbd.reference_tape import TapeWriter, arrays, read_tape, self_contact_arrays


def main():
    fields = arrays(SimpleNamespace(soft_contact_ke=1e5, enabled=True, stable_id=2**55+1, shape_source_ptr=np.array([99], np.uint64), material=SimpleNamespace(mu=np.array([.3], np.float32))))
    assert fields['soft_contact_ke'].shape == () and fields['soft_contact_ke'] == 1e5
    assert fields['stable_id'] == 2**55+1 and fields['material__mu'][0] == np.float32(.3)
    assert 'shape_source_ptr' not in fields
    class Buffer:
        def __init__(self, value):
            self.value = np.asarray(value)
        def numpy(self):
            return self.value
    info = SimpleNamespace(triangle_colliding_vertices_count=None)
    for name, width, counts in (('vertex_colliding_triangles', 2, [1, 0, 2]), ('edge_colliding_edges', 2, [0, 1])):
        setattr(info, name + '_count', Buffer(np.array(counts, np.int32)))
        setattr(info, name + '_buffer_sizes', Buffer(np.full(len(counts), 2, np.int32)))
        setattr(info, name + '_offsets', Buffer(np.arange(len(counts) + 1, dtype=np.int32) * 2))
        setattr(info, name + '_min_dist', Buffer(np.ones(len(counts), np.float32)))
        setattr(info, name, Buffer(np.arange(len(counts) * 2 * width, dtype=np.int32)))
    solver = SimpleNamespace(trimesh_collision_info=info)
    packed = self_contact_arrays(solver)
    np.testing.assert_array_equal(packed['vertex_colliding_triangles'], [[0, 1], [8, 9], [10, 11]])
    np.testing.assert_array_equal(packed['edge_colliding_edges'], [[4, 5]])
    assert 'triangle_colliding_vertices' not in packed
    info.vertex_colliding_triangles_count.value[0] = 3
    try:
        self_contact_arrays(solver)
    except ValueError as error:
        assert 'overflow' in str(error)
    else:
        raise AssertionError('Overflowing self-contact candidates were silently truncated')
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary) / 'trace'
        writer = TapeWriter(directory, chunk_steps=2)
        x = np.array([[1., 2., 3.]], np.float32)
        stable_id = np.array([2**55 + 1], np.int64)
        writer.append({'input__x': x, 'output__x': x, 'stable_id': stable_id, 'flag': np.asarray(True), 'contacts': np.empty((0, 3), np.float32)}, {'dt': .001, 'sequence': 0})
        x[:] = 999.
        writer.append({'input__x': x, 'stable_id': stable_id, 'contacts': np.ones((3, 3), np.float32), 'new_history': np.array([7.])}, {'dt': .001, 'sequence': 1})
        manifest = writer.manifest({'status': 'TEST'})
        rows = list(read_tape(directory))
        assert manifest['physical_vbd_calls'] == 2 and len(manifest['chunks']) == 1
        first, second = rows[0][0], rows[1][0]
        np.testing.assert_array_equal(first['input__x'], [[1., 2., 3.]])
        assert first['flag'].shape == () and first['stable_id'][0] == 2**55 + 1
        assert first['contacts'].shape == (0, 3) and second['contacts'].shape == (3, 3)
        assert 'new_history' not in first and 'new_history' in second
        first['input__x'][:] = -100.
        np.testing.assert_array_equal(first['output__x'], [[1., 2., 3.]])
        path = directory / manifest['chunks'][0]['path']
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 1
        path.write_bytes(raw)
        try:
            list(read_tape(directory))
        except ValueError as error:
            assert 'hash changed' in str(error)
        else:
            raise AssertionError('Corrupt reference chunk was accepted')
    report = {'status': 'PASS', 'writer_owns_arrays': True, 'reader_fields_do_not_alias': True, 'variable_contact_counts': True, 'appearing_history_fields': True, 'scalar_shapes_preserved': True, 'scalar_physical_materials_recorded': True, 'device_pointers_excluded': True, 'large_integer_ids_exact': True, 'modified_chunk_rejected': True, 'optional_reverse_self_contact_table': True, 'packed_self_contact_rows': True, 'self_contact_overflow_rejected': True, 'pickle_required': False}
    output = ROOT / 'reports/official_substeps/tape_format_verification.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

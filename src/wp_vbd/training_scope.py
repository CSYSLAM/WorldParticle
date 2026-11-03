"""Current user scope: standalone VBD dynamics, excluding other solvers."""
import json
from pathlib import Path

CUSTOM_PURE_VBD={'research.native_five_families':('elastic_rod','elastic_rod_surface_joint_self_contact_v222')}

def load_scope(root):
    path=Path(root)/'configs/pure_vbd_demo_scope.json'
    value=json.loads(path.read_text())
    if value['scope']!='pure_vbd_only':raise ValueError('The active training scope must be pure VBD')
    if set(value['target_demos'])&set(value['excluded_demos']):raise ValueError('Overlapping demo scope')
    return value


def validate_rows(rows,scope):
    allowed=set(scope['target_demos']);demos=set();replay=0;custom=set()
    for row in rows:
        demo=row.get('demo')
        if demo in CUSTOM_PURE_VBD:
            loader,contract=CUSTOM_PURE_VBD[demo]
            if row.get('loader')!=loader or row.get('custom_vbd_contract')!=contract:
                raise ValueError('Custom pure-VBD data requires its explicit native loader and contract')
            custom.add(demo);continue
        if demo is None:
            if row.get('loader')!='legacy' or not row['dataset_id'].startswith(('replay_coupled/','replay_legacy_plane/')):
                raise ValueError('Unnamed data cannot bypass the pure-VBD scope')
            replay+=1;continue
        if demo not in allowed:raise ValueError('External or unknown demo excluded by current user scope: '+demo)
        demos.add(demo)
    result={'scope':'pure_vbd_only','target_official_demo_count':len(allowed),
            'excluded_external_demo_count':len(scope['excluded_demos']),
            'scheduled_official_demos':sorted(demos),'scheduled_official_demo_count':len(demos),
            'same_backend_legacy_replay_datasets':replay,
            'policy':'Only standalone VBD dynamics; optional other-backend comparison branches are not executed. Same-model rigid/soft/cloth/rod interactions remain in scope.'}
    if custom:result.update(scheduled_custom_pure_vbd_demos=sorted(custom),scheduled_custom_pure_vbd_demo_count=len(custom))
    return result

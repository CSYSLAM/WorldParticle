"""Current user scope: standalone VBD dynamics, excluding other solvers."""
import json
from pathlib import Path


def load_scope(root):
    path=Path(root)/'configs/pure_vbd_demo_scope.json'
    value=json.loads(path.read_text())
    if value['scope']!='pure_vbd_only':raise ValueError('The active training scope must be pure VBD')
    if set(value['target_demos'])&set(value['excluded_demos']):raise ValueError('Overlapping demo scope')
    return value


def validate_rows(rows,scope):
    allowed=set(scope['target_demos']);demos=set();replay=0
    for row in rows:
        demo=row.get('demo')
        if demo is None:
            if row.get('loader')!='legacy' or not row['dataset_id'].startswith(('replay_coupled/','replay_legacy_plane/')):
                raise ValueError('Unnamed data cannot bypass the pure-VBD scope')
            replay+=1;continue
        if demo not in allowed:raise ValueError('External or unknown demo excluded by current user scope: '+demo)
        demos.add(demo)
    return {'scope':'pure_vbd_only','target_official_demo_count':len(allowed),
            'excluded_external_demo_count':len(scope['excluded_demos']),
            'scheduled_official_demos':sorted(demos),'scheduled_official_demo_count':len(demos),
            'same_backend_legacy_replay_datasets':replay,
            'policy':'Only standalone VBD dynamics; optional other-backend comparison branches are not executed. Same-model rigid/soft/cloth/rod interactions remain in scope.'}

"""Check a narrow rest-volume arithmetic certificate and real data import."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    from wp_vbd.derived_geometry import certify_tet_volume_roundoff
    torch.set_num_threads(1);torch.manual_seed(86)
    dm=torch.randn(512,3,3,dtype=torch.float64)*.1+2*torch.eye(3,dtype=torch.float64)
    current=(1/(6*torch.linalg.det(dm))).abs()
    recorded=torch.nextafter(current,torch.full_like(current,float('inf')))
    detail=certify_tet_volume_roundoff(current,recorded,dm)
    rejected=[]
    for name,a,b,d in (
        ('ppm_volume_change',current,recorded*(1+1e-6),dm),
        ('degenerate_rest_matrix',current,recorded,torch.zeros_like(dm)),
        ('negative_volume',-current,recorded,dm),
        ('nonfinite_volume',current*float('nan'),recorded,dm)):
        try:certify_tet_volume_roundoff(a,b,d)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_contact_data import load_reference
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original_init=newton.solvers.SolverVBD.__init__
    @functools.wraps(original_init)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during data import checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    path=ROOT/'.local/rigid_soft_v72/rigid_soft_authored.npz';original_load=np.load;mode=['ulp']
    class Proxy:
        def __init__(self,archive):self.archive=archive;self.files=archive.files
        def __enter__(self):return self
        def __exit__(self,*unused):self.archive.close()
        def __getitem__(self,key):
            value=self.archive[key]
            if key=='tet_volume':
                return np.nextafter(value,np.inf) if mode[0]=='ulp' else value*(1+1e-6)
            return value
    def injected_load(filename,*values,**options):
        archive=original_load(filename,*values,**options)
        return Proxy(archive) if Path(filename).resolve()==path else archive
    np.load=injected_load
    try:
        scene,states=load_reference(path,wp,newton,'cpu')
        with original_load(path,allow_pickle=False) as archive:
            canonical=torch.from_numpy(np.nextafter(archive['tet_volume'],np.inf))
        assert torch.equal(scene.tet_volume,canonical)
        assert torch.equal(scene.elastic_scene.tet_volume,canonical)
        assert torch.equal(scene.objective_scene.tet_volume,canonical)
        assert 'tet_volume' in scene.current_device_derived_roundoff
        original_demo=scene.metadata['official_demo'];del scene,states
        mode[0]='ppm'
        try:load_reference(path,wp,newton,'cpu')
        except ValueError as error:
            assert 'certified F64' in str(error),str(error)
            rejected.append('real_import_ppm_volume_change')
        else:raise AssertionError('Uncertified real archive volume accepted')
    finally:np.load=original_load
    result={'status':'F64_REST_VOLUME_CERTIFICATE_AND_IMPORT_CPU_PASS','independent_cases':512,
            'unit_roundoff':detail,'rejected':rejected,'real_demo':original_demo,
            'one_ulp_injected_archive_volume_restored_in_all_three_physics_views':True,
            'data_on_disk_modified':False,'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'F64 roundoff only, independent determinant interval and a real import with in-process injected volume values. Authored geometry/material fields remain exact. No CUDA import, training or autonomous task claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()

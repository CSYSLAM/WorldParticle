"""Do not silently treat positive-mass kinematic assets as dynamic bodies."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.general_joint_scene import export_model


def main():
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    # The archived conveyor was collected with Newton's reference environment.
    # Build a real minimal native asset here: the training environment's NumPy
    # scalar passed by that example to Warp cannot currently construct it.
    manifest_path=ROOT/'.local/official_substeps_v1/basic.example_basic_conveyor/manifest.json'
    manifest=json.loads(manifest_path.read_text());configuration=manifest['solvers'][0]['configuration']
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_link(is_kinematic=True)
    builder.add_shape_box(body,hx=.1,hy=.1,hz=.1);joint=builder.add_joint_free(parent=-1,child=body);builder.add_articulation([joint]);builder.color();asset=builder.finalize()
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in ownership gate verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    flags=asset.body_flags.numpy();inverse=asset.body_inv_mass.numpy()
    ids=np.where((flags==int(newton.BodyFlags.KINEMATIC))&(inverse>0))[0];assert len(ids)==1
    rejected=False
    try:export_model(asset,configuration,'research.positive_mass_kinematic',newton,.001,'cpu')
    except ValueError as error:rejected='kinematic path' in str(error)
    assert rejected
    result={'status':'PASS','native_positive_inverse_mass_kinematic_bodies':ids.tolist(),'unsupported_prescribed_motion_rejected_before_scene_build':True,'direct_training_environment_conveyor_construction':'Warp host quat_from_axis_angle rejected NumPy float64; reference archive from Newton environment exists. Minimal native ModelBuilder asset used for this operator gate.','full_vbd_prediction_calls':0,'new_training_admissions':0,'scope':'Admission guard only. Conveyor remains pending an explicit prescribed trajectory and contact surface velocity contract; this is not an implemented conveyor demo.'}
    path=ROOT/'reports/joint_contact_v28/ownership_gate.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

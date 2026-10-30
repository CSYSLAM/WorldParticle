"""Check unequal material coefficients against the pinned Newton function."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/home/oem/code/engine/newton')
import numpy as np
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import _average_contact_material


@wp.kernel
def reference(inputs:wp.array2d[float],output:wp.array2d[float]):
    i=wp.tid()
    ke,kd,mu=_average_contact_material(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],inputs[i,4],inputs[i,5])
    output[i,0]=ke;output[i,1]=kd;output[i,2]=mu


def main():
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    values=np.asarray([[1000,2,.1,5000,8,.9],[5000,0,0,5000,0,.8],[5000,0,.4,5000,0,.4]],np.float32)
    expected=np.stack(((values[:,0]+values[:,3])*.5,(values[:,1]+values[:,4])*.5,np.sqrt(values[:,2]*values[:,5])),1)
    inputs=wp.array(values,device='cuda:0');out=wp.zeros((3,3),device='cuda:0')
    wp.launch(reference,dim=3,inputs=[inputs],outputs=[out],device='cuda:0')
    error=float(np.max(np.abs(out.numpy()-expected)));assert error<1e-6
    report={'status':'PASS','source_sha':'25298aea1691e060c86f95e8d2b773c898c006d3','rule':'ke/kd arithmetic mean; mu geometric mean','unequal_side_coefficients':values.tolist(),'expected':expected.tolist(),'maximum_error':error,'previous_correction':'Old training coefficients had equal sides; old teacher data unchanged. Unequal-side inference and documentation corrected.'}
    path=ROOT/'reports/mixed_response_v1/contact_mixing.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

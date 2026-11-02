"""Profile one full-width rod window with a host RSS interrupt threshold."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True);parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--index',type=int,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--host-rss-gib',type=float,default=24.)
    parser.add_argument('--host-address-gib',type=float,default=36.)
    parser.add_argument('--checkpoint-contact-rows',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--host-step-saved-tensors',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError('Keep previous memory failures and profiles')
    if args.host_rss_gib<=0 or not (args.host_address_gib>args.host_rss_gib or args.host_address_gib==0 and args.device.startswith('cuda')):
        parser.error('Positive RSS threshold below virtual bound required; CUDA may explicitly disable the virtual bound with zero')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    log=args.report.with_suffix('.log');verification=args.report.with_name(args.report.stem+'_verification.json')
    argv=[sys.executable,'-u','-B','scripts/verify_rod_contact_training_view.py','--data',args.data,
          '--checkpoint',args.checkpoint,'--device',args.device,'--indices',str(args.index),'--full-backbone',
          '--resident-adam','--host-rod-trajectories','--host-encoder-inputs','--gpu-memory-gib','12',
          '--duty-cycle','.25','--trace-phases','--report',str(verification)]
    if args.checkpoint_contact_rows:argv.append('--checkpoint-contact-rows')
    if args.host_step_saved_tensors:argv.append('--host-step-saved-tensors')
    assert not verification.exists() and not log.exists()
    def limit():
        bound=int(args.host_address_gib*1024**3)
        resource.setrlimit(resource.RLIMIT_AS,(bound,bound))
    samples=[];peak=0;interrupted=False
    with log.open('xb') as stream:
        child=subprocess.Popen(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                               preexec_fn=limit if args.host_address_gib else None)
        begin=time.perf_counter()
        while child.poll() is None:
            try:
                values={line.split(':')[0]:line.split(':',1)[1].strip() for line in Path(f'/proc/{child.pid}/status').read_text().splitlines() if ':' in line}
                rss=int(values.get('VmRSS','0 kB').split()[0])*1024;peak=max(peak,rss)
                if len(samples)<20000:samples.append([round(time.perf_counter()-begin,3),rss])
                if rss>args.host_rss_gib*1024**3 and not interrupted:
                    interrupted=True;child.send_signal(signal.SIGUSR1);time.sleep(.2);child.send_signal(signal.SIGINT)
            except (FileNotFoundError,ProcessLookupError):pass
            time.sleep(.05)
        exit_code=child.returncode
    phases=[]
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('{"phase":'):
            phases.append(json.loads(line))
    result={'status':'BOUNDED_HOST_MEMORY_DIAGNOSTIC_COMPLETE','child_pid':child.pid,'child_exit_code':exit_code,
        'child_argv':argv,'child_device':args.device,'host_virtual_allocation_limit_gib':args.host_address_gib or None,
        'host_rss_interrupt_threshold_gib':args.host_rss_gib,'sampled_peak_rss_bytes':peak,
        'interrupted_for_rss':interrupted,'phase_records':phases,'rss_samples_seconds_bytes':samples,
        'log':str(log),'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest(),'new_optimizer_updates':0,
        'new_training_admissions':0,'scope':'One original full648 window, complete data/contact rows, residentAdam. Host RSS is monitored and interrupted at the declared threshold; sampling can miss transient peaks. CUDA keeps the12GiB process/10GiB Torch budget and disables the host virtual address limit. This parent profile is not a CPU/CUDA admission; inspect the child verification separately.',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rss_samples_seconds_bytes'},indent=2))


if __name__=='__main__':main()

"""Supplement fixed GPU metrics with disjoint early-contact windows on CPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


class EarlyContactMonitor:
    def __init__(self,plan,environment):
        self.plan=plan;self.environment=environment;self.options=plan['early_contact_cpu_monitor']
        self.out=Path(plan['report_directory']);self.worker=Path(plan['worker'])
        self.baseline=json.loads(Path(self.options['baseline_report']).read_text())
        reference=self.options.get('reference_step',plan['source_step'])
        if self.baseline['status']!='RECORDED_MIXED_PREFIX_CPU_EVALUATION_PASS' or self.baseline['source_step']!=reference or not plan.get('course_origin',reference)<=reference<=plan['source_step']:
            raise ValueError('An actual same-physics CPU reference at the extension origin is required')
        self.jobs=[];self.completed=[];self.failures=[];self.active=None

    def persist(self):
        value={'status':'EARLY_CONTACT_CPU_REVIEW_FAILED' if self.failures else 'EARLY_CONTACT_CPU_MONITOR_ACTIVE',
            'reference_step':self.baseline['source_step'],'completed':self.completed,'failures':self.failures,
            'active_update':self.active['expected_step'] if self.active else None,
            'active_cpu_pid':self.active['process'].pid if self.active else None,
            'pending_updates':[job['expected_step'] for job in self.jobs],
            'temporary_checkpoint_policy':'Remove snapshots after successful evaluation; retain failed or unfinished snapshots for diagnosis.',
            'scope':'Supplementary same-CPU two-hop checks on held-out early windows4/16 and diagnostic train/late windows. Existing GPU convergence metrics and main training counts remain unchanged.'}
        path=self.out/'early_contact_cpu_monitor.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)

    def submit(self,step,producer,checkpoint,manifest):
        try:
            directory=self.out/'early_contact_cpu'/f'step_{step:06d}';directory.mkdir(parents=True)
            # An open descriptor retains the immutable old file when the main
            # trainer atomically replaces last.pt during this copy.
            with Path(checkpoint).open('rb') as source,(directory/'prefix.pt').open('xb') as target:shutil.copyfileobj(source,target)
            (directory/'source_report.json').write_bytes(Path(producer).read_bytes())
            self.jobs.append({'expected_step':step,'directory':str(directory),'manifest':str(manifest)})
        except Exception as error:self.failures.append({'requested_update':step,'failure':repr(error)})
        self.poll()

    def poll(self):
        if self.active and self.active['process'].poll() is not None:
            job=self.active;process=job['process'];directory=Path(job['directory'])
            try:
                if process.returncode:raise RuntimeError('CPU evaluator exit '+str(process.returncode))
                result=json.loads((directory/'evaluation_cpu.json').read_text())
                if result['status']!='RECORDED_MIXED_PREFIX_CPU_EVALUATION_PASS' or result['source_step']!=job['expected_step']:
                    raise ValueError('CPU check must use the actual checkpoint matching the fixed validation update')
                if result['evaluation_configuration']!=self.baseline['evaluation_configuration']:
                    raise ValueError('CPU comparison configuration changed')
                base={case['index']:case['two_hop_loss_scaled'] for case in self.baseline['cases']}
                self.completed.append({'after_update':result['source_step'],'report':str(directory/'evaluation_cpu.json'),
                    'loss_change_percent_vs_extension_origin':{str(case['index']):100*(case['two_hop_loss_scaled']/max(base[case['index']],1e-30)-1) for case in result['cases']}})
                # The completed JSON retains its source hash and measurements.
                # This temporary copy is no longer used by the exited evaluator.
                try:
                    (directory/'prefix.pt').unlink(missing_ok=True)
                    self.completed[-1]['temporary_checkpoint_disposition']='removed_after_successful_evaluation'
                except OSError as error:
                    self.completed[-1]['temporary_checkpoint_cleanup_error']=repr(error)
            except Exception as error:self.failures.append({'requested_update':job['expected_step'],'failure':repr(error),'directory':str(directory)})
            self.active=None
        if self.active is None and self.jobs:
            job=self.jobs.pop(0);directory=Path(job['directory'])
            argv=[sys.executable,'-B','scripts/evaluate_recorded_mixed_prefix_cpu.py',
                '--checkpoint',str(directory/'prefix.pt'),'--source-report',str(directory/'source_report.json'),
                '--source-manifest',job['manifest'],'--data',self.options['data'],'--report',str(directory/'evaluation_cpu.json')]
            with (directory/'driver.log').open('xb') as stream:
                process=subprocess.Popen(argv,cwd=self.worker,env={**self.environment,'CUDA_VISIBLE_DEVICES':''},stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            self.active={**job,'process':process}
        self.persist()

    def drain(self):
        while self.active or self.jobs:self.poll();time.sleep(1)

"""Claim one canonical repository CUDA slot before importing device libraries."""
import fcntl
import os
from pathlib import Path
import subprocess


def claim_cuda(device,repository):
    if not str(device).startswith('cuda'):return None
    # Detached worktrees must share the original repository lock and process
    # scope; their own ROOT/.local paths would create independent slots.
    common=Path(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-common-dir'],
                                       cwd=repository,text=True).strip()).resolve()
    root=common.parent
    lock=root/'.local/owned_gpu_compute.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    ownership=lock.open('a+')
    try:
        blocking = os.environ.get('WP_VBD_WAIT_FOR_CUDA') == '1'
        operation = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:fcntl.flock(ownership,operation)
        except BlockingIOError:raise RuntimeError('Another WorldParticle CUDA job owns the device; use CPU or wait')
        output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        for line in output.splitlines():
            if not line.strip().isdigit():continue
            pid=int(line.strip())
            if pid==os.getpid():continue
            try:cwd=Path(f'/proc/{pid}/cwd').resolve(strict=True)
            except (FileNotFoundError,ProcessLookupError):continue
            except PermissionError:
                # Display servers owned by another account can appear in
                # the compute list after a desktop restart. They cannot be
                # inspected as this user and are outside our job ownership.
                try:foreign=Path(f'/proc/{pid}').stat().st_uid!=os.geteuid()
                except (FileNotFoundError,ProcessLookupError):continue
                if foreign:continue
                raise
            if cwd.is_relative_to(root):
                raise RuntimeError(f'WorldParticle CUDA process {pid} is running; use CPU or wait')
        return ownership
    except BaseException:
        ownership.close();raise

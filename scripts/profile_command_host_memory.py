"""Run an explicit owned diagnostic under a host RSS/reserve memory budget."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import signal
import subprocess
import time


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--host-rss-gib', type=float, required=True)
    parser.add_argument('--host-address-gib', type=float, default=36.)
    parser.add_argument('--no-address-limit', action='store_true',
                        help='Keep RSS/reserve observation but allow CUDA virtual-address reservations')
    parser.add_argument('--minimum-available-gib', type=float, default=0.,
                        help='Interrupt this owned child if system MemAvailable falls below this reserve')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not argv or not args.host_rss_gib>0 or (not args.no_address_limit and not args.host_rss_gib<args.host_address_gib) or not args.minimum_available_gib >= 0:
        parser.error('An explicit command and positive RSS threshold below the address bound are required')
    log = args.report.with_suffix('.log')
    sample_path = args.report.with_suffix('.rss.jsonl')
    if args.report.exists() or log.exists() or sample_path.exists():
        raise FileExistsError('Preserve earlier diagnostics')
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def limit():
        bound = int(args.host_address_gib*1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (bound, bound))

    begin = time.perf_counter()
    samples, peak, interrupted_at = [], 0, None
    reason, minimum_available = None, None
    with log.open('xb') as stream:
        child = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, preexec_fn=None if args.no_address_limit else limit)
        print(json.dumps({'phase': 'child_started', 'pid': child.pid, 'argv': argv}), flush=True)
        while child.poll() is None:
            elapsed = time.perf_counter()-begin
            try:
                values = dict(line.split(':', 1) for line in Path(f'/proc/{child.pid}/status').read_text().splitlines() if ':' in line)
                rss = int(values.get('VmRSS', '0 kB').split()[0])*1024
                peak = max(peak, rss)
                memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line)
                available = int(memory['MemAvailable'].split()[0])*1024
                minimum_available = available if minimum_available is None else min(minimum_available, available)
                if len(samples) < 20000:
                    samples.append([round(elapsed, 3), rss])
                if interrupted_at is None and (rss > args.host_rss_gib*1024**3 or available < args.minimum_available_gib*1024**3):
                    interrupted_at = elapsed
                    reason = 'rss_threshold' if rss > args.host_rss_gib*1024**3 else 'system_available_memory_reserve'
                    child.send_signal(signal.SIGINT)
                if interrupted_at is not None and elapsed-interrupted_at > 5:
                    child.terminate()
                if interrupted_at is not None and elapsed-interrupted_at > 10:
                    child.kill()
            except (FileNotFoundError, ProcessLookupError):
                pass
            time.sleep(.05)
    phases = []
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('{"phase":'):
            phases.append(json.loads(line))
    with sample_path.open('x') as stream:
        for sample in samples:
            stream.write(json.dumps(sample, separators=(',', ':'))+'\n')
    result = {'status': 'BOUNDED_COMMAND_MEMORY_DIAGNOSTIC_COMPLETE', 'child_pid': child.pid,
              'child_exit_code': child.returncode, 'child_argv': argv,
              'elapsed_seconds': time.perf_counter()-begin,
              'host_virtual_allocation_limit_gib': None if args.no_address_limit else args.host_address_gib,
              'host_virtual_allocation_limit_disabled': args.no_address_limit,
              'host_rss_interrupt_threshold_gib': args.host_rss_gib,
              'sampled_peak_rss_bytes': peak, 'interrupted_for_rss': reason == 'rss_threshold',
              'interrupt_reason': reason, 'interrupted_for_memory': interrupted_at is not None,
              'minimum_available_memory_reserve_gib': args.minimum_available_gib,
              'sampled_minimum_system_available_bytes': minimum_available,
              'phase_records': phases, 'rss_samples_seconds_bytes_file': str(sample_path),
              'rss_samples_sha256': sha(sample_path), 'rss_sample_count': len(samples),
              'log': str(log), 'log_sha256': sha(log), 'script_sha256': sha(Path(__file__)),
              'scope': 'Parent memory observation only; inspect the child evidence for physics and gradient results. '
                       'RSS sampling may miss transient peaks. This wrapper changes no model, data, or contact settings.'}
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items()
                      if key != 'rss_samples_seconds_bytes'}, indent=2), flush=True)


if __name__ == '__main__':
    main()

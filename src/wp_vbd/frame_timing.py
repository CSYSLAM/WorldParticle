"""Measure completed simulation frames at the caller's frame boundary."""
import time

import torch


class FrameTiming:
    def __init__(self, device, *, live=False, native_reference=False):
        self.device = torch.device(device)
        self.live = live
        self.native_reference = native_reference
        self.frames = 0
        self.seconds = 0.
        self.first_start = None
        self.last_end = None

    def _synchronize(self):
        if self.device.type == 'cuda':
            # Drain both Torch and Warp work on this CUDA device.
            torch.cuda.synchronize(self.device)

    def begin(self):
        if self.first_start is None:
            self._synchronize()
            self.first_start = time.perf_counter()
            return self.first_start
        return time.perf_counter()

    def complete(self, started_at):
        self._synchronize()
        self.last_end = time.perf_counter()
        elapsed = self.last_end - started_at
        self.seconds += elapsed
        self.frames += 1
        return elapsed

    def report(self):
        live_seconds = self.last_end - self.first_start if self.frames and self.live else None
        return {
            'device': str(self.device),
            'frames_timed': self.frames,
            'synchronization': 'cuda_device_at_frame_completion' if self.device.type == 'cuda' else 'cpu',
            'frame_work_seconds': self.seconds,
            'headless_inference_fps': (self.frames / self.seconds
                                       if self.seconds and not self.live and not self.native_reference else None),
            'headless_native_reference_fps': (self.frames / self.seconds
                                              if self.seconds and not self.live and self.native_reference else None),
            'live_render_seconds': live_seconds,
            'live_render_fps': self.frames / live_seconds if live_seconds else None,
        }

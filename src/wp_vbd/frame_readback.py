"""Read a simulation frame with one synchronized device-to-host transfer."""

import torch

from .native_array import native_tensor


class FrameReadback:
    def __init__(self, wp, device):
        self.wp = wp
        self.device = torch.device(device)
        self.layout = None

    def __call__(self, *arrays):
        if self.device.type != 'cuda':
            return tuple(array.numpy().copy() for array in arrays)

        fields = tuple(native_tensor(self.wp, array) for array in arrays)
        dtype = fields[0].dtype
        if any(field.dtype != dtype for field in fields):
            return tuple(array.numpy().copy() for array in arrays)
        layout = tuple((field.shape, field.numel()) for field in fields)
        if layout != self.layout or self.device_buffer.dtype != dtype:
            size = sum(count for _, count in layout)
            self.device_buffer = torch.empty(size, device=self.device, dtype=dtype)
            self.host_buffer = torch.empty(size, pin_memory=True, dtype=dtype)
            self.layout = layout

        start = 0
        for field, (_, count) in zip(fields, layout):
            self.device_buffer[start:start + count].copy_(field.reshape(-1))
            start += count
        self.host_buffer.copy_(self.device_buffer, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()

        snapshots = []
        view = self.host_buffer.numpy()
        start = 0
        for shape, count in layout:
            snapshots.append(view[start:start + count].reshape(shape).copy())
            start += count
        return tuple(snapshots)

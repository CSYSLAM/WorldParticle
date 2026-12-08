"""Optional inference routing of tensor-only neural blocks to a CUDA device.

Physical state, geometry, history, acceptance and sparse operators retain their
caller's device. Only the existing neural modules cross this boundary.
"""
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn


def _upload_pinned_packet(fields, buffers_by_dtype, device):
    groups = {}
    for index, field in enumerate(fields):
        groups.setdefault(field.dtype, []).append((index, field))
    result = [None] * len(fields)
    for dtype, group in groups.items():
        count = sum(field.numel() for _, field in group)
        if not count or count * group[0][1].element_size() > 32 * 2**20:
            for index, field in group:
                result[index] = field.to(device, non_blocking=True)
            continue
        buffers = buffers_by_dtype.get(dtype)
        if buffers is None or buffers[0].numel() < count:
            capacity = 1 << (count - 1).bit_length()
            host = torch.empty(capacity, dtype=dtype, device='cpu', pin_memory=True)
            target_device = torch.empty(capacity, dtype=dtype, device=device)
            buffers = buffers_by_dtype[dtype] = host, target_device
        host, target_device = buffers
        source, target = [], []
        offset = 0
        for index, field in group:
            size = field.numel()
            source.append(field)
            target.append(host.narrow(0, offset, size).view(field.shape))
            result[index] = target_device.narrow(0, offset, size).view(field.shape)
            offset += size
        torch._foreach_copy_(target, source)
        target_device[:count].copy_(host[:count], non_blocking=True)
    return result


class BackboneDeviceBridge:
    """Transfer one hierarchy input packet and return its full latent tensor."""

    def __init__(self, backbone, device, *, capture=False, allow_autocast=False, graph_capacity=3, row_bucket=64):
        self.device = torch.device(device)
        if self.device.type != 'cuda' or backbone.training:
            raise ValueError('Explicit CUDA device and evaluation-mode backbone required')
        self.backbone = backbone.to(self.device)
        self.replay = None
        if capture:
            from .neural_cuda_graph import BackboneReplay
            self.replay = BackboneReplay(backbone, maximum_entries=graph_capacity, row_bucket=row_bucket,
                                         allow_mixed=True, allow_autocast=allow_autocast)
        self.plans = OrderedDict()
        self.plan_capacity = max(4, graph_capacity)
        self.upload_buffers = {}
        self.calls = self.plan_transfers = 0

    def _upload(self, fields):
        return _upload_pinned_packet(fields, self.upload_buffers, self.device)

    def __call__(self, graph, layout, plan, values, *, retain_latent=False):
        if torch.is_grad_enabled() or self.backbone.training or any(v.device.type != 'cpu' for v in values):
            raise ValueError('CPU physics and CUDA backbone routing is inference only')
        movable = graph.movable
        key = id(plan), id(movable), None if movable.is_inference() else movable._version
        if key not in self.plans or movable.is_inference():
            def move(tensor):
                return tensor.to(self.device, non_blocking=True)
            components = tuple(
                replace(component, ids=move(component.ids), groups=tuple(map(move, component.groups)))
                for component in plan.components
            )
            cuda_plan = replace(plan, components=components, type_ids=tuple(map(move, plan.type_ids)))
            self.plans[key] = plan, movable, cuda_plan, move(movable)
            self.plan_transfers += 1
            if len(self.plans) > self.plan_capacity:
                self.plans.popitem(last=False)
        else:
            self.plans.move_to_end(key)
        _, _, cuda_plan, cuda_movable = self.plans[key]
        index_fields = [layout.relation_kind, *(index for slot in layout.slots for index in slot)]
        if self.replay is not None:
            index_fields.append(layout.incidence.flatten())
        packet = self._upload((*index_fields, *values))
        cuda_indices = packet[:len(index_fields)]
        cuda_values = packet[len(index_fields):]
        indices = cuda_indices[1:] if self.replay is None else cuda_indices[1:-1]
        slots = tuple(zip(indices[::2], indices[1::2]))
        incidence = layout.incidence if self.replay is None else cuda_indices[-1].view_as(layout.incidence)
        cuda_layout = SimpleNamespace(incidence=incidence, relation_kind=cuda_indices[0], slots=slots,
                                      rigid_pair_slots=getattr(layout, 'rigid_pair_slots', False))
        cuda_graph = SimpleNamespace(n=graph.n, movable=cuda_movable,
                                     component_batch=getattr(graph, 'component_batch', False),
                                     fast_rigid_contact=getattr(graph, 'fast_rigid_contact', False),
                                     metadata=graph.metadata, world=graph.world)
        # The latent readback, or the following temporal readback when both
        # modules share CUDA, completes the packet before the next substep.
        self.calls += 1
        if self.replay is None:
            latent = self.backbone._forward_layout(cuda_graph, cuda_layout, cuda_plan, *cuda_values)
        else:
            latent = self.replay(cuda_graph, cuda_layout, cuda_plan, cuda_values)
        return latent if retain_latent else latent.to('cpu')

    def report(self):
        return dict(enabled=True, neural_device=str(self.device), calls=self.calls,
                    plan_transfers=self.plan_transfers, graph_replay=None if self.replay is None else self.replay.report(),
                    nonblocking_uploads=True, pinned_packet_buffers=True,
                    scope='Shared hierarchy on CUDA, physical solver on CPU')


class TemporalDeviceBridge:
    """Evaluate the causal readout on CUDA and return the next accepted-history candidate."""

    def __init__(self, module, device, *, capture=False, resident_history=False, pinned_features=False):
        self.device = torch.device(device)
        if self.device.type != 'cuda' or module.training:
            raise ValueError('Temporal routing requires CUDA and an evaluation-mode readout')
        self.history_device = self.device if resident_history else torch.device('cpu')
        self.module = module.to(self.device)
        self.feature_buffers = {} if pinned_features else None
        self.replay = None
        if capture:
            from .neural_cuda_graph import TemporalReplay

            self.replay = TemporalReplay(module, maximum_entries=6, reuse_fp32_intervals=True)
        self.calls = 0
        self.resident_spatial_calls = 0

    def __call__(self, dt, latent, nodes, strain, volume, tokens, age, valid):
        features = (nodes, strain, volume)
        memory = (tokens, age, valid)
        if (torch.is_grad_enabled() or self.module.training
                or (latent.device.type != 'cpu' and latent.device != self.device)
                or any(value.device.type != 'cpu' for value in features)
                or any(value.device != self.history_device for value in memory)):
            raise ValueError('Temporal routing requires CPU features and history on its configured device')
        if self.feature_buffers is None:
            device_values = tuple(value.to(self.device, non_blocking=True) for value in (latent, *features, *memory))
        else:
            uploaded = _upload_pinned_packet(features, self.feature_buffers, self.device)
            device_values = (latent.to(self.device, non_blocking=True), *uploaded,
                             *(value.to(self.device, non_blocking=True) for value in memory))
        evaluate = self.replay if self.replay is not None else self.module._forward
        result = evaluate(dt, *device_values)
        self.calls += 1
        self.resident_spatial_calls += int(latent.device == self.device)
        # A single blocking readback preserves the separate physical commit
        # and avoids synchronizing once for every temporal output buffer.
        modified, tokens, age, valid = result
        if self.history_device == self.device:
            return modified.to('cpu'), tokens, age, valid
        if modified.dtype != tokens.dtype or modified.dtype != age.dtype:
            return tuple(value.to('cpu') for value in result)
        packed = torch.cat((modified.flatten(), tokens.flatten(), age.flatten(),
                            valid.flatten().to(modified.dtype))).to('cpu')
        slices = packed.split(tuple(value.numel() for value in result))
        restored = tuple(value.view_as(source) for value, source in zip(slices, result, strict=True))
        return *restored[:3], restored[3].bool()

    def report(self):
        return dict(device=str(self.device), calls=self.calls, resident_spatial_calls=self.resident_spatial_calls,
                    history_device=str(self.history_device),
                    packed_feature_upload=self.feature_buffers is not None,
                    graph_replay=None if self.replay is None else self.replay.report(),
                    commits='accepted physical intervals only')


class SurfaceMessageDeviceBridge:
    """Evaluate the existing paper/cloth message layers on the neural device."""

    def __init__(self, response, device, *, capture=False, resident_inputs=False):
        self.device = torch.device(device)
        if self.device.type != 'cuda' or response.training:
            raise ValueError('Surface message routing requires CUDA and evaluation mode')
        self.input_device = self.device if resident_inputs else torch.device('cpu')
        self.response = response
        response.messages.to(self.device)
        response.updates.to(self.device)
        self.capture = capture
        self.calls = self.hits = self.captures = 0
        self.entry = None

    def __call__(self, value, source, target, degree, geometry):
        fields = (value, source, target, degree, geometry)
        if torch.is_grad_enabled() or self.response.training or any(tensor.device != self.input_device for tensor in fields):
            raise ValueError('Surface CUDA messages require the configured input device and evaluation mode')
        self.calls += 1
        current = torch.cuda.current_stream(self.device)
        packed = tuple(tensor.to(self.device, non_blocking=True) for tensor in fields)
        encode = self.response.encode_messages
        if not self.capture or torch.is_autocast_enabled('cuda') or torch.cuda.is_current_stream_capturing():
            return encode(*packed).to(self.input_device)
        key = (current.cuda_stream, torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision(),
               tuple((tensor.shape, tensor.stride(), tensor.dtype) for tensor in packed))
        if self.entry is not None and self.entry[0] == key:
            _, buffers, output, graph = self.entry
            torch._foreach_copy_(list(buffers), list(packed))
            self.hits += 1
        else:
            # Resident features belong to a single physical proposal.
            # Capture with private input storage that survives its release.
            if self.input_device == self.device:
                packed = tuple(tensor.clone() for tensor in packed)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                encode(*packed)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = encode(*packed)
            current.wait_stream(stream)
            self.entry = key, packed, output, graph
            self.captures += 1
        graph.replay()
        if self.input_device == self.device:
            return output.clone()
        return output.to(self.input_device)

    def report(self):
        return dict(device=str(self.device), input_device=str(self.input_device), calls=self.calls,
                    graph_hits=self.hits, graph_captures=self.captures)


class NeuralDeviceBridge:
    def __init__(self, response, device):
        from .heterogeneous_backbone import AttentionBlock, ConditionalFFN
        if response.training:raise ValueError('Neural device routing is inference only')
        self.device=torch.device(device)
        if self.device.type!='cuda':raise ValueError('Explicit CUDA neural device required')
        self.handles=[];self.modules=[];self.stacks={}
        self.calls=self.host_to_device_bytes=self.device_to_host_bytes=0
        classes=(AttentionBlock,ConditionalFFN,nn.Sequential,nn.Linear,nn.LayerNorm,nn.Embedding)
        def select(module,name):
            if isinstance(module,classes):
                self.modules.append((name,module));return
            for child_name,child in module.named_children():select(child,name+'.'+child_name)
        select(response,'response')
        for name,module in self.modules:
            module.to(self.device);self.stacks[id(module)]=[]
            self.handles.append(module.register_forward_pre_hook(self._before,with_kwargs=True))
            self.handles.append(module.register_forward_hook(self._after,always_call=True))

    @staticmethod
    def _tensors(value):
        if isinstance(value,torch.Tensor):return [value]
        if isinstance(value,(tuple,list)):return [t for item in value for t in NeuralDeviceBridge._tensors(item)]
        if isinstance(value,dict):return [t for item in value.values() for t in NeuralDeviceBridge._tensors(item)]
        return []

    def _move(self,value,device,*,incoming):
        if isinstance(value,torch.Tensor):
            if value.device!=device:
                size=value.numel()*value.element_size()
                if incoming:self.host_to_device_bytes+=size
                else:self.device_to_host_bytes+=size
            return value.to(device)
        if isinstance(value,tuple):return tuple(self._move(v,device,incoming=incoming) for v in value)
        if isinstance(value,list):return [self._move(v,device,incoming=incoming) for v in value]
        if isinstance(value,dict):return {k:self._move(v,device,incoming=incoming) for k,v in value.items()}
        return value

    def _before(self,module,args,kwargs):
        if module.training or torch.is_grad_enabled():raise RuntimeError('Neural device routing is inference only')
        tensors=self._tensors((args,kwargs))
        if not tensors:raise ValueError('Tensor-only neural block inputs required')
        origins={t.device for t in tensors}
        if len(origins)!=1:raise ValueError('Neural block inputs must start on one device')
        origin=next(iter(origins))
        if origin.type!='cpu' and origin!=self.device:raise ValueError('Unexpected neural block caller device')
        self.stacks[id(module)].append(origin);self.calls+=1
        return self._move(args,self.device,incoming=True),self._move(kwargs,self.device,incoming=True)

    def _after(self,module,args,result):
        stack=self.stacks[id(module)]
        if not stack:return result
        origin=stack.pop()
        return self._move(result,origin,incoming=False)

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[]
        if any(self.stacks.values()):raise RuntimeError('Neural device call did not finish')

    def report(self):
        return {'enabled':True,'neural_device':str(self.device),'tensor_only_blocks':[name for name,_ in self.modules],
            'calls':self.calls,'host_to_device_bytes':self.host_to_device_bytes,'device_to_host_bytes':self.device_to_host_bytes,
            'scope':'Existing tensor-only neural modules on CUDA; original parameters retained. Physical operators and accepted history stay on the caller device. Inference only; no dynamics replacement or realtime claim.'}

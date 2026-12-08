"""Optional inference-only CUDA replay of pure attention blocks.

Every input is copied on each call. Physics, contact queries, topology plans,
acceptance and history commit stay outside these graphs.
"""
from collections import OrderedDict
from contextlib import contextmanager
import gc
import math
import struct
from types import SimpleNamespace

import torch


@contextmanager
def _capture_inference_graph(graph, stream, *, trim_allocator):
    torch.cuda.synchronize(stream.device)
    if trim_allocator:
        gc.collect()
        torch.cuda.empty_cache()
    # Each graph owns its private pool. Keep the warmed allocator state on
    # later captures and prevent unrelated cyclic reclamation inside capture.
    collecting = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.stream(stream):
            graph.capture_begin()
            try:
                yield
            finally:
                graph.capture_end()
    finally:
        if collecting:
            gc.enable()


class AttentionReplay:
    def __init__(self, module, maximum_entries=2):
        if maximum_entries<1:raise ValueError('Positive neural graph cache capacity required')
        self.module=module
        self.maximum_entries=maximum_entries
        self.entries=OrderedDict()
        self.seen=OrderedDict()
        self.calls=self.hits=self.captures=self.evictions=self.warmup_evaluations=0

    def __call__(self, query, context, sizes):
        self.calls+=1
        if self.module.training or torch.is_grad_enabled() or query.device.type!='cuda':
            return self.module._eager_attention(query,context,sizes)
        if torch.cuda.is_current_stream_capturing():
            return self.module._eager_attention(query,context,sizes)
        if any(t.device!=query.device for t in (context,sizes)):
            raise ValueError('A neural replay requires inputs on one CUDA device')
        autocast_enabled=torch.is_autocast_enabled(query.device.type)
        autocast_dtype=torch.get_autocast_dtype(query.device.type) if autocast_enabled else None
        key=(query.device,self.module.width,self.module.heads,tuple((tuple(t.shape),t.dtype) for t in (query,context,sizes)),
             autocast_enabled,autocast_dtype,
             tuple(p.data_ptr() for p in self.module.parameters()))
        if key not in self.entries:
            self.seen[key]=self.seen.get(key,0)+1
            self.seen.move_to_end(key)
            while len(self.seen)>32:self.seen.popitem(last=False)
            # Avoid compiling one-off topology shapes. These calls execute the
            # same pure NN; they do not advance physics or consume a teacher.
            if self.seen[key]<3:
                return self.module._eager_attention(query,context,sizes)
            if len(self.entries)>=self.maximum_entries:
                # A graph's private pool must outlive all queued users. The
                # barrier is paid only at eviction, never on a cache hit.
                torch.cuda.synchronize(query.device)
                self.entries.popitem(last=False);self.evictions+=1
            current=torch.cuda.current_stream(query.device)
            stream=torch.cuda.Stream(device=query.device);stream.wait_stream(current)
            buffers=tuple(t.clone(memory_format=torch.contiguous_format) for t in (query,context,sizes))
            # Clones were enqueued on current after the initial dependency.
            stream.wait_stream(current)
            # Capture casts from the persistent FP32 parameters too. Autocast
            # weight-cache buffers may disappear when the caller exits its
            # precision context, and must not become graph inputs.
            with torch.cuda.stream(stream),torch.no_grad(),torch.autocast(
                    query.device.type,enabled=autocast_enabled,dtype=autocast_dtype,cache_enabled=False):
                for _ in range(3):self.module._eager_attention(*buffers)
            current.wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream),torch.no_grad(),torch.autocast(
                    query.device.type,enabled=autocast_enabled,dtype=autocast_dtype,cache_enabled=False):
                output=self.module._eager_attention(*buffers)
            current.wait_stream(stream)
            self.entries[key]=(buffers,output,graph)
            self.captures+=1;self.warmup_evaluations+=4
        else:
            self.hits+=1
            self.entries.move_to_end(key)
        buffers,output,graph=self.entries[key]
        for target,value in zip(buffers,(query,context,sizes)):target.copy_(value)
        graph.replay()
        current=torch.cuda.current_stream(query.device)
        for tensor in (*buffers,output):tensor.record_stream(current)
        # Owned output: later replay cannot mutate an earlier NN result.
        return output.clone()


def enable_attention_replay(model,maximum_entries=2):
    from .heterogeneous_backbone import AttentionBlock
    if model.training:raise ValueError('Neural replay is an inference-only option')
    layers=[module for module in model.modules() if isinstance(module,AttentionBlock)]
    if not layers:raise ValueError('Attention hierarchy required')
    for module in layers:
        if getattr(module,'_attention_replay',None) is not None:
            raise ValueError('Neural replay is already configured')
        module._attention_replay=AttentionReplay(module,maximum_entries)


def attention_replay_report(model):
    caches=[getattr(module,'_attention_replay',None) for module in model.modules()]
    caches=[cache for cache in caches if cache is not None]
    return {'enabled':bool(caches),'attention_blocks':len(caches),
            'autocast_policy_in_cache_key':True,'autocast_weight_cache_during_capture':False,
            **{name:sum(getattr(c,name) for c in caches) for name in ('calls','hits','captures','evictions','warmup_evaluations')},
            'resident_graphs':sum(len(c.entries) for c in caches),
            'resident_input_output_bytes':sum(t.numel()*t.element_size() for c in caches for buffers,output,graph in c.entries.values() for t in (*buffers,output)),
            'scope':'Pure attention inference only; all query/context/multiplicity values refreshed. Training or grad-enabled calls use eager. Physics, collision/topology, fixed physical budget and acceptance/history logic are unchanged. Warmup/capture NN evaluations are counted and included in wall time. Logical buffer bytes exclude graph temporary pools.'}


class BackboneReplay:
    """Replay the shared network with live relation inputs and padded row counts."""

    def __init__(self, module, *, maximum_entries=8, row_bucket=16, allow_mixed=False, allow_autocast=False):
        if maximum_entries<1 or row_bucket<1:
            raise ValueError('Positive graph cache capacity and bucket size required')
        self.module=module
        self.maximum_entries=maximum_entries
        self.row_bucket=row_bucket
        self.allow_mixed=allow_mixed
        self.allow_autocast=allow_autocast
        self.entries=OrderedDict()
        self.seen=OrderedDict()
        self.calls=self.hits=self.captures=self.evictions=0
        self.eviction_cache_trims = 0

    def __call__(self, scene, layout, plan, values):
        self.calls+=1
        nodes,*relation_values=values
        rigid_slots=getattr(layout,'rigid_pair_slots',False)
        mixed_slots=self.allow_mixed and scene.metadata.get('reuse_neural_partition',False)
        autocast = torch.is_autocast_enabled('cuda')
        if (self.module.training or torch.is_grad_enabled() or not nodes.is_cuda
                or (autocast and not self.allow_autocast)
                or torch.cuda.is_current_stream_capturing()
                or not (rigid_slots or mixed_slots)):
            return self.module._forward_layout(scene,layout,plan,*values)
        precision = torch.get_autocast_dtype('cuda') if autocast else None
        count=len(layout.incidence)
        # Mixed incidence can omit owners. Reserve an inactive sentinel row
        # for unused slot entries so their reductions never touch real rows.
        required=count+int(not rigid_slots)
        width=max(self.row_bucket,(required+self.row_bucket-1)//self.row_bucket*self.row_bucket)
        current=torch.cuda.current_stream(nodes.device)
        key=(id(plan),nodes.device,current.cuda_stream,nodes.shape,width,rigid_slots,len(layout.slots),
             bool(getattr(scene,'component_batch',False)),bool(getattr(scene,'fast_rigid_contact',False)),
             tuple(value.dtype for value in values),torch.are_deterministic_algorithms_enabled(),
             torch.get_float32_matmul_precision(), precision,
             tuple(value.data_ptr() for value in self.module.parameters()))
        if not rigid_slots and key not in self.entries:
            self.seen[key]=self.seen.get(key,0)+1
            self.seen.move_to_end(key)
            if len(self.seen)>32:
                self.seen.popitem(last=False)
            if self.seen[key]<2:
                return self.module._forward_layout(scene,layout,plan,*values)
        if key in self.entries:
            self.hits+=1
            self.entries.move_to_end(key)
            buffers, static_layout, output, capture, _ = self.entries[key]
            self._fill(scene,layout,values,buffers,static_layout,count,rigid_slots)
        else:
            if len(self.entries)>=self.maximum_entries:
                torch.cuda.synchronize(nodes.device)
                self.entries.popitem(last=False)
                self.evictions+=1
                # Different contact layouts can leave large idle allocator
                # segments after their private graph pools are released.
                idle_bytes = torch.cuda.memory_reserved(nodes.device) - torch.cuda.memory_allocated(nodes.device)
                if idle_bytes > 2**30:
                    torch.cuda.empty_cache()
                    self.eviction_cache_trims += 1
            buffers=(torch.empty_like(nodes),*[value.new_zeros((len(value),width,*value.shape[2:]))
                                                for value in relation_values])
            incidence=layout.incidence.new_empty(width,layout.incidence.shape[1])
            kinds=layout.relation_kind.new_empty(width)
            if rigid_slots:
                rows=torch.arange(width,device=nodes.device)
                empty=rows[:0]
                slots=((rows,incidence[:,0]),(rows,incidence[:,1]),(empty,empty),(empty,empty))
            else:
                slots=tuple((rows.new_empty(width),ids.new_empty(width)) for rows,ids in layout.slots)
            static_layout=SimpleNamespace(incidence=incidence,relation_kind=kinds,slots=slots)
            self._fill(scene,layout,values,buffers,static_layout,count,rigid_slots)
            stream=torch.cuda.Stream(device=nodes.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream), torch.autocast('cuda', enabled=autocast, dtype=precision, cache_enabled=False):
                for _ in range(2):
                    self.module._forward_layout(scene,static_layout,plan,*buffers)
            current.wait_stream(stream)
            capture=torch.cuda.CUDAGraph()
            with torch.autocast('cuda', enabled=autocast, dtype=precision, cache_enabled=False):
                with _capture_inference_graph(capture, stream, trim_allocator=not self.captures):
                    output=self.module._forward_layout(scene,static_layout,plan,*buffers)
            current.wait_stream(stream)
            # Keep the plan and its indices alive for the graph's private pool.
            self.entries[key]=(buffers,static_layout,output,capture,plan)
            self.captures+=1
        capture.replay()
        return output.clone()

    @staticmethod
    def _fill(scene, layout, values, buffers, static_layout, count, rigid_slots):
        targets = [buffers[0], *(target[:, :count] for target in buffers[1:]),
                   static_layout.incidence[:count], static_layout.relation_kind[:count]]
        source = [*values, layout.incidence, layout.relation_kind]
        if not rigid_slots:
            for (target_rows, target_ids), (rows, ids) in zip(static_layout.slots, layout.slots):
                targets.extend((target_rows[:len(rows)], target_ids[:len(ids)]))
                source.extend((rows, ids))
        torch._foreach_copy_(targets, source)
        # The backbone masks relation features, material and masks by
        # activity before any learned operation. Only the activity tail
        # must be cleared when a smaller graph occupies the same buffers.
        buffers[-1][:, count:].zero_()
        # Masked padding has no mobile incident nodes.
        static_layout.incidence[count:, :2].fill_(scene.world)
        static_layout.incidence[count:, 2:].fill_(-1)
        static_layout.relation_kind[count:].fill_(7)
        if not rigid_slots:
            sentinel=len(static_layout.incidence)-1
            for (target_rows,target_ids),(rows,ids) in zip(static_layout.slots,layout.slots):
                target_rows[len(rows):].fill_(sentinel)
                target_ids[len(ids):].fill_(scene.world)

    def report(self):
        return {'calls':self.calls,'captures':self.captures,'hits':self.hits,'evictions':self.evictions,
                'eviction_cache_trims':self.eviction_cache_trims,
                'maximum_entries':self.maximum_entries,
                'resident_graphs':len(self.entries),'relation_row_bucket':self.row_bucket,
                'warmup_evaluations':2*self.captures}


class TemporalReplay:
    """Capture the temporal readout while refreshing accepted history on every step."""

    def __init__(self, module, *, maximum_entries=2, reuse_fp32_intervals=False, staged_interval=False):
        if maximum_entries < 1:
            raise ValueError('Positive temporal graph cache capacity required')
        self.module = module
        self.maximum_entries = maximum_entries
        self.reuse_fp32_intervals = reuse_fp32_intervals
        self.staged_interval = staged_interval
        self.entries = {}
        self.hits = 0

    def __call__(self, dt, *values):
        latent = values[0]
        if (self.module.training or torch.is_grad_enabled() or not latent.is_cuda
                or torch.is_autocast_enabled('cuda') or torch.cuda.is_current_stream_capturing()):
            return self.module._forward(dt, *values)
        current = torch.cuda.current_stream(latent.device)
        # The readout uses the interval only for FP32 age addition and
        # FP32 log-interval features. Preserve both rounded operands.
        fp32 = latent.dtype == torch.float32
        staged = self.staged_interval and fp32 and self.module.project[1].weight.dtype == torch.float32
        rounded = (dt, math.log(dt * 180.)) if staged or (self.reuse_fp32_intervals and fp32) else None
        interval = None if staged else struct.pack('=ff', *rounded) if rounded is not None else dt
        key = (latent.device, current.cuda_stream, interval,
               tuple((value.shape, value.stride(), value.dtype) for value in values),
               torch.are_deterministic_algorithms_enabled(), torch.get_float32_matmul_precision(),
               tuple(parameter.data_ptr() for parameter in self.module.parameters()))
        if key in self.entries:
            buffers, output, graph = self.entries[key]
            torch._foreach_copy_(list(buffers[:-1] if staged else buffers), list(values))
            if staged:
                buffers[-1].copy_(torch.tensor(rounded, dtype=torch.float32), non_blocking=True)
            self.hits += 1
        elif len(self.entries) < self.maximum_entries:
            buffers = tuple(value.clone(memory_format=torch.preserve_format) for value in values)
            if staged:
                buffers = (*buffers, torch.tensor(rounded, dtype=torch.float32, device=latent.device))
                captured_dt, captured_values = buffers[-1], buffers[:-1]
            else:
                captured_dt, captured_values = dt, buffers
            stream = torch.cuda.Stream(device=latent.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.module._forward(captured_dt, *captured_values)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with _capture_inference_graph(graph, stream, trim_allocator=not self.entries):
                output = self.module._forward(captured_dt, *captured_values)
            current.wait_stream(stream)
            self.entries[key] = buffers, output, graph
        else:
            return self.module._forward(dt, *values)
        graph.replay()
        return tuple(value.clone() for value in output)

    def report(self):
        report = dict(hits=self.hits, captures=len(self.entries), warmup_evaluations=len(self.entries))
        if self.staged_interval:
            report['staged_interval'] = True
        return report

"""Optional lossless resident top-k FFNs; dense remains the first control.

This implementation uses device-side token indexing and bounded expert calls.
It does not claim fused grouped-GEMM throughput or whole-frame sparse weights.
"""
import copy

import torch
from torch import nn


class ConditionalExperts(nn.Module):
    def __init__(self, dense, experts=4, top_k=2):
        super().__init__()
        if not 1 <= top_k <= experts or experts < 2:
            raise ValueError('Valid top-k and at least two resident experts required')
        width = dense[0].in_features
        self.experts = nn.ModuleList([copy.deepcopy(dense) for _ in range(experts)])
        self.router = nn.Linear(width, experts)
        nn.init.normal_(self.router.weight, std=.002)
        nn.init.zeros_(self.router.bias)
        self.top_k = top_k
        self.last_balance_loss = None
        self.last_counts = None

    def forward(self, value):
        flat = value.flatten(0, -2)
        logits = self.router(flat)
        scores, chosen = logits.topk(self.top_k, dim=-1, sorted=True)
        weights = scores.softmax(-1)
        result = torch.zeros_like(flat)
        counts = []
        for index, expert in enumerate(self.experts):
            tokens, slot = torch.where(chosen == index)
            counts.append((chosen == index).sum())
            # No capacity truncation, CPU parameter paging or .item() routing.
            # Dynamic selection is explicit; graph/fusion is a separate gate.
            output = expert(flat[tokens]) * weights[tokens, slot, None]
            result = result.index_add(0, tokens, output)
        self.last_counts = torch.stack(counts).detach()
        probabilities = logits.softmax(-1).mean(0)
        frequency = self.last_counts.to(logits.dtype) / max(1, flat.shape[0] * self.top_k)
        self.last_balance_loss = len(self.experts) * (probabilities * frequency).sum()
        return result.reshape_as(value)


def install(backbone, *, experts, top_k):
    for layers, indices in ((backbone.encoder, (4, 5)), (backbone.decoder, (2, 3))):
        for index in indices:
            layers[index].ffn = ConditionalExperts(layers[index].ffn, experts, top_k)

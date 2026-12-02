"""Shared attention with an aligned CUDA backward layout."""

import torch
from torch.nn import functional as F


def scaled_attention(query, key, value, bias):
    if (query.is_cuda and torch.is_grad_enabled()
            and any(tensor.requires_grad for tensor in (query, key, value, bias))):
        # CUDA's fused backward requires aligned bias strides. Pad real
        # storage so the stride also survives autograd's CPU saved tensors.
        padding = -key.shape[-2] % 8
        if padding:
            key = F.pad(key, (0, 0, 0, padding))
            value = F.pad(value, (0, 0, 0, padding))
            bias = F.pad(bias, (0, padding), value=False if bias.dtype==torch.bool else -torch.inf)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=bias, dropout_p=0.)

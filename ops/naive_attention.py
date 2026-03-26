"""
Python wrapper for the naive GQA CUDA kernels (Steps 4-6).

Usage:
    from ops.naive_attention import gqa_qk, gqa_naive

    scores = gqa_qk(Q, K)            # Step 4: just QK^T / sqrt(D)
    output = gqa_naive(Q, K, V)       # Step 5: full fused attention
"""
import os
import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_HERE, "..", "csrc", "naive")

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load(
            name="gqa_naive_cuda",
            sources=[
                os.path.join(_CSRC, "gqa_naive.cpp"),
                os.path.join(_CSRC, "gqa_naive.cu"),
            ],
            verbose=True,
        )
    return _module


def gqa_qk(Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Step 4 — Compute scaled QK^T scores using the tiled CUDA kernel.

    Args:
        Q: [B, H_q,  S, D]  float32 CUDA tensor
        K: [B, H_kv, S, D]  float32 CUDA tensor
    Returns:
        scores: [B, H_q, S, S]  float32
    """
    Q = Q.contiguous().cuda()
    K = K.contiguous().cuda()
    return _get_module().gqa_qk_forward(Q, K)


def gqa_naive(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
              causal: bool = False) -> torch.Tensor:
    """
    Step 5 — Full fused GQA forward: QK^T → softmax → ×V.

    Args:
        Q: [B, H_q,  S, D]  float32 CUDA tensor
        K: [B, H_kv, S, D]  float32 CUDA tensor
        V: [B, H_kv, S, D]  float32 CUDA tensor
        causal: apply causal (upper-triangular) mask
    Returns:
        O: [B, H_q, S, D]  float32
    """
    Q = Q.contiguous().cuda()
    K = K.contiguous().cuda()
    V = V.contiguous().cuda()
    return _get_module().gqa_naive_forward(Q, K, V, causal)

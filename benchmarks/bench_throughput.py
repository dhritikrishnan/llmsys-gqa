"""
Throughput benchmark — measures TFLOPS and effective HBM bandwidth
for each implementation.

Run:  python -m benchmarks.bench_throughput
"""
import torch
import torch.nn.functional as F
import yaml
import os
import math
from tabulate import tabulate


def load_config():
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "benchmark_configs.yaml")
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _make_tensors(B, H_q, H_kv, S, D, device="cuda"):
    Q = torch.randn(B, H_q, S, D, device=device)
    K = torch.randn(B, H_kv, S, D, device=device)
    V = torch.randn(B, H_kv, S, D, device=device)
    return Q, K, V


def time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters  # ms


def compute_attention_flops(B, H_q, S, D):
    """
    FLOPs for full attention forward pass:
      QK^T:    2 * B * H_q * S * S * D   (matmul)
      softmax: ~5 * B * H_q * S * S      (max, sub, exp, sum, div)
      AV:      2 * B * H_q * S * S * D   (matmul)
    """
    qk_flops = 2 * B * H_q * S * S * D
    softmax_flops = 5 * B * H_q * S * S
    av_flops = 2 * B * H_q * S * S * D
    return qk_flops + softmax_flops + av_flops


def compute_hbm_bytes(B, H_q, H_kv, S, D):
    """
    Minimum HBM bytes read+written for attention (no attn matrix materialised):
      Read:  Q + K + V
      Write: O
    """
    q_bytes = B * H_q * S * D * 4
    k_bytes = B * H_kv * S * D * 4
    v_bytes = B * H_kv * S * D * 4
    o_bytes = B * H_q * S * D * 4
    return q_bytes + k_bytes + v_bytes + o_bytes


# ---------- implementations ----------

def pytorch_sdpa(Q, K, V, causal=False):
    group_size = Q.shape[1] // K.shape[1]
    K_exp = K.repeat_interleave(group_size, dim=1)
    V_exp = V.repeat_interleave(group_size, dim=1)
    return F.scaled_dot_product_attention(Q, K_exp, V_exp, is_causal=causal)


def pytorch_reference(Q, K, V, causal=False):
    from reference.gqa_reference import gqa_reference
    return gqa_reference(Q, K, V, causal=causal)


def cuda_naive(Q, K, V, causal=False):
    from ops.naive_attention import gqa_naive
    return gqa_naive(Q, K, V, causal=causal)


IMPLEMENTATIONS = {
    "PyTorch SDPA":      pytorch_sdpa,
    "PyTorch Reference": pytorch_reference,
    "CUDA Naive":        cuda_naive,
}


def run_throughput_sweep(cfg):
    defaults = cfg["defaults"]
    sweep = cfg["sequence_sweep"]
    B, D = sweep["B"], sweep["D"]
    warmup, iters = defaults["warmup_iters"], defaults["bench_iters"]

    rows = []
    for c in sweep["configs"]:
        H_q, H_kv, S = c["H_q"], c["H_kv"], c["S"]
        Q, K, V = _make_tensors(B, H_q, H_kv, S, D)

        total_flops = compute_attention_flops(B, H_q, S, D)
        min_hbm = compute_hbm_bytes(B, H_q, H_kv, S, D)
        arith_intensity = total_flops / min_hbm

        row = {
            "Config": f"S={S}",
            "FLOPS": f"{total_flops/1e9:.1f}G",
            "Min HBM": f"{min_hbm/1e6:.1f}MB",
            "Arith Int": f"{arith_intensity:.1f}",
        }

        for name, fn in IMPLEMENTATIONS.items():
            try:
                ms = time_fn(lambda: fn(Q, K, V, causal=False), warmup, iters)
                tflops = total_flops / (ms * 1e-3) / 1e12
                bw_gbps = min_hbm / (ms * 1e-3) / 1e9
                row[f"{name} TFLOPS"] = f"{tflops:.2f}"
                row[f"{name} BW(GB/s)"] = f"{bw_gbps:.1f}"
            except Exception as e:
                row[f"{name} TFLOPS"] = "ERR"
                row[f"{name} BW(GB/s)"] = "ERR"

        rows.append(row)

    print("\n=== Throughput & Bandwidth: Sequence Length Sweep ===")
    print(f"    B={B}, H_q={sweep['configs'][0]['H_q']}, "
          f"H_kv={sweep['configs'][0]['H_kv']}, D={D}")
    print(tabulate(rows, headers="keys", tablefmt="github"))

    print("\nColumns:")
    print("  FLOPS      — total floating-point operations for the forward pass")
    print("  Min HBM    — minimum bytes read+written (Q+K+V+O, no attn matrix)")
    print("  Arith Int  — arithmetic intensity (FLOPS / bytes); >100 = compute-bound")
    print("  TFLOPS     — achieved tera-FLOPS")
    print("  BW (GB/s)  — effective HBM bandwidth (min_bytes / time)")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    cfg = load_config()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Warmup: {cfg['defaults']['warmup_iters']}  Iters: {cfg['defaults']['bench_iters']}")
    run_throughput_sweep(cfg)

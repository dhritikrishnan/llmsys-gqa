"""
Latency benchmark — measures wall-clock time (ms) for each implementation
across sequence lengths and GQA configurations.

Run:  python -m benchmarks.bench_latency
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
    """Time a CUDA function using cuda events (accurate, no CPU sync noise)."""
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

    return start.elapsed_time(end) / iters  # ms per call


# ---------- implementations to benchmark ----------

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
    "PyTorch SDPA":     pytorch_sdpa,
    "PyTorch Reference": pytorch_reference,
    "CUDA Naive":       cuda_naive,
}


def run_sequence_sweep(cfg):
    defaults = cfg["defaults"]
    sweep = cfg["sequence_sweep"]
    B, D = sweep["B"], sweep["D"]
    warmup, iters = defaults["warmup_iters"], defaults["bench_iters"]

    rows = []
    for c in sweep["configs"]:
        H_q, H_kv, S = c["H_q"], c["H_kv"], c["S"]
        Q, K, V = _make_tensors(B, H_q, H_kv, S, D)
        row = {"Config": f"S={S}  H_q={H_q} H_kv={H_kv}"}

        for name, fn in IMPLEMENTATIONS.items():
            try:
                ms = time_fn(lambda: fn(Q, K, V, causal=False), warmup, iters)
                row[f"{name} (ms)"] = f"{ms:.3f}"
            except Exception as e:
                row[f"{name} (ms)"] = f"ERR: {e}"
        rows.append(row)

    print("\n=== Latency: Sequence Length Sweep (non-causal) ===")
    print(tabulate(rows, headers="keys", tablefmt="github"))


def run_group_sweep(cfg):
    defaults = cfg["defaults"]
    sweep = cfg["group_sweep"]
    B, S, D = sweep["B"], sweep["S"], sweep["D"]
    warmup, iters = defaults["warmup_iters"], defaults["bench_iters"]

    rows = []
    for c in sweep["configs"]:
        H_q, H_kv = c["H_q"], c["H_kv"]
        label = c.get("label", f"H_q={H_q} H_kv={H_kv}")
        Q, K, V = _make_tensors(B, H_q, H_kv, S, D)
        row = {"Config": label}

        for name, fn in IMPLEMENTATIONS.items():
            try:
                ms = time_fn(lambda: fn(Q, K, V, causal=False), warmup, iters)
                row[f"{name} (ms)"] = f"{ms:.3f}"
            except Exception as e:
                row[f"{name} (ms)"] = f"ERR: {e}"
        rows.append(row)

    print("\n=== Latency: Group Ratio Sweep (S=1024, non-causal) ===")
    print(tabulate(rows, headers="keys", tablefmt="github"))


def run_causal_sweep(cfg):
    defaults = cfg["defaults"]
    sweep = cfg["causal_sweep"]
    B, H_q, H_kv, D = sweep["B"], sweep["H_q"], sweep["H_kv"], sweep["D"]
    warmup, iters = defaults["warmup_iters"], defaults["bench_iters"]

    rows = []
    for c in sweep["configs"]:
        S, causal = c["S"], c["causal"]
        Q, K, V = _make_tensors(B, H_q, H_kv, S, D)
        row = {"Config": f"S={S}  causal={causal}"}

        for name, fn in IMPLEMENTATIONS.items():
            try:
                ms = time_fn(lambda: fn(Q, K, V, causal=causal), warmup, iters)
                row[f"{name} (ms)"] = f"{ms:.3f}"
            except Exception as e:
                row[f"{name} (ms)"] = f"ERR: {e}"
        rows.append(row)

    print("\n=== Latency: Causal vs Non-Causal ===")
    print(tabulate(rows, headers="keys", tablefmt="github"))


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    cfg = load_config()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Warmup: {cfg['defaults']['warmup_iters']}  Iters: {cfg['defaults']['bench_iters']}")
    run_sequence_sweep(cfg)
    run_group_sweep(cfg)
    run_causal_sweep(cfg)

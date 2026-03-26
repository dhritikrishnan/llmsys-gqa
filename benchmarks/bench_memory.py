"""
Memory benchmark — measures peak GPU memory allocation for each implementation
across sequence lengths. Demonstrates O(S^2) vs O(S) scaling.

Run:  python -m benchmarks.bench_memory
"""
import torch
import torch.nn.functional as F
import yaml
import os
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


def measure_peak_memory(fn, Q, K, V, causal=False):
    """Run fn and return peak memory allocated (MB) above the input baseline."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    _ = fn(Q, K, V, causal)
    torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated()
    return (peak - baseline) / (1024 ** 2)  # MB above baseline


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


def run_memory_sweep(cfg):
    sweep = cfg["sequence_sweep"]
    B, D = sweep["B"], sweep["D"]

    rows = []
    for c in sweep["configs"]:
        H_q, H_kv, S = c["H_q"], c["H_kv"], c["S"]

        # theoretical attention matrix size
        attn_matrix_mb = B * H_q * S * S * 4 / (1024 ** 2)

        row = {
            "Config": f"S={S}",
            "Attn matrix (MB)": f"{attn_matrix_mb:.1f}",
        }

        for name, fn in IMPLEMENTATIONS.items():
            try:
                Q, K, V = _make_tensors(B, H_q, H_kv, S, D)
                peak_mb = measure_peak_memory(fn, Q, K, V, causal=False)
                row[f"{name} (MB)"] = f"{peak_mb:.1f}"
                del Q, K, V
                torch.cuda.empty_cache()
            except Exception as e:
                row[f"{name} (MB)"] = f"ERR: {e}"

        rows.append(row)

    print("\n=== Peak Memory Above Input Baseline (non-causal) ===")
    print(f"    B={B}, H_q={sweep['configs'][0]['H_q']}, "
          f"H_kv={sweep['configs'][0]['H_kv']}, D={D}")
    print(tabulate(rows, headers="keys", tablefmt="github"))

    print("\nNote: 'Attn matrix' column = B*H_q*S*S*4 bytes — the theoretical")
    print("cost of materialising the full attention matrix. CUDA Naive should")
    print("be well below this (scores stay in thread-local / register memory).")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    cfg = load_config()
    print(f"GPU: {torch.cuda.get_device_name()}")
    run_memory_sweep(cfg)

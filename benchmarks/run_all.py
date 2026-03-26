"""
Run all benchmarks in sequence and print a combined report.

Run:  python -m benchmarks.run_all
"""
import torch

from benchmarks.bench_latency import load_config, run_sequence_sweep, run_group_sweep, run_causal_sweep
from benchmarks.bench_memory import run_memory_sweep
from benchmarks.bench_throughput import run_throughput_sweep


def main():
    assert torch.cuda.is_available(), "CUDA required"
    cfg = load_config()

    print("=" * 72)
    print("GQA Kernel Benchmark Suite")
    print("=" * 72)
    print(f"GPU:     {torch.cuda.get_device_name()}")
    print(f"Warmup:  {cfg['defaults']['warmup_iters']} iters")
    print(f"Bench:   {cfg['defaults']['bench_iters']} iters")
    print("=" * 72)

    print("\n\n>>> LATENCY BENCHMARKS <<<")
    run_sequence_sweep(cfg)
    run_group_sweep(cfg)
    run_causal_sweep(cfg)

    print("\n\n>>> MEMORY BENCHMARKS <<<")
    run_memory_sweep(cfg)

    print("\n\n>>> THROUGHPUT BENCHMARKS <<<")
    run_throughput_sweep(cfg)

    print("\n" + "=" * 72)
    print("Profiling tip: for cache-hit rates and detailed GPU metrics, run:")
    print("  ncu --set full -o profile python -m benchmarks.bench_latency")
    print("Then open the .ncu-rep file in Nsight Compute to inspect:")
    print("  - L1/L2 hit rates")
    print("  - Shared memory bank conflicts")
    print("  - Memory throughput (HBM read/write)")
    print("  - Occupancy and warp stall reasons")
    print("=" * 72)


if __name__ == "__main__":
    main()

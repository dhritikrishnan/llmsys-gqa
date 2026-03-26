"""
Step 3 — Memory Layout & Access Pattern Analysis

Run:  python -m reference.memory_analysis

Prints stride information, HBM read estimates, and documents the
tiling strategy that drives the CUDA kernels in Steps 4-6.
"""
import torch
import math


def print_strides(name, t):
    print(f"  {name}  shape={list(t.shape)}  strides={list(t.stride())}  "
          f"contiguous={t.is_contiguous()}")


def bytes_gb(elements, dtype_bytes=4):
    return elements * dtype_bytes / (1024 ** 3)


def analyze(B=4, H_q=32, H_kv=8, S=2048, D=64):
    print("=" * 72)
    print("GQA Memory Layout & Access Pattern Analysis")
    print("=" * 72)
    group_size = H_q // H_kv
    print(f"\nConfig:  B={B}  H_q={H_q}  H_kv={H_kv}  S={S}  D={D}")
    print(f"         group_size={group_size}  (each KV head shared by {group_size} Q heads)\n")

    # ------------------------------------------------------------------ #
    # 1. Tensor strides (row-major / C-contiguous)                       #
    # ------------------------------------------------------------------ #
    Q = torch.randn(B, H_q, S, D)
    K = torch.randn(B, H_kv, S, D)
    V = torch.randn(B, H_kv, S, D)

    print("— Tensor strides (row-major) —")
    print_strides("Q [B, H_q, S, D]", Q)
    print_strides("K [B, H_kv, S, D]", K)
    print_strides("V [B, H_kv, S, D]", V)

    print(f"\n  Interpretation:")
    print(f"    Q stride = ({H_q*S*D}, {S*D}, {D}, 1)")
    print(f"    → Last dim (D) is contiguous in memory.")
    print(f"    → Moving along S (sequence) jumps D={D} floats = {D*4} bytes.")
    print(f"    → Moving along H (heads) jumps S*D={S*D} floats = {S*D*4} bytes.")
    print(f"    For coalesced GPU reads, consecutive threads should access")
    print(f"    consecutive addresses along the D dimension.\n")

    # ------------------------------------------------------------------ #
    # 2. HBM read budget — naive (materialises attention matrix)         #
    # ------------------------------------------------------------------ #
    Br = 32  # query-tile rows
    Bc = 32  # key-tile rows

    num_q_tiles = math.ceil(S / Br)
    num_k_tiles = math.ceil(S / Bc)

    q_elements = B * H_q * S * D
    k_elements = B * H_kv * S * D
    v_elements = k_elements
    attn_elements = B * H_q * S * S  # the full attention matrix

    # Naive: read Q once, K once per Q-tile, V once, write+read attn matrix
    k_reads_naive = k_elements * num_q_tiles  # K re-read for every Q tile
    total_naive = q_elements + k_reads_naive + v_elements + 2 * attn_elements

    print("— HBM reads: fully-naive (materialises S×S attention matrix) —")
    print(f"  Q       read once:            {bytes_gb(q_elements):.4f} GB")
    print(f"  K       read {num_q_tiles}× (once/Q-tile): {bytes_gb(k_reads_naive):.4f} GB")
    print(f"  V       read once:            {bytes_gb(v_elements):.4f} GB")
    print(f"  Attn    write + read:         {bytes_gb(2*attn_elements):.4f} GB")
    print(f"  TOTAL:                        {bytes_gb(total_naive):.4f} GB\n")

    # Tiled-naive: Q tile in SRAM, K tiles streamed, scores in registers,
    # V tiles streamed — attention matrix never hits HBM.
    # K read once (all Q rows in same tile share the loaded K tile).
    # V read once.
    k_reads_tiled = k_elements  # shared across Q heads in same group
    total_tiled = q_elements + k_reads_tiled + v_elements

    print("— HBM reads: tiled-naive (scores stay in registers / local mem) —")
    print(f"  Q       read once:            {bytes_gb(q_elements):.4f} GB")
    print(f"  K       read once:            {bytes_gb(k_reads_tiled):.4f} GB")
    print(f"  V       read once:            {bytes_gb(v_elements):.4f} GB")
    print(f"  Attn    never written to HBM")
    print(f"  TOTAL:                        {bytes_gb(total_tiled):.4f} GB")
    print(f"  Savings vs fully-naive:       {total_naive/total_tiled:.1f}×\n")

    # ------------------------------------------------------------------ #
    # 3. Hot / cold dimension analysis                                   #
    # ------------------------------------------------------------------ #
    print("— Hot vs cold dimensions —")
    print(f"  HOT (accessed repeatedly):")
    print(f"    K, V: every Q head in the same group reads the same KV head.")
    print(f"           {group_size} Q heads share 1 KV head → K/V data is")
    print(f"           read {group_size}× (once per Q-head tile).")
    print(f"  COLD (accessed once):")
    print(f"    Q:     each Q vector is used once (dot-products with all K).")
    print(f"    O:     each output row is written once.\n")
    print(f"  → Shared memory strategy: keep K/V tiles in SRAM so that")
    print(f"    multiple Q heads in the same group can reuse them.\n")

    # ------------------------------------------------------------------ #
    # 4. SRAM budget & tile sizing                                       #
    # ------------------------------------------------------------------ #
    sram_bytes = 48 * 1024  # 48 KB default shared memory per SM
    q_tile_bytes  = Br * D * 4
    k_tile_bytes  = Bc * D * 4
    v_tile_bytes  = Bc * D * 4
    total_sram = q_tile_bytes + k_tile_bytes  # K and V share the same slot

    print(f"— SRAM budget (Br={Br}, Bc={Bc}, D={D}) —")
    print(f"  Q tile  [{Br}×{D}]:  {q_tile_bytes/1024:.1f} KB")
    print(f"  K tile  [{Bc}×{D}]:  {k_tile_bytes/1024:.1f} KB")
    print(f"  V tile  [{Bc}×{D}]:  {v_tile_bytes/1024:.1f} KB  (reuses K slot)")
    print(f"  Needed simultaneously: Q + K = {total_sram/1024:.1f} KB  "
          f"({'OK' if total_sram <= sram_bytes else 'EXCEEDS'} for {sram_bytes//1024} KB budget)\n")

    # ------------------------------------------------------------------ #
    # 5. Tiling strategy diagram (text)                                  #
    # ------------------------------------------------------------------ #
    print("— Tiling strategy —")
    print(f"""
  For the QK^T kernel (Step 4):
    Grid:  ({num_q_tiles}, {num_k_tiles}, B*H_q) = ({num_q_tiles}, {num_k_tiles}, {B*H_q})
    Block: ({Br}, {Bc}) = ({Br}, {Bc})  → {Br*Bc} threads

    Each thread block computes one [{Br}×{Bc}] tile of the S×S score matrix.
    Shared memory holds Q_tile[{Br}][{D}] and K_tile[{Bc}][{D}].
    Each thread computes one dot product of length {D}.

  For the fused attention kernel (Step 5):
    Grid:  ({num_q_tiles}, H_q, B) = ({num_q_tiles}, {H_q}, {B})
    Block: ({Br},)  → {Br} threads (1 thread = 1 output row)

    Each thread block processes {Br} query rows through FULL attention:
      1. Load Q tile [{Br}×{D}] into shared memory (once)
      2. Outer loop: stream K tiles [{Bc}×{D}] through shared memory
         → each thread accumulates {S} scores in local memory
      3. Row-wise softmax (per-thread, independent)
      4. Inner loop: stream V tiles [{Bc}×{D}] through shared memory
         → each thread accumulates output [{D}] in registers
      5. Write output [{Br}×{D}] to HBM
""")

    # ------------------------------------------------------------------ #
    # 6. Thread block → warp → thread mapping                           #
    # ------------------------------------------------------------------ #
    print("— Thread-block / warp / thread mapping —")
    print(f"""
  QK^T kernel (Step 4):
    Block ({Br}, {Bc}) = ({Br}, {Bc}) → {Br*Bc} threads → {Br*Bc//32} warps
    threadIdx.x  = key  position within tile  (0..{Bc-1})
    threadIdx.y  = query position within tile  (0..{Br-1})
    Warps are formed row-by-row: warp 0 = threads (0,0)-(31,0), etc.
    → Consecutive threads in a warp differ in threadIdx.x (key dim).
    → When loading K, consecutive threads load consecutive D-elements
      of the SAME key vector → coalesced.

  Fused kernel (Step 5):
    Block ({Br},) → {Br} threads → {Br//32} warp(s)
    threadIdx.x = query row within tile (0..{Br-1})
    Each thread independently processes its entire score row.
    K/V shared-memory loads: thread t loads element t of each
    {D}-dim vector → coalesced when consecutive threads load
    consecutive addresses.
""")


if __name__ == "__main__":
    analyze()
    print("\n" + "=" * 72)
    print("Alternate configs:")
    print("=" * 72)
    for s in [512, 1024, 4096]:
        print(f"\n--- S={s} ---")
        analyze(B=4, H_q=32, H_kv=8, S=s, D=64)

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

// ============================================================
//  Tile sizes — tunable in Step 6
// ============================================================
#define TILE_QK 32          // tile for QK^T kernel (both Br and Bc)
#define Br_FUSED 32         // query-tile rows for fused kernel
#define Bc_FUSED 32         // key/value-tile cols for fused kernel
#define MAX_D 128           // maximum head dimension
#define MAX_SEQ 8192        // maximum sequence length (for local score buffer)

// ============================================================
//  Step 4  —  QK^T matmul kernel (shared-memory tiled)
//
//  Computes  scores[b, h_q, i, j] = Q[b,h_q,i,:] · K[b,kv_h,j,:] / √D
//
//  Grid : (ceil(S/TILE), ceil(S/TILE), B * H_q)
//  Block: (TILE, TILE)
//  Shared: Q_tile[TILE][D], K_tile[TILE][D]
// ============================================================
__global__ void gqa_qk_kernel(
    const float* __restrict__ Q,   // [B, H_q,  S, D]
    const float* __restrict__ K,   // [B, H_kv, S, D]
    float*       __restrict__ scores, // [B, H_q, S, S]
    int B, int H_q, int H_kv, int S, int D)
{
    const int TILE = TILE_QK;
    const int group_size = H_q / H_kv;

    int row = blockIdx.x * TILE + threadIdx.y;   // query position
    int col = blockIdx.y * TILE + threadIdx.x;   // key   position
    int bh  = blockIdx.z;
    int b   = bh / H_q;
    int h_q = bh % H_q;
    int kv_head = h_q / group_size;

    extern __shared__ float smem[];              // dynamic shared memory
    float* Q_tile = smem;                        // [TILE][D]
    float* K_tile = smem + TILE * D;             // [TILE][D]

    int tid        = threadIdx.y * TILE + threadIdx.x;  // 0 .. TILE*TILE-1
    int block_size = TILE * TILE;
    int tile_elems = TILE * D;

    // --- cooperative load of Q tile ---
    for (int i = tid; i < tile_elems; i += block_size) {
        int r = i / D;
        int d = i % D;
        int global_row = blockIdx.x * TILE + r;
        if (global_row < S)
            Q_tile[r * D + d] = Q[((b * H_q + h_q) * S + global_row) * D + d];
        else
            Q_tile[r * D + d] = 0.0f;
    }

    // --- cooperative load of K tile ---
    for (int i = tid; i < tile_elems; i += block_size) {
        int r = i / D;
        int d = i % D;
        int global_col = blockIdx.y * TILE + r;
        if (global_col < S)
            K_tile[r * D + d] = K[((b * H_kv + kv_head) * S + global_col) * D + d];
        else
            K_tile[r * D + d] = 0.0f;
    }

    __syncthreads();

    // --- dot product ---
    float acc = 0.0f;
    for (int d = 0; d < D; d++)
        acc += Q_tile[threadIdx.y * D + d] * K_tile[threadIdx.x * D + d];

    acc /= sqrtf((float)D);

    if (row < S && col < S)
        scores[((b * H_q + h_q) * S + row) * S + col] = acc;
}

// ============================================================
//  Step 5  —  Fused GQA forward kernel
//
//  QK^T → causal mask → softmax → ×V   (no attention matrix in HBM)
//
//  Grid : (ceil(S/Br), H_q, B)
//  Block: (Br,)        — one thread per query row in the tile
//
//  Each thread:
//    1. Loads its Q row into registers
//    2. Streams K tiles through shared memory → accumulates scores[]
//    3. Applies causal mask + row-wise softmax in registers
//    4. Streams V tiles through shared memory → accumulates output[]
// ============================================================
__global__ void gqa_forward_kernel(
    const float* __restrict__ Q,   // [B, H_q,  S, D]
    const float* __restrict__ K,   // [B, H_kv, S, D]
    const float* __restrict__ V,   // [B, H_kv, S, D]
    float*       __restrict__ O,   // [B, H_q,  S, D]
    int B, int H_q, int H_kv, int S, int D,
    int causal)
{
    const int Br = Br_FUSED;
    const int Bc = Bc_FUSED;
    const int group_size = H_q / H_kv;

    int q_tile_idx = blockIdx.x;
    int h_q        = blockIdx.y;
    int b          = blockIdx.z;
    int kv_head    = h_q / group_size;

    int q_row = q_tile_idx * Br + threadIdx.x;   // global query position
    int q_local = threadIdx.x;

    extern __shared__ float smem[];
    float* KV_tile = smem;                        // [Bc][D]

    // ---- 1. load own Q row into registers ----
    float q_reg[MAX_D];
    if (q_row < S) {
        int q_base = ((b * H_q + h_q) * S + q_row) * D;
        for (int d = 0; d < D; d++)
            q_reg[d] = Q[q_base + d];
    }

    // ---- 2. compute all S dot-product scores ----
    // Scores live in thread-local memory (may spill to L1/L2).
    float scores[MAX_SEQ];

    int num_k_tiles = (S + Bc - 1) / Bc;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int k_start = kt * Bc;

        // cooperative load of K tile [Bc][D]
        int tile_elems = Bc * D;
        for (int i = q_local; i < tile_elems; i += Br) {
            int r = i / D;
            int d = i % D;
            int global_k = k_start + r;
            if (global_k < S)
                KV_tile[r * D + d] = K[((b * H_kv + kv_head) * S + global_k) * D + d];
            else
                KV_tile[r * D + d] = 0.0f;
        }
        __syncthreads();

        // each thread computes Bc dot products
        if (q_row < S) {
            float inv_scale = 1.0f / sqrtf((float)D);
            for (int j = 0; j < Bc; j++) {
                int global_k = k_start + j;
                if (global_k >= S) {
                    scores[global_k] = -FLT_MAX;
                    continue;
                }
                float dot = 0.0f;
                for (int d = 0; d < D; d++)
                    dot += q_reg[d] * KV_tile[j * D + d];
                float s = dot * inv_scale;

                // causal mask: future positions → -inf
                if (causal && global_k > q_row)
                    s = -FLT_MAX;

                scores[global_k] = s;
            }
        }
        __syncthreads();
    }

    // ---- 3. row-wise softmax (each thread handles its own row) ----
    float row_max = -FLT_MAX;
    if (q_row < S) {
        for (int j = 0; j < S; j++)
            if (scores[j] > row_max) row_max = scores[j];

        float row_sum = 0.0f;
        for (int j = 0; j < S; j++) {
            scores[j] = expf(scores[j] - row_max);
            row_sum += scores[j];
        }
        float inv_sum = 1.0f / row_sum;
        for (int j = 0; j < S; j++)
            scores[j] *= inv_sum;
    }

    // ---- 4. weighted sum over V  (stream V tiles through shared mem) ----
    float out_reg[MAX_D];
    for (int d = 0; d < D; d++)
        out_reg[d] = 0.0f;

    int num_v_tiles = (S + Bc - 1) / Bc;

    for (int vt = 0; vt < num_v_tiles; vt++) {
        int v_start = vt * Bc;

        // cooperative load of V tile [Bc][D]
        int tile_elems = Bc * D;
        for (int i = q_local; i < tile_elems; i += Br) {
            int r = i / D;
            int d = i % D;
            int global_v = v_start + r;
            if (global_v < S)
                KV_tile[r * D + d] = V[((b * H_kv + kv_head) * S + global_v) * D + d];
            else
                KV_tile[r * D + d] = 0.0f;
        }
        __syncthreads();

        // accumulate attn_weight * V
        if (q_row < S) {
            for (int j = 0; j < Bc; j++) {
                int global_v = v_start + j;
                if (global_v >= S) break;
                float w = scores[global_v];
                for (int d = 0; d < D; d++)
                    out_reg[d] += w * KV_tile[j * D + d];
            }
        }
        __syncthreads();
    }

    // ---- 5. write output ----
    if (q_row < S) {
        int o_base = ((b * H_q + h_q) * S + q_row) * D;
        for (int d = 0; d < D; d++)
            O[o_base + d] = out_reg[d];
    }
}

// ============================================================
//  C++ launcher functions (called from PyBind)
// ============================================================

torch::Tensor gqa_qk_forward(torch::Tensor Q, torch::Tensor K) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(Q.dtype() == torch::kFloat32, "float32 required");

    int B    = Q.size(0);
    int H_q  = Q.size(1);
    int S    = Q.size(2);
    int D    = Q.size(3);
    int H_kv = K.size(1);

    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");

    auto scores = torch::empty({B, H_q, S, S}, Q.options());

    const int TILE = TILE_QK;
    dim3 block(TILE, TILE);
    dim3 grid((S + TILE - 1) / TILE,
              (S + TILE - 1) / TILE,
              B * H_q);

    int smem_bytes = 2 * TILE * D * sizeof(float);

    gqa_qk_kernel<<<grid, block, smem_bytes>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(),
        scores.data_ptr<float>(),
        B, H_q, H_kv, S, D);

    return scores;
}


torch::Tensor gqa_naive_forward(
        torch::Tensor Q, torch::Tensor K, torch::Tensor V,
        bool causal) {

    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(),
                "Tensors must be on CUDA");
    TORCH_CHECK(Q.dtype() == torch::kFloat32, "float32 required");

    int B    = Q.size(0);
    int H_q  = Q.size(1);
    int S    = Q.size(2);
    int D    = Q.size(3);
    int H_kv = K.size(1);

    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    TORCH_CHECK(S <= MAX_SEQ, "Sequence length exceeds MAX_SEQ");
    TORCH_CHECK(D <= MAX_D,   "Head dimension exceeds MAX_D");

    auto O = torch::empty({B, H_q, S, D}, Q.options());

    const int Br = Br_FUSED;
    const int Bc = Bc_FUSED;
    dim3 block(Br);
    dim3 grid((S + Br - 1) / Br, H_q, B);

    int smem_bytes = Bc * D * sizeof(float);   // KV_tile

    gqa_forward_kernel<<<grid, block, smem_bytes>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        O.data_ptr<float>(),
        B, H_q, H_kv, S, D, causal ? 1 : 0);

    return O;
}

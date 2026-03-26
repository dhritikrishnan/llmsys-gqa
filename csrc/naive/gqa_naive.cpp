#include <torch/extension.h>

// Forward declarations (implemented in gqa_naive.cu)
torch::Tensor gqa_qk_forward(torch::Tensor Q, torch::Tensor K);
torch::Tensor gqa_naive_forward(torch::Tensor Q, torch::Tensor K,
                                torch::Tensor V, bool causal);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gqa_qk_forward",    &gqa_qk_forward,
          "Step 4: QK^T with shared-memory tiling (CUDA)");
    m.def("gqa_naive_forward",  &gqa_naive_forward,
          "Step 5: Fused GQA forward — QK^T + softmax + V (CUDA)");
}

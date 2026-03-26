"""
Tests for the naive CUDA GQA kernels (Steps 4–6).

Run:  pytest tests/test_naive_cuda.py -v
"""
import math
import pytest
import torch
import torch.nn.functional as F

from ops.naive_attention import gqa_qk, gqa_naive


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


def _skip_no_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


# ---------------------------------------------------------------
#  Step 4 — QK^T kernel tests
# ---------------------------------------------------------------

class TestQKKernel:
    """Correctness tests for the QK^T shared-memory tiled kernel."""

    def _reference_qk(self, Q, K):
        """PyTorch reference: Q @ K^T / sqrt(D) with GQA head mapping."""
        B, H_q, S, D = Q.shape
        H_kv = K.shape[1]
        group_size = H_q // H_kv
        K_exp = K.repeat_interleave(group_size, dim=1)  # [B, H_q, S, D]
        scores = torch.einsum("bhid,bhjd->bhij", Q, K_exp) / math.sqrt(D)
        return scores

    def test_qk_basic(self):
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 2, 8, 2, 128, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")

        scores_cuda = gqa_qk(Q, K)
        scores_ref  = self._reference_qk(Q, K)

        assert scores_cuda.shape == (B, H_q, S, S)
        assert torch.allclose(scores_cuda, scores_ref, atol=1e-4), \
            f"Max diff: {(scores_cuda - scores_ref).abs().max().item()}"

    def test_qk_mqa(self):
        """Single KV head (MQA case)."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 16, 1, 64, 32
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")

        scores_cuda = gqa_qk(Q, K)
        scores_ref  = self._reference_qk(Q, K)
        assert torch.allclose(scores_cuda, scores_ref, atol=1e-4), \
            f"Max diff: {(scores_cuda - scores_ref).abs().max().item()}"

    def test_qk_mha(self):
        """H_q == H_kv (standard MHA)."""
        _skip_no_cuda()
        B, H_q, S, D = 2, 8, 64, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_q, S, D, device="cuda")

        scores_cuda = gqa_qk(Q, K)
        scores_ref  = self._reference_qk(Q, K)
        assert torch.allclose(scores_cuda, scores_ref, atol=1e-4), \
            f"Max diff: {(scores_cuda - scores_ref).abs().max().item()}"

    def test_qk_non_power_of_2_seqlen(self):
        """Sequence length that doesn't divide evenly by tile size."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 4, 2, 100, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")

        scores_cuda = gqa_qk(Q, K)
        scores_ref  = self._reference_qk(Q, K)
        assert torch.allclose(scores_cuda, scores_ref, atol=1e-4), \
            f"Max diff: {(scores_cuda - scores_ref).abs().max().item()}"


# ---------------------------------------------------------------
#  Step 5 — Fused forward kernel tests
# ---------------------------------------------------------------

class TestFusedForward:
    """Correctness tests for the full fused attention kernel."""

    def _reference_fwd(self, Q, K, V, causal=False):
        """PyTorch SDPA with expanded KV heads."""
        H_q = Q.shape[1]
        H_kv = K.shape[1]
        group_size = H_q // H_kv
        K_exp = K.repeat_interleave(group_size, dim=1)
        V_exp = V.repeat_interleave(group_size, dim=1)
        return F.scaled_dot_product_attention(Q, K_exp, V_exp, is_causal=causal)

    def test_forward_basic(self):
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 2, 8, 2, 128, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=False)
        out_ref  = self._reference_fwd(Q, K, V, causal=False)

        assert out_cuda.shape == (B, H_q, S, D)
        assert torch.allclose(out_cuda, out_ref, atol=1e-3), \
            f"Max diff: {(out_cuda - out_ref).abs().max().item()}"

    def test_forward_causal(self):
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 2, 8, 2, 128, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=True)
        out_ref  = self._reference_fwd(Q, K, V, causal=True)

        assert torch.allclose(out_cuda, out_ref, atol=1e-3), \
            f"Max diff: {(out_cuda - out_ref).abs().max().item()}"

    def test_forward_mha(self):
        """H_q == H_kv reduces to standard MHA."""
        _skip_no_cuda()
        B, H, S, D = 2, 8, 64, 32
        Q = torch.randn(B, H, S, D, device="cuda")
        K = torch.randn(B, H, S, D, device="cuda")
        V = torch.randn(B, H, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=False)
        out_ref  = self._reference_fwd(Q, K, V, causal=False)
        assert torch.allclose(out_cuda, out_ref, atol=1e-3), \
            f"Max diff: {(out_cuda - out_ref).abs().max().item()}"

    def test_forward_mqa(self):
        """H_kv == 1 reduces to MQA."""
        _skip_no_cuda()
        B, H_q, S, D = 2, 8, 64, 32
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, 1, S, D, device="cuda")
        V = torch.randn(B, 1, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=True)
        out_ref  = self._reference_fwd(Q, K, V, causal=True)
        assert torch.allclose(out_cuda, out_ref, atol=1e-3), \
            f"Max diff: {(out_cuda - out_ref).abs().max().item()}"

    def test_forward_seq_len_1(self):
        """Trivial sequence length — output should equal V."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 4, 2, 1, 16
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out = gqa_naive(Q, K, V, causal=True)
        group_size = H_q // H_kv
        V_exp = V.repeat_interleave(group_size, dim=1)
        assert torch.allclose(out, V_exp, atol=1e-5)

    def test_causal_no_future_leakage(self):
        """Position 0 must not attend to future positions."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 4, 2, 32, 16
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out1 = gqa_naive(Q, K, V, causal=True)

        V_mod = V.clone()
        V_mod[:, :, 1:, :] = torch.randn_like(V_mod[:, :, 1:, :])
        out2 = gqa_naive(Q, K, V_mod, causal=True)

        assert torch.allclose(out1[:, :, 0, :], out2[:, :, 0, :], atol=1e-6), \
            "Position 0 output changed when future V values changed — causal mask broken"

    def test_forward_non_power_of_2(self):
        """Sequence length not divisible by tile size."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 4, 2, 100, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=False)
        out_ref  = self._reference_fwd(Q, K, V, causal=False)
        assert torch.allclose(out_cuda, out_ref, atol=1e-3), \
            f"Max diff: {(out_cuda - out_ref).abs().max().item()}"


# ---------------------------------------------------------------
#  Step 6 — Tile size / coalescing sanity checks
# ---------------------------------------------------------------

class TestStep6Tuning:
    """Basic sanity checks relevant to Step 6 coalescing audit."""

    def test_output_dtype_and_device(self):
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 4, 2, 64, 32
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out = gqa_naive(Q, K, V)
        assert out.dtype == torch.float32
        assert out.is_cuda
        assert out.is_contiguous()

    def test_larger_seqlen(self):
        """Smoke test at S=2048 to confirm tile boundaries work."""
        _skip_no_cuda()
        B, H_q, H_kv, S, D = 1, 8, 2, 2048, 64
        Q = torch.randn(B, H_q, S, D, device="cuda")
        K = torch.randn(B, H_kv, S, D, device="cuda")
        V = torch.randn(B, H_kv, S, D, device="cuda")

        out_cuda = gqa_naive(Q, K, V, causal=False)
        assert out_cuda.shape == (B, H_q, S, D)
        assert not torch.isnan(out_cuda).any()
        assert not torch.isinf(out_cuda).any()

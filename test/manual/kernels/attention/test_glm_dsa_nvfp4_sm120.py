# SPDX-License-Identifier: Apache-2.0
"""Requires SM120/SM121 and flashinfer-ai/flashinfer#6280."""

import unittest

import torch

from sglang.kernels.ops.attention.flash_mla_sm120 import flashinfer_sparse_mla_forward
from sglang.kernels.ops.kvcache.dsa_quant_nvfp4 import (
    get_mla_kv_buffer_nvfp4,
    set_mla_kv_buffer_nvfp4,
)
from sglang.test.test_utils import CustomTestCase


class TestGlmDsaNvfp4Attention(CustomTestCase):
    def test_paged_decode_and_prefill(self):
        from flashinfer.mla._sparse_mla_glm_nvfp4_sm120 import (
            SparseMLAGlmNvfp4Sm120Wrapper,
        )

        torch.manual_seed(19)
        runner = SparseMLAGlmNvfp4Sm120Wrapper(device="cuda")
        cache = torch.zeros(256, 1, 416, device="cuda", dtype=torch.uint8)
        loc = torch.arange(256, device="cuda")
        scale = torch.tensor([0.006], device="cuda")
        keys = torch.randn(256, 1, 576, device="cuda", dtype=torch.bfloat16)
        set_mla_kv_buffer_nvfp4(cache, loc, keys[..., :512], keys[..., 512:], scale)
        decoded = get_mla_kv_buffer_nvfp4(cache, loc, scale, torch.float32)[:, 0]

        # The wrapper selects the prefill kernel above 512 queries.
        for n in (3, 513):
            with self.subTest(tokens=n):
                q = torch.randn(n, 8, 576, device="cuda", dtype=torch.bfloat16)
                indices = torch.randint(256, (n, 128), device="cuda", dtype=torch.int32)
                lengths = torch.full((n,), 128, device="cuda", dtype=torch.int32)
                lengths[0] = 0
                lengths[1] = 93
                indices[:, ::13] = -1
                kv = decoded[indices.clamp_min(0).long()]
                logits = q.float() @ kv.transpose(1, 2) * (576**-0.5)
                mask = (indices < 0) | (
                    torch.arange(128, device="cuda") >= lengths[:, None]
                )
                weights = (
                    logits.masked_fill(mask[:, None], -torch.inf)
                    .softmax(-1)
                    .nan_to_num()
                )
                expected = weights @ kv[..., :512]

                def run():
                    return flashinfer_sparse_mla_forward(
                        q,
                        cache,
                        indices,
                        lengths,
                        None,
                        page_size=64,
                        kv_cache_dim=416,
                        kv_lora_rank=512,
                        qk_nope_head_dim=192,
                        qk_rope_head_dim=64,
                        sm_scale=576**-0.5,
                        skip_softmax_threshold_scale_factor=None,
                        nvfp4_runner=runner,
                        kv_global_scale=scale,
                    )

                eager = run()
                torch.testing.assert_close(
                    eager.float(), expected, atol=0.05, rtol=0.05
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = run()
                graph.replay()
                self.assertTrue(torch.equal(captured, eager))


if __name__ == "__main__":
    unittest.main()

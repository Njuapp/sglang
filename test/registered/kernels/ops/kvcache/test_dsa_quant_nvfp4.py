# SPDX-License-Identifier: Apache-2.0
"""GLM sparse MLA mixed NVFP4/BF16 row contract."""

import unittest

import torch

from sglang.kernels.ops.kvcache.dsa_quant_nvfp4 import (
    get_mla_kv_buffer_nvfp4,
    set_mla_kv_buffer_nvfp4,
)
from sglang.srt.layers.quantization.kvfp4_tensor import E2M1_BOUNDS, E2M1_VALUES
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _reference(latent, rope, g):
    """Return packed bytes and the exact FP32 values represented by those bytes."""
    bound = 6 * 448 * g
    x = torch.nan_to_num(latent.float()).clamp(-bound, bound).reshape(-1, 32, 16)
    lut = x.new_tensor(E2M1_VALUES)
    allowed = (
        torch.tensor(
            list(range(1, 7)) + [8 * e + m for e in range(1, 16) for m in (0, 2, 4)],
            device=x.device,
            dtype=torch.uint8,
        )
        .view(torch.float8_e4m3fn)
        .float()
    )
    center = torch.searchsorted(allowed, x.abs().amax(-1) / (6 * g))
    best = torch.full_like(center, torch.inf, dtype=torch.float32)
    codes = torch.zeros_like(x, dtype=torch.uint8)
    scales = torch.zeros_like(best)
    for offset in (None, -2, -1, 0, 1, 2):
        sf = (
            torch.zeros_like(best)
            if offset is None
            else allowed[(center + offset).clamp(0, 50)]
        )
        denom = sf.unsqueeze(-1) * g
        code = torch.signbit(x).byte() << 3
        for i, midpoint in enumerate(E2M1_BOUNDS):
            threshold = denom * midpoint
            code += (x.abs() >= threshold if i % 2 else x.abs() > threshold).byte()
        code = torch.where(denom > 0, code, 0)
        error = (lut[code.long()] * sf.unsqueeze(-1) * g - x).square()
        for width in (8, 4, 2, 1):
            error = error.reshape(-1, 32, width, 2).sum(-1)
        better = error.squeeze(-1) < best
        best = torch.minimum(best, error.squeeze(-1))
        scales = torch.where(better, sf, scales)
        codes = torch.where(better.unsqueeze(-1), code, codes)
    packed = (codes[..., ::2] | (codes[..., 1::2] << 4)).flatten(1)
    rope = torch.nan_to_num(rope.bfloat16()).reshape(-1, 64)
    rows = torch.cat(
        (
            packed,
            scales.to(torch.float8_e4m3fn).view(torch.uint8),
            rope.view(torch.uint8),
        ),
        dim=1,
    )
    decoded = (lut[codes.long()] * scales.unsqueeze(-1) * g).flatten(1)
    return rows, torch.cat((decoded, rope.float()), dim=1)


class TestDsaNvfp4Cache(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_scatter_gather_and_replay(self):
        for n in (1, 24, 64, 65, 256, 2048):
            with self.subTest(n=n):
                torch.manual_seed(n)
                keys = torch.randn(n, 1, 576, dtype=torch.bfloat16, device="cuda")
                latent, rope = keys.split((512, 64), dim=-1)
                latent[0, 0, :16] = 0
                latent[0, 0, 16:20] = keys.new_tensor(
                    [torch.nan, torch.inf, -torch.inf, -0.0]
                )
                loc = torch.arange(n, dtype=torch.int32, device="cuda") + 2
                if n > 1:
                    loc[-2:] = loc.new_tensor([-1, n + 4])
                scale = torch.tensor([0.006], device="cuda")
                cache = torch.full(
                    (n + 4, 1, 416), 0x5A, dtype=torch.uint8, device="cuda"
                )
                expected = cache.clone()
                rows, values = _reference(latent, rope, scale)
                valid = (loc >= 0) & (loc < cache.size(0))
                expected[loc[valid], 0] = rows[valid]
                values[~valid] = 0
                set_mla_kv_buffer_nvfp4(cache, loc, latent, rope, scale)
                self.assertTrue(torch.equal(cache, expected))
                out = get_mla_kv_buffer_nvfp4(cache, loc, scale, torch.float32)
                self.assertTrue(torch.equal(out[:, 0], values))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    set_mla_kv_buffer_nvfp4(cache, loc, latent, rope, scale)
                cache.fill_(0x5A)
                graph.replay()
                self.assertTrue(torch.equal(cache, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_pool_routes_both_writers_and_preserves_scales(self):
        from types import SimpleNamespace

        from sglang.srt.mem_cache.nvfp4_dsa_pool import (
            NVFP4DSATokenToKVPool,
            load_dsa_k_scales,
        )
        from sglang.srt.runtime_context import get_context

        layer = SimpleNamespace(layer_id=2, k_scale_float=0.003)
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn_mqa=layer))]
        )
        scales = load_dsa_k_scales(model, start_layer=2, layer_num=2, device="cuda")
        torch.testing.assert_close(scales, torch.tensor([0.003, 1.0], device="cuda"))
        with get_context().override_server_args(page_size=64):
            pool = NVFP4DSATokenToKVPool(
                size=64,
                page_size=64,
                dtype=torch.float4_e2m1fn_x2,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=2,
                device="cuda",
                index_head_dim=128,
                enable_memory_saver=False,
                kv_cache_dim=416,
                start_layer=2,
                end_layer=4,
                global_scales=scales,
            )
            keys = torch.randn(2, 1, 576, dtype=torch.bfloat16, device="cuda")
            loc = torch.tensor([5, 66], device="cuda")
            self.assertEqual(pool.get_kv_size_bytes(), 2 * 128 * (416 + 132) + 8)
            for dest in (2, 3):
                expected, decoded = _reference(
                    keys[..., :512], keys[..., 512:], scales[dest - 2]
                )
                pool.set_kv_buffer(layer, loc, keys, keys, layer_id_override=dest)
                self.assertTrue(
                    torch.equal(pool.get_key_buffer(dest)[loc, 0], expected)
                )
                pool.get_key_buffer(dest).zero_()
                pool.set_mla_kv_buffer(
                    layer, loc, keys[..., :512], keys[..., 512:], layer_id_override=dest
                )
                self.assertTrue(
                    torch.equal(pool.get_key_buffer(dest)[loc, 0], expected)
                )
                actual = pool.get_mla_kv_buffer(
                    layer, loc, torch.float32, layer_id_override=dest
                )
                self.assertTrue(torch.equal(torch.cat(actual, dim=-1)[:, 0], decoded))
            pool._create_buffers()
            self.assertEqual(
                pool.get_kv_scale_buffer(2)[0].data_ptr(), scales.data_ptr()
            )
            self.assertAlmostEqual(pool.get_kv_scale_buffer(2)[0].item(), 0.003)
            layer.k_scale_float = 0
            with self.assertRaises(ValueError):
                load_dsa_k_scales(model, start_layer=2, layer_num=2, device="cuda")


if __name__ == "__main__":
    unittest.main()

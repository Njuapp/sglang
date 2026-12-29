# SPDX-License-Identifier: Apache-2.0
"""Local DSA pool with NVFP4 latents and unquantized RoPE."""

import math

import torch

from sglang.kernels.ops.kvcache.dsa_quant_nvfp4 import (
    NVFP4_DSA_ROW_BYTES,
    get_mla_kv_buffer_nvfp4,
    set_mla_kv_buffer_nvfp4,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, unwrap_write_loc


def load_dsa_k_scales(
    model, *, start_layer: int, layer_num: int, device: str
) -> torch.Tensor:
    from sglang.srt.model_executor.model_runner_components.layer_setup import (
        compute_attention_and_moe_layers,
    )
    from sglang.srt.model_loader.utils import resolve_language_model

    language_model = (
        model if hasattr(model, "layers") else resolve_language_model(model)
    )
    if hasattr(language_model, "layers"):
        layers = compute_attention_and_moe_layers(language_model).attention_layers
    else:
        # GLM NextN owns a single decoder block.
        layers = [language_model.decoder.self_attn.attn_mqa]
    scales = [1.0] * layer_num
    for attn in layers:
        if attn is None or not start_layer <= attn.layer_id < start_layer + layer_num:
            continue
        value = attn.k_scale_float if attn.k_scale_float is not None else attn.k_scale
        if value is not None:
            scale = float(value)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(
                    f"Invalid NVFP4 K scale {scale} for layer {attn.layer_id}"
                )
            scales[attn.layer_id - start_layer] = scale
    return torch.tensor(scales, dtype=torch.float32, device=device)


class NVFP4DSATokenToKVPool(DSATokenToKVPool):
    def __init__(self, *args, global_scales: torch.Tensor, **kwargs):
        # Captured graphs keep these addresses across cache buffer recreation.
        self.global_scales = global_scales
        super().__init__(*args, **kwargs)

    def _create_buffers(self):
        self.store_dtype = torch.uint8
        self.kv_cache_dim = NVFP4_DSA_ROW_BYTES
        super()._create_buffers()

    def get_kv_size_bytes(self):
        return super().get_kv_size_bytes() + self.global_scales.nbytes

    def get_key_buffer(self, layer_id: int):
        return self._read_buffer(layer_id)

    get_value_buffer = get_key_buffer

    def get_kv_scale_buffer(self, layer_id: int):
        i = layer_id - self.start_layer
        scale = self.global_scales[i : i + 1]
        return scale, scale

    def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, layer_id_override=None):
        self.set_mla_kv_buffer(
            layer,
            loc_info,
            cache_k[..., : self.kv_lora_rank],
            cache_k[..., self.kv_lora_rank :],
            layer_id_override=layer_id_override,
        )

    def set_mla_kv_buffer(
        self, layer, loc_info, cache_k_nope, cache_k_rope, layer_id_override=None
    ):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_physical_write_loc(loc_info, "set_mla_kv_buffer (NVFP4)")
        self.detect_mla_write_oob(loc, "set_mla_kv_buffer (NVFP4)")
        scale, _ = self.get_kv_scale_buffer(layer_id)
        set_mla_kv_buffer_nvfp4(
            self.kv_buffer[layer_id - self.start_layer],
            loc,
            cache_k_nope,
            cache_k_rope,
            scale,
        )

    def get_mla_kv_buffer(self, layer, loc, dst_dtype=None, layer_id_override=None):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        scale, _ = self.get_kv_scale_buffer(layer_id)
        decoded = get_mla_kv_buffer_nvfp4(
            self.get_key_buffer(layer_id),
            loc,
            scale,
            dst_dtype or torch.bfloat16,
        )
        return decoded.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)

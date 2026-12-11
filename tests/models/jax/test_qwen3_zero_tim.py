# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for native ZERO_TIM=1 routing and Batched RPA canonical kernel."""

from __future__ import annotations

import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from transformers import Qwen3Config, Qwen3MoeConfig

from tpu_inference import envs
from tpu_inference.kernels.experimental.batched_rpa_zero_tim import (
    canonical as batched_rpa_canonical,
)


def test_envs_zero_tim_defaults_and_overrides():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ZERO_TIM", None)
        os.environ.pop("ZERO_TIM_VIRTUAL_TP_SHARDS", None)
        assert envs.ZERO_TIM is False
        assert envs.ZERO_TIM_VIRTUAL_TP_SHARDS is None

    with mock.patch.dict(
        os.environ,
        {"ZERO_TIM": "1", "ZERO_TIM_VIRTUAL_TP_SHARDS": "4"},
        clear=False,
    ):
        assert envs.ZERO_TIM is True
        assert envs.ZERO_TIM_VIRTUAL_TP_SHARDS == 4


def test_batched_rpa_canonical_decode_matches_prefill():
    """Prefill-in-one-shot equals token-by-token decode bit-for-bit."""
    rng = np.random.default_rng(0)
    seq_len = 24
    qh, kh, head_dim = 4, 2, 128
    page_size = 16
    num_pages = 8
    sm_scale = head_dim**-0.5

    q = jnp.asarray(rng.standard_normal((seq_len, qh, head_dim)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((seq_len, kh, head_dim)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((seq_len, kh, head_dim)), jnp.bfloat16)
    kv_init = jnp.zeros((num_pages, page_size, kh, 2, head_dim), jnp.bfloat16)
    page_indices = jnp.asarray([0, 1], dtype=jnp.int32)

    out_prefill, _ = batched_rpa_canonical.canonical_batched_rpa_local(
        q,
        k,
        v,
        kv_init,
        kv_lens=jnp.asarray([seq_len], jnp.int32),
        page_indices=page_indices,
        cu_q_lens=jnp.asarray([0, seq_len], jnp.int32),
        distribution=jnp.asarray([0, 1, 1], jnp.int32),
        sm_scale=sm_scale,
    )

    kv_cur = kv_init
    outs = []
    for t in range(seq_len):
        out_t, kv_cur = batched_rpa_canonical.canonical_batched_rpa_local(
            q[t : t + 1],
            k[t : t + 1],
            v[t : t + 1],
            kv_cur,
            kv_lens=jnp.asarray([t + 1], jnp.int32),
            page_indices=page_indices,
            cu_q_lens=jnp.asarray([0, 1], jnp.int32),
            distribution=jnp.asarray([1, 1, 1], jnp.int32),
            sm_scale=sm_scale,
        )
        outs.append(out_t)
    out_decode = jnp.concatenate(outs, axis=0)
    np.testing.assert_array_equal(
        np.asarray(out_prefill.view(jnp.uint16)),
        np.asarray(out_decode.view(jnp.uint16)),
    )


def test_model_loader_zero_tim_routing():
    pytest.importorskip("tunix.experimental.zero_tim_kernel")
    from tpu_inference.models.common import model_loader
    from tpu_inference.models.jax.qwen3_moe_zero_tim import (
        Qwen3MoeZeroTIMForCausalLM,
    )
    from tpu_inference.models.jax.qwen3_zero_tim import Qwen3ZeroTIMForCausalLM

    dense_cfg = Qwen3Config(architectures=["Qwen3ForCausalLM"])
    moe_cfg = Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"])

    with mock.patch.dict(os.environ, {"ZERO_TIM": "1"}, clear=False):
        assert model_loader._get_model_architecture(dense_cfg) is Qwen3ZeroTIMForCausalLM
        assert model_loader._get_model_architecture(moe_cfg) is Qwen3MoeZeroTIMForCausalLM

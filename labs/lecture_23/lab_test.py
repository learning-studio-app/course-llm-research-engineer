"""Contracts for Lecture 23 or, with LAB_STARTER=1, learner code.

The four core classes (`MoeTest`, `MlaTest`, `LongContextTest`,
`MultimodalTest`) cover the in-class functions. The `*StretchTest` classes
cover the after-class functions.
"""

import importlib
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


class MoeTest(unittest.TestCase):

  def test_switch_aux_loss_uniform_and_reading_counterexample(self):
    uniform = jnp.full((4, 4), 0.25, dtype=jnp.float32)
    idx = jnp.array([[0], [1], [2], [3]], dtype=jnp.int32)
    self.assertAlmostEqual(
        0.01, float(lab.switch_aux_loss(uniform, idx, alpha=0.01)), places=6
    )

    # Reading example: 2 experts, f=(0.75, 0.25), P=(0.385, 0.615) -> 0.885 * a.
    probs = jnp.array(
        [[0.51, 0.49], [0.51, 0.49], [0.51, 0.49], [0.01, 0.99]],
        dtype=jnp.float32,
    )
    top1 = jnp.argmax(probs, axis=-1, keepdims=True)
    self.assertAlmostEqual(
        0.885 * 0.02,
        float(lab.switch_aux_loss(probs, top1, alpha=0.02)),
        places=6,
    )

  def test_update_routing_bias_and_param_summary(self):
    bias = jnp.zeros((2,), dtype=jnp.float32)
    updated = lab.update_routing_bias(bias, jnp.array([3.0, 1.0]), gamma=0.005)
    np.testing.assert_allclose(updated, [-0.005, 0.005], atol=1e-7)
    self.assertEqual((384, 192, 2.0), lab.moe_param_and_flop_summary(4, 8, 4, 2))
    self.assertEqual(
        (384 + 3 * 4 * 6, 192 + 3 * 4 * 6, 2.0),
        lab.moe_param_and_flop_summary(4, 8, 4, 2, n_shared=1, d_ff_shared=6),
    )

  def test_moe_forward_single_expert_and_bias_gradient_zero(self):
    keys = jax.random.split(jax.random.key(0), 5)
    x = jax.random.normal(keys[0], (5, 4))
    w_router = jax.random.normal(keys[1], (4, 3))
    w_gate = jax.random.normal(keys[2], (3, 4, 6)) * 0.3
    w_up = jax.random.normal(keys[3], (3, 4, 6)) * 0.3
    w_down = jax.random.normal(keys[4], (3, 6, 4)) * 0.3
    params = {
        'w_router': w_router,
        'w_gate': w_gate,
        'w_up': w_up,
        'w_down': w_down,
    }
    # Force expert 1 via strong bias, k=1 -> exact expert 1 output.
    bias = jnp.array([-100.0, 100.0, -100.0], dtype=jnp.float32)
    y, aux = lab.moe_forward(x, params, k=1, bias=bias)
    expected = (
        jax.nn.silu(x @ w_gate[1]) * (x @ w_up[1])
    ) @ w_down[1]
    np.testing.assert_allclose(y, expected, atol=1e-5)
    np.testing.assert_allclose(aux['counts'], [0.0, 5.0, 0.0])
    self.assertEqual(0.0, float(aux['aux_loss']))

    # Gradient through bias is strictly zero (affects selection only).
    g_bias = jax.grad(lambda b: jnp.sum(lab.moe_forward(x, params, k=2, bias=b)[0]))(
        jnp.array([0.0, 1.0, -1.0], dtype=jnp.float32)
    )
    np.testing.assert_allclose(g_bias, 0.0, atol=1e-7)

    # Normalized k=1 has zero router gradient on y; shared experts add directly.
    g_router_k1 = jax.grad(
        lambda wr: jnp.sum(lab.moe_forward(x, {**params, 'w_router': wr}, k=1)[0])
    )(w_router)
    np.testing.assert_allclose(g_router_k1, 0.0, atol=1e-7)

    shared = {
        'w_gate': w_gate[:1],
        'w_up': w_up[:1],
        'w_down': w_down[:1],
    }
    y_with_shared, _ = lab.moe_forward(
        x, {**params, 'shared': shared}, k=1, bias=bias
    )
    shared_out = (jax.nn.silu(x @ w_gate[0]) * (x @ w_up[0])) @ w_down[0]
    np.testing.assert_allclose(y_with_shared, expected + shared_out, atol=1e-5)

    # Softmax mode (bias=None) yields positive aux_loss and counts summing to T*k.
    y_sm, aux_sm = lab.moe_forward(x, params, k=2, bias=None, aux_alpha=0.01)
    self.assertEqual(x.shape, y_sm.shape)
    self.assertAlmostEqual(10.0, float(jnp.sum(aux_sm['counts'])))
    self.assertGreater(float(aux_sm['aux_loss']), 0.0)


class MoeStretchTest(unittest.TestCase):

  def test_capacity_factor_dispatch_drops_overflow(self):
    top_idx = jnp.array([[0], [0], [0], [1]], dtype=jnp.int32)
    mask, dropped, cap = lab.capacity_factor_dispatch(
        top_idx, n_experts=2, capacity_factor=1.0
    )
    self.assertEqual(2, cap)
    self.assertEqual(1, dropped)
    np.testing.assert_array_equal(
        np.array([[True], [True], [False], [True]]), mask
    )


class MlaTest(unittest.TestCase):

  def test_kv_bytes_and_compression_ratios(self):
    self.assertEqual(1152, lab.mla_kv_bytes_per_token_layer(512, 64, 2))
    cmp = lab.compare_kv_compression(n_h=128, n_kv=8, d_h=128, d_c=512, d_r=64)
    self.assertEqual(65536, cmp['mha_bytes'])
    self.assertEqual(4096, cmp['gqa_bytes'])
    self.assertEqual(1152, cmp['mla_bytes'])
    self.assertAlmostEqual(65536 / 1152, cmp['vs_mha'])
    self.assertAlmostEqual(4096 / 1152, cmp['vs_gqa'])

  def test_absorbed_decode_matches_unabsorbed_prefill_and_empty_prefix(self):
    params = lab.init_mla_params(
        jax.random.key(1), d_model=16, n_heads=4, d_c=6, d_h_c=4, d_h_v=4, d_r=4
    )
    h = jax.random.normal(jax.random.key(2), (2, 7, 16))
    cos, sin = lab.rope_cos_sin(jnp.arange(7, dtype=jnp.int32), 4)
    full_out, (full_c, full_kr) = lab.mla_prefill_unabsorbed(h, params, cos, sin)

    # Prefill first 6 tokens, decode token 6.
    _, prefix_cache = lab.mla_prefill_unabsorbed(
        h[:, :6, :], params, cos[:6], sin[:6]
    )
    dec_out, (dec_c, dec_kr) = lab.mla_decode_absorbed(
        h[:, 6:7, :], prefix_cache, params, cos[6:7], sin[6:7]
    )
    np.testing.assert_allclose(dec_out, full_out[:, 6:7, :], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(dec_c, full_c, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(dec_kr, full_kr, atol=1e-5, rtol=1e-5)

    # Single-token sequence starting from an empty prefix cache.
    empty = (
        jnp.zeros((2, 0, 6), dtype=jnp.float32),
        jnp.zeros((2, 0, 1, 4), dtype=jnp.float32),
    )
    out0, _ = lab.mla_decode_absorbed(
        h[:, :1, :], empty, params, cos[:1], sin[:1]
    )
    np.testing.assert_allclose(out0, full_out[:, :1, :], atol=1e-4, rtol=1e-4)

    # RoPE sensitivity: replacing position angles with 0 changes MLA outputs.
    zero_cos, zero_sin = lab.rope_cos_sin(jnp.zeros((7,), dtype=jnp.int32), 4)
    out_no_rope, (_, kr_no_rope) = lab.mla_prefill_unabsorbed(
        h, params, zero_cos, zero_sin
    )
    np.testing.assert_allclose(
        out_no_rope[:, :1, :], full_out[:, :1, :], atol=1e-5
    )
    self.assertFalse(bool(jnp.allclose(full_out, out_no_rope, atol=1e-4)))
    self.assertFalse(
        bool(jnp.allclose(full_kr[:, 1:], kr_no_rope[:, 1:], atol=1e-4))
    )
    dec_out_no_rope, _ = lab.mla_decode_absorbed(
        h[:, 6:7, :], prefix_cache, params, zero_cos[6:7], zero_sin[6:7]
    )
    self.assertFalse(bool(jnp.allclose(dec_out, dec_out_no_rope, atol=1e-4)))


class MlaStretchTest(unittest.TestCase):

  def test_query_compression_keeps_kv_cache_identical(self):
    params = lab.init_mla_params(
        jax.random.key(3),
        d_model=16,
        n_heads=4,
        d_c=6,
        d_h_c=4,
        d_h_v=4,
        d_r=4,
        d_c_q=8,
    )
    h = jax.random.normal(jax.random.key(4), (2, 5, 16))
    cos, sin = lab.rope_cos_sin(jnp.arange(5, dtype=jnp.int32), 4)
    _, (c_base, kr_base) = lab.mla_prefill_unabsorbed(h, params, cos, sin)
    out_q, (c_q, kr_q) = lab.mla_with_query_compression(h, params, cos, sin)
    self.assertEqual(h.shape, out_q.shape)
    np.testing.assert_allclose(c_q, c_base, atol=1e-6)
    np.testing.assert_allclose(kr_q, kr_base, atol=1e-6)


class LongContextTest(unittest.TestCase):

  def test_rope_inv_freq_none_pi_ntk(self):
    base_f = lab.rope_inv_freq(8, base=10000.0, scale=1.0, method='none')
    pi_f = lab.rope_inv_freq(8, base=10000.0, scale=4.0, method='pi')
    ntk_f = lab.rope_inv_freq(8, base=10000.0, scale=4.0, method='ntk')
    self.assertEqual((4,), base_f.shape)
    self.assertAlmostEqual(1.0, float(base_f[0]), places=6)
    self.assertAlmostEqual(0.25, float(pi_f[0]), places=6)
    self.assertAlmostEqual(1.0, float(ntk_f[0]), places=6)
    np.testing.assert_allclose(pi_f, base_f / 4.0, atol=1e-6)
    expected_ntk = base_f * (
        4.0 ** (-jnp.arange(0, 8, 2, dtype=jnp.float32) / (8 - 2))
    )
    np.testing.assert_allclose(ntk_f, expected_ntk, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(ntk_f[-1], base_f[-1] / 4.0, rtol=1e-5, atol=1e-7)
    with self.assertRaises(ValueError):
      lab.rope_inv_freq(2, method='ntk')

  def test_sliding_window_mask_and_hybrid_kv_bytes(self):
    mask = lab.sliding_window_causal_mask(seq_len=4, window_size=2)
    np.testing.assert_array_equal(
        np.array([False, False, True, True]), mask[3]
    )
    self.assertEqual(
        64,
        lab.hybrid_kv_cache_bytes(
            n_local=2, n_global=1, window_size=2, seq_len=4, bytes_per_tok_layer=8
        ),
    )


class LongContextStretchTest(unittest.TestCase):

  def test_zigzag_ring_partition_balances_causal_work(self):
    parts = lab.zigzag_ring_partition(seq_len=16, n_ranks=4)
    flat = sorted(t for p in parts for t in p)
    self.assertEqual(list(range(16)), flat)
    work = [sum(t + 1 for t in p) for p in parts]
    self.assertEqual(1, len(set(work)))


class MultimodalTest(unittest.TestCase):

  def test_patchify_4x4_and_prefix_lm_inputs(self):
    img = jnp.arange(16, dtype=jnp.float32).reshape(1, 4, 4, 1)
    patches = lab.patchify(img, patch_size=2)
    self.assertEqual((1, 4, 4), patches.shape)
    np.testing.assert_array_equal([0, 1, 4, 5], patches[0, 0])
    np.testing.assert_array_equal([2, 3, 6, 7], patches[0, 1])

    w1 = jnp.eye(4) * 0.5
    b1 = jnp.zeros((4,))
    w2 = jnp.ones((4, 6))
    b2 = jnp.zeros((6,))
    img_e = lab.mlp_projector(patches, w1, b1, w2, b2)
    np.testing.assert_allclose(
        img_e, jax.nn.gelu(patches @ w1 + b1) @ w2 + b2, atol=1e-3
    )

    # Nonzero biases and negative pre-activation verify GELU + both affines.
    vis = jnp.array([[[-1.0, 2.0]]], dtype=jnp.float32)
    proj_out = lab.mlp_projector(
        vis,
        w1=jnp.eye(2, dtype=jnp.float32),
        b1=jnp.array([0.0, -1.0], dtype=jnp.float32),
        w2=jnp.array([[1.0, 2.0], [3.0, -1.0]], dtype=jnp.float32),
        b2=jnp.array([0.25, -0.75], dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        proj_out, jnp.array([[[2.6148, -1.9088]]], dtype=jnp.float32), atol=1e-3
    )
    prompt_e = jnp.zeros((1, 1, 6))
    suffix_e = jnp.ones((1, 2, 6))
    x, mask, loss_mask = lab.build_multimodal_inputs(img_e, prompt_e, suffix_e)
    self.assertEqual((1, 7, 6), x.shape)
    self.assertEqual((7, 7), mask.shape)
    np.testing.assert_array_equal(
        np.array([True, True, True, True, True, False, False]), mask[0]
    )
    np.testing.assert_array_equal(
        np.array([True, True, True, True, True, False, False]), mask[4]
    )
    np.testing.assert_array_equal(
        np.array([True, True, True, True, True, True, False]), mask[5]
    )
    np.testing.assert_array_equal(
        np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]), loss_mask
    )


class MultimodalStretchTest(unittest.TestCase):

  def test_pixel_shuffle_2x2(self):
    tokens = jnp.arange(16, dtype=jnp.float32).reshape(1, 16, 1)
    shuffled = lab.pixel_shuffle_2x2(tokens, grid_h=4, grid_w=4)
    self.assertEqual((1, 4, 4), shuffled.shape)
    np.testing.assert_array_equal([0, 1, 4, 5], shuffled[0, 0])


if __name__ == '__main__':
  unittest.main()

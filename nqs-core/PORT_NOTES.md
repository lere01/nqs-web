# nqs-core port spec — DynaPatchAutoregressiveMixer, patch mode

Source of truth: ncli @ src/ncli/models/{dynapatch_mixer.py, mixer.py,
mixer_blocks.py, fixed_magnetization_mixin.py}. Scope wave 1: `mode=patch`
(the 4x4 + 6x6 dpmixer checkpoints). Hierarchical (10x10 hdpmixer) is a
later port. Sampling needs the AMPLITUDE path only — phase head and
Marshall sign do not affect |psi|^2 conditionals.

Config (from the training script `build()`):
- 4x4: d_model=24; 6x6: d_model=36. Both: patch 2x2 -> P = (L/2)^2,
  S=4, K=2^S=16, num_layers=2, token_mlp_factor=1, channel_mlp_factor=2,
  dynamic_rank=32, row_window=col_window=4, gate_factor=1,
  total_ones=L^2/2, ordering="row" (patch_order_idx = identity, but ALWAYS
  read the `patch_order_idx` buffer from the checkpoint).

All math float32 (torch default); parity target vs torch: |dp| <= 1e-5
per conditional probability (accumulate f32 like torch; do reductions in
the same order where feasible).

## Sampling loop (per batch element; p = 0..P-1)

state: token_idx (0=BOS, else patch_state+1), prefix_ones, per-layer cache.

1. **Embed** `[D]`:
   `e = gate_token_embed * token_embed[token_idx]
      + gate_pos_patch * (row_embed[p // Px] + col_embed[p % Px])`
   (gates are scalar buffers; embeddings are rows of weight matrices.)

2. **Backbone**: for each layer l (input h = e for l=0, else prev out):
   a. `q = LayerNorm(norm_tokens_l)(h)`  — the "token_input"/query `[D]`.
   b. **Static mixer** (per hidden channel d independently, over patch
      axis with budget N=P): keeps `norm[d][N]` (query history, zero
      padded) and `hidden[d][N]`. On append at position t:
      - `norm[d][t] = q[d]`
      - for j in t..N-1: `hidden[d][j] = gelu(sum_{k<=j} W1[j,k]*norm[d][k] + b1[j])`
        (W1 is `linear1.weight * tril_mask`, shape [N,N] since factor=1)
      - `static[d] = sum_j W2[t,j]*hidden[d][j] + b2[t]`
      NOTE: hidden rows j<t keep their old values (they only saw k<=j<t);
      rows j>=t are recomputed each step, matching the torch cache.
   c. **Dynamic mixer** (skip if t==0 -> zeros): context indices over the
      *post-layer* prefix states of THIS layer, `states[T][D]`:
      - row ctx: indices in [max(row_start, t-4), t) where
        row_start = (t // Px) * Px
      - col ctx: indices {c0 = t % Px, c0+Px, ...} < t, last <= 4
      For each axis with its own score MLP + value proj:
      - `cn_i = LayerNorm(context_norm)(states[i])` (shared LN both axes)
      - `s_i = W_s2 @ gelu(W_s1 @ concat(q, cn_i) + b_s1) + b_s2` (scalar)
      - `w = softmax(s)` over the axis's context entries
      - `v_i = value_proj(cn_i)`; `mix = sum_i w_i v_i`;
        `summary = mean_i v_i`
      - empty axis -> mix = summary = zeros
      - `gate = sigmoid(fusion_gate(concat(q, row_summary, col_summary)))`
        (Linear(3D->D) -> gelu -> Linear(D->D); gate_hidden = D)
      - `dyn = output_proj(gate * row_mix + (1-gate) * col_mix)`
   d. `token_mix = token_fusion(concat(static, dyn))`
      (Linear(2D->D) -> gelu -> Linear(D->D))
   e. `x_res = h + token_mix`
      `z = channel_mixer(LayerNorm(norm_channels)(x_res))`
      (Linear(D->2D) -> gelu -> Linear(2D->D))
      `out = x_res + z`; append `out` to this layer's `states`.
   Output of last layer = context `h_p [D]`.

3. **Head**: `logits = amp_head(h_p) + patch_bias[p]`  `[K=16]`
   (amp_context_processor is None for these checkpoints.)

4. **U(1) mask** (total_ones target M = L^2/2):
   `positions_left = (P - p) * S`; `max_future = positions_left - S`;
   state k valid iff `prefix + ones(k) <= M` and
   `prefix + ones(k) + max_future >= M`. Invalid logits -> -1e9;
   `probs = clamp(softmax(logits), 1e-12, 1)`.

5. **Sample** k ~ probs (our own deterministic RNG in Rust/wasm; torch
   multinomial is NOT part of the parity contract — only probs are).
   Patch bits (LITTLE-endian): `bit_s = (k >> s) & 1`, s = 0..3.
   `prefix += popcount(k)`; `token_idx = k + 1`.

6. **Unpatchify** (row ordering): sequence patch index -> row-major patch
   grid via `patch_order_idx` buffer (scatter: rm[order[p]] = seq[p]).
   Patch (Py-index r, Px-index c), cell (i,j) in 2x2 (i over the
   Ly-window, j over the Lx-window) -> site = (2r + i) * Lx + (2c + j).
   Site convention matches banks: bit0 = sigma_z +1, bit1 = -1;
   x = site // L, y = site % L for the estimators.

## GELU

torch nn.GELU default = exact erf form: `0.5 x (1 + erf(x / sqrt(2)))`.
Implement erf via Abramowitz-Stegun 7.1.26 in f64 then cast — or use
libm::erf. Do NOT use the tanh approximation.

## LayerNorm

`(x - mean) / sqrt(var + 1e-5) * gamma + beta`, mean/var over D
(population var). torch eps default 1e-5.

## Golden vectors (generator/export_live.py, gitignored models/)

- safetensors of the full state_dict (f32).
- config.json: dims + gates + patch_order_idx + total_ones.
- vectors.json: for 8 fixed configurations from the bank (teacher-forced):
  per-step masked probability vectors [P][16] and chosen-state trace; plus
  step-0..2 intermediates for config 0 (embed, q, static, dyn, token_mix,
  layer outputs) for layer-by-layer debugging.

## Parity gates (local until weights are released; never in public CI)

1. Intermediates at 1e-5 (f32 noise floor across BLAS orders).
2. Teacher-forced masked probs at 1e-5 abs.
3. Statistical gate: 131k Rust-sampled configs -> order params within a
   few sigma of the bank's (same estimators, existing code).

//! nqs-core: the DynaPatchAutoregressiveMixer (patch mode) amplitude path
//! in Rust, for live in-browser sampling post-release. See PORT_NOTES.md
//! for the algorithm contract; parity is held against torch golden
//! vectors by src/bin/parity.rs.

use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize, Clone)]
pub struct Config {
    pub model_id: String,
    #[serde(rename = "L")]
    pub l: usize,
    #[serde(rename = "P")]
    pub p: usize,
    #[serde(rename = "S")]
    pub s: usize,
    #[serde(rename = "Px")]
    pub px: usize,
    #[serde(rename = "Py")]
    pub py: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub dynamic_rank: usize,
    pub row_window: usize,
    pub col_window: usize,
    pub total_ones: usize,
    pub gate_token_embed: f32,
    pub gate_pos_patch: f32,
    pub patch_order_idx: Vec<usize>,
    pub patch_ones: Vec<u32>,
}

/// Row-major [out, in] weight + bias, torch Linear layout.
pub struct Linear {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl Linear {
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0f32;
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc + self.b[o];
        }
    }
    pub fn apply_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.out_dim];
        self.apply(x, &mut out);
        out
    }
}

pub struct LayerNorm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNorm {
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        x.iter()
            .zip(self.gamma.iter().zip(&self.beta))
            .map(|(v, (g, b))| (v - mean) * inv * g + b)
            .collect()
    }
}

/// torch nn.GELU default: exact erf form.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erf(x as f64 / std::f64::consts::SQRT_2) as f32)
}

fn gelu_all(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = gelu(*x);
    }
}

pub struct MixerLayer {
    pub norm_tokens: LayerNorm,
    pub static_l1: Linear, // tril mask applied at load
    pub static_l2: Linear,
    pub row_score1: Linear,
    pub row_score2: Linear,
    pub col_score1: Linear,
    pub col_score2: Linear,
    pub row_value: Linear,
    pub col_value: Linear,
    pub fusion1: Linear,
    pub fusion2: Linear,
    pub output_proj: Linear,
    pub context_norm: LayerNorm,
    pub token_fusion1: Linear,
    pub token_fusion2: Linear,
    pub norm_channels: LayerNorm,
    pub channel1: Linear,
    pub channel2: Linear,
}

pub struct Model {
    pub cfg: Config,
    pub token_embed: Vec<f32>, // [K+1, D]
    pub row_embed: Vec<f32>,   // [Py, D]
    pub col_embed: Vec<f32>,   // [Px, D]
    pub layers: Vec<MixerLayer>,
    pub amp_head: Linear,     // [K, D]
    pub patch_bias: Vec<f32>, // [P, K]
    pub k: usize,             // 2^S
    row_ctx: Vec<Vec<usize>>,
    col_ctx: Vec<Vec<usize>>,
}

/// Per-configuration autoregressive state.
pub struct StepState {
    /// Per layer: normed token inputs so far, [t][D].
    norms: Vec<Vec<Vec<f32>>>,
    /// Per layer: post-layer states so far, [t][D].
    states: Vec<Vec<Vec<f32>>>,
    pub token_idx: usize,
    pub prefix_ones: u32,
    pub pos: usize,
}

impl StepState {
    pub fn new(num_layers: usize) -> Self {
        Self {
            norms: vec![Vec::new(); num_layers],
            states: vec![Vec::new(); num_layers],
            token_idx: 0,
            prefix_ones: 0,
            pos: 0,
        }
    }
}

fn f32s(t: &SafeTensors, name: &str) -> Result<Vec<f32>, String> {
    let view = t.tensor(name).map_err(|e| format!("{name}: {e}"))?;
    Ok(view
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn linear(t: &SafeTensors, prefix: &str) -> Result<Linear, String> {
    let wname = format!("{prefix}.weight");
    let view = t.tensor(&wname).map_err(|e| format!("{wname}: {e}"))?;
    let shape = view.shape().to_vec();
    let w: Vec<f32> = view
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let b = f32s(t, &format!("{prefix}.bias"))?;
    Ok(Linear { w, b, out_dim: shape[0], in_dim: shape[1] })
}

fn layer_norm(t: &SafeTensors, prefix: &str) -> Result<LayerNorm, String> {
    Ok(LayerNorm {
        gamma: f32s(t, &format!("{prefix}.weight"))?,
        beta: f32s(t, &format!("{prefix}.bias"))?,
    })
}

impl Model {
    pub fn load(weights: &[u8], config_json: &str) -> Result<Model, String> {
        let cfg: Config = serde_json::from_str(config_json).map_err(|e| e.to_string())?;
        let t = SafeTensors::deserialize(weights).map_err(|e| e.to_string())?;
        let k = 1usize << cfg.s;

        let mut layers = Vec::new();
        for l in 0..cfg.num_layers {
            let p = format!("backbone.layers.{l}");
            // torch multiplies weight * tril mask on every forward; bake it in.
            let mut static_l1 = linear(&t, &format!("{p}.static_token_mixer.linear1"))?;
            let mask = f32s(&t, &format!("{p}.static_token_mixer.linear1.mask"))?;
            for (w, m) in static_l1.w.iter_mut().zip(mask.iter()) {
                *w *= m;
            }
            layers.push(MixerLayer {
                norm_tokens: layer_norm(&t, &format!("{p}.norm_tokens"))?,
                static_l1,
                static_l2: linear(&t, &format!("{p}.static_token_mixer.linear2"))?,
                row_score1: linear(&t, &format!("{p}.dynamic_token_mixer.row_score.0"))?,
                row_score2: linear(&t, &format!("{p}.dynamic_token_mixer.row_score.2"))?,
                col_score1: linear(&t, &format!("{p}.dynamic_token_mixer.col_score.0"))?,
                col_score2: linear(&t, &format!("{p}.dynamic_token_mixer.col_score.2"))?,
                row_value: linear(&t, &format!("{p}.dynamic_token_mixer.row_value"))?,
                col_value: linear(&t, &format!("{p}.dynamic_token_mixer.col_value"))?,
                fusion1: linear(&t, &format!("{p}.dynamic_token_mixer.fusion_gate.0"))?,
                fusion2: linear(&t, &format!("{p}.dynamic_token_mixer.fusion_gate.2"))?,
                output_proj: linear(&t, &format!("{p}.dynamic_token_mixer.output_proj"))?,
                context_norm: layer_norm(&t, &format!("{p}.dynamic_token_mixer.context_norm"))?,
                token_fusion1: linear(&t, &format!("{p}.token_fusion.0"))?,
                token_fusion2: linear(&t, &format!("{p}.token_fusion.2"))?,
                norm_channels: layer_norm(&t, &format!("{p}.norm_channels"))?,
                channel1: linear(&t, &format!("{p}.channel_mixer.mlp.0"))?,
                channel2: linear(&t, &format!("{p}.channel_mixer.mlp.2"))?,
            });
        }

        let mut row_ctx = Vec::with_capacity(cfg.p);
        let mut col_ctx = Vec::with_capacity(cfg.p);
        for pos in 0..cfg.p {
            let row_start = (pos / cfg.px) * cfg.px;
            let lo = row_start.max(pos.saturating_sub(cfg.row_window));
            row_ctx.push((lo..pos).collect());
            let col: Vec<usize> = (pos % cfg.px..pos).step_by(cfg.px.max(1)).collect();
            let skip = col.len().saturating_sub(cfg.col_window);
            col_ctx.push(col[skip..].to_vec());
        }

        Ok(Model {
            token_embed: f32s(&t, "token_embed.weight")?,
            row_embed: f32s(&t, "patch_position_embedding.row_embed.weight")?,
            col_embed: f32s(&t, "patch_position_embedding.col_embed.weight")?,
            amp_head: linear(&t, "amp_head")?,
            patch_bias: f32s(&t, "patch_bias")?,
            layers,
            k,
            cfg,
            row_ctx,
            col_ctx,
        })
    }

    pub fn embed(&self, token_idx: usize, pos: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let tok = &self.token_embed[token_idx * d..(token_idx + 1) * d];
        let r = pos / self.cfg.px;
        let c = pos % self.cfg.px;
        let re = &self.row_embed[r * d..(r + 1) * d];
        let ce = &self.col_embed[c * d..(c + 1) * d];
        (0..d)
            .map(|i| self.cfg.gate_token_embed * tok[i] + self.cfg.gate_pos_patch * (re[i] + ce[i]))
            .collect()
    }

    fn axis_mix(
        &self,
        layer: &MixerLayer,
        q: &[f32],
        states: &[Vec<f32>],
        ctx_idx: &[usize],
        score1: &Linear,
        score2: &Linear,
        value: &Linear,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.d_model;
        if ctx_idx.is_empty() {
            return (vec![0f32; d], vec![0f32; d]);
        }
        let n = ctx_idx.len();
        let mut scores = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut feat = vec![0f32; 2 * d];
        feat[..d].copy_from_slice(q);
        for &i in ctx_idx {
            let cn = layer.context_norm.apply(&states[i]);
            feat[d..].copy_from_slice(&cn);
            let mut hidden = score1.apply_vec(&feat);
            gelu_all(&mut hidden);
            scores.push(score2.apply_vec(&hidden)[0]);
            values.push(value.apply_vec(&cn));
        }
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f32 = exps.iter().sum();
        let mut mixed = vec![0f32; d];
        let mut summary = vec![0f32; d];
        for (j, v) in values.iter().enumerate() {
            let w = exps[j] / z;
            for i in 0..d {
                mixed[i] += w * v[i];
                summary[i] += v[i];
            }
        }
        for s in summary.iter_mut() {
            *s /= n as f32;
        }
        (mixed, summary)
    }

    fn dynamic_mix(&self, layer: &MixerLayer, q: &[f32], states: &[Vec<f32>], pos: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        if pos == 0 || states.is_empty() {
            return vec![0f32; d];
        }
        let (row_mix, row_sum) =
            self.axis_mix(layer, q, states, &self.row_ctx[pos], &layer.row_score1, &layer.row_score2, &layer.row_value);
        let (col_mix, col_sum) =
            self.axis_mix(layer, q, states, &self.col_ctx[pos], &layer.col_score1, &layer.col_score2, &layer.col_value);

        let mut gate_in = vec![0f32; 3 * d];
        gate_in[..d].copy_from_slice(q);
        gate_in[d..2 * d].copy_from_slice(&row_sum);
        gate_in[2 * d..].copy_from_slice(&col_sum);
        let mut gh = layer.fusion1.apply_vec(&gate_in);
        gelu_all(&mut gh);
        let gate_logits = layer.fusion2.apply_vec(&gh);
        let mut mixed = vec![0f32; d];
        for i in 0..d {
            let g = 1.0 / (1.0 + (-gate_logits[i]).exp());
            mixed[i] = g * row_mix[i] + (1.0 - g) * col_mix[i];
        }
        layer.output_proj.apply_vec(&mixed)
    }

    fn static_mix(&self, layer: &MixerLayer, norms: &[Vec<f32>], pos: usize) -> Vec<f32> {
        // Per hidden channel d:
        //   hidden[j] = gelu(sum_{k<=min(j,pos)} W1[j,k]*norms[k][d] + b1[j])
        //   out[d]    = sum_j W2[pos,j]*hidden[j] + b2[pos]
        let d = self.cfg.d_model;
        let n = layer.static_l2.in_dim;
        let w1 = &layer.static_l1.w;
        let b1 = &layer.static_l1.b;
        let w2row = &layer.static_l2.w[pos * n..(pos + 1) * n];
        let b2 = layer.static_l2.b[pos];
        let mut out = vec![0f32; d];
        for (dch, o) in out.iter_mut().enumerate() {
            let mut acc = 0f32;
            for j in 0..n {
                let kmax = j.min(pos);
                let mut h = b1[j];
                for (k, norm_k) in norms.iter().enumerate().take(kmax + 1) {
                    h += w1[j * n + k] * norm_k[dch];
                }
                acc += w2row[j] * gelu(h);
            }
            *o = acc + b2;
        }
        out
    }

    fn advance(&self, state: &mut StepState, trace: Option<&mut StepTrace>) -> Vec<f32> {
        let d = self.cfg.d_model;
        let pos = state.pos;
        let mut h = self.embed(state.token_idx, pos);
        let mut trace = trace;
        if let Some(t) = trace.as_deref_mut() {
            t.embed = h.clone();
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let q = layer.norm_tokens.apply(&h);
            state.norms[li].push(q.clone());
            let stat = self.static_mix(layer, &state.norms[li], pos);
            let dyn_ = self.dynamic_mix(layer, &q, &state.states[li], pos);
            let mut fin = vec![0f32; 2 * d];
            fin[..d].copy_from_slice(&stat);
            fin[d..].copy_from_slice(&dyn_);
            let mut th = layer.token_fusion1.apply_vec(&fin);
            gelu_all(&mut th);
            let token_mix = layer.token_fusion2.apply_vec(&th);
            let x_res: Vec<f32> = h.iter().zip(&token_mix).map(|(a, b)| a + b).collect();
            let nc = layer.norm_channels.apply(&x_res);
            let mut ch = layer.channel1.apply_vec(&nc);
            gelu_all(&mut ch);
            let z = layer.channel2.apply_vec(&ch);
            let out: Vec<f32> = x_res.iter().zip(&z).map(|(a, b)| a + b).collect();
            if let Some(t) = trace.as_deref_mut() {
                let mut m = HashMap::new();
                m.insert("q", q.clone());
                m.insert("static", stat.clone());
                m.insert("dynamic", dyn_.clone());
                m.insert("token_mix", token_mix.clone());
                m.insert("out", out.clone());
                t.per_layer.push(m);
            }
            state.states[li].push(out.clone());
            h = out;
        }
        let mut logits = self.amp_head.apply_vec(&h);
        for (kk, l) in logits.iter_mut().enumerate() {
            *l += self.patch_bias[pos * self.k + kk];
        }
        logits
    }

    /// Masked, normalized probabilities for the next patch state.
    pub fn step_probs(&self, state: &mut StepState) -> Vec<f32> {
        let mut logits = self.advance(state, None);
        self.mask_and_softmax(&mut logits, state)
    }

    pub fn traced_step(&self, state: &mut StepState) -> (Vec<f32>, StepTrace) {
        let mut trace = StepTrace { embed: Vec::new(), per_layer: Vec::new() };
        let mut logits = self.advance(state, Some(&mut trace));
        let probs = self.mask_and_softmax(&mut logits, state);
        (probs, trace)
    }

    fn mask_and_softmax(&self, logits: &mut [f32], state: &StepState) -> Vec<f32> {
        let target = self.cfg.total_ones as i64;
        let positions_left = ((self.cfg.p - state.pos) * self.cfg.s) as i64;
        let max_future = positions_left - self.cfg.s as i64;
        for (kk, l) in logits.iter_mut().enumerate() {
            let ones = self.cfg.patch_ones[kk] as i64 + state.prefix_ones as i64;
            if !(ones <= target && ones + max_future >= target) {
                *l = -1e9;
            }
        }
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let z: f32 = exps.iter().sum();
        exps.iter().map(|e| (e / z).clamp(1e-12, 1.0)).collect()
    }

    /// Commit a chosen patch state and advance the position.
    pub fn commit(&self, state: &mut StepState, chosen: usize) {
        state.prefix_ones += self.cfg.patch_ones[chosen];
        state.token_idx = chosen + 1;
        state.pos += 1;
    }

    /// Sample one configuration; returns row-major site bits (0/1).
    pub fn sample_one(&self, rng: &mut Mulberry32) -> Vec<u8> {
        let mut st = StepState::new(self.cfg.num_layers);
        let mut seq = Vec::with_capacity(self.cfg.p);
        for _ in 0..self.cfg.p {
            let probs = self.step_probs(&mut st);
            let mut u = rng.next_f64() as f32;
            let mut chosen = self.k - 1;
            for (kk, p) in probs.iter().enumerate() {
                if u < *p {
                    chosen = kk;
                    break;
                }
                u -= *p;
            }
            seq.push(chosen);
            self.commit(&mut st, chosen);
        }
        self.unpatchify(&seq)
    }

    pub fn unpatchify(&self, seq_states: &[usize]) -> Vec<u8> {
        let (l, px, s) = (self.cfg.l, self.cfg.px, self.cfg.s);
        let (ph, pw) = (2usize, 2usize);
        debug_assert_eq!(s, ph * pw);
        let mut sites = vec![0u8; l * l];
        for (seq_p, &kstate) in seq_states.iter().enumerate() {
            let rm = self.cfg.patch_order_idx[seq_p];
            let (pr, pc) = (rm / px, rm % px);
            for cell in 0..s {
                let (ci, cj) = (cell / pw, cell % pw);
                let site = (pr * ph + ci) * l + (pc * pw + cj);
                sites[site] = ((kstate >> cell) & 1) as u8;
            }
        }
        sites
    }
}

/// nqsw-live-v1 RNG: the same mulberry32 stream as the browser draw spec.
pub struct Mulberry32 {
    a: u32,
}

impl Mulberry32 {
    pub fn new(seed: u32) -> Self {
        Self { a: seed }
    }
    pub fn next_f64(&mut self) -> f64 {
        self.a = self.a.wrapping_add(0x6d2b_79f5);
        let mut t = (self.a ^ (self.a >> 15)).wrapping_mul(1 | self.a);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

/// Named intermediates for one step (parity debugging).
pub struct StepTrace {
    pub embed: Vec<f32>,
    pub per_layer: Vec<HashMap<&'static str, Vec<f32>>>,
}

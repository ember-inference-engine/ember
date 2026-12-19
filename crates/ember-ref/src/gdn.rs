//! Gated DeltaNet decode step.
//!
//! Transcribed from the reference vLLM runs
//! (`ops/fused_sigmoid_gating.py`, the Triton kernel behind the
//! `flash_linear_attention` GDN backend) and cross-checked against
//! `david/flare`'s `kernels/gdn_decode.cu`:
//!
//! ```text
//! x    = a[h] + dt_bias[h]
//! sp   = x if beta*x > 20 else (1/beta) * log1p(exp(beta*x))
//! g    = -exp(A_log[h]) * sp
//! gate = sigmoid(b[h])
//! q̂   = q * rsqrt(Σq² + 1e-6) * scale        k̂ = k * rsqrt(Σk² + 1e-6)
//! S   *= exp(g)                              # [V, K] per value head
//! d    = (v - S k̂) * gate
//! S   += d ⊗ k̂
//! o    = S q̂
//! ```
//!
//! The state layout is `[slot, value_head, value_dim, key_dim]`; b12x's docstring
//! calls this the "optimized physical layout" and notes it is the transpose of
//! the `[batch, head, key_dim, value_dim]` math reference.

#[derive(Debug, Clone)]
pub struct GdnState {
    pub value_heads: usize,
    pub value_dim: usize,
    pub key_dim: usize,
    /// `[value_head][value_dim][key_dim]`
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn zeros(value_heads: usize, value_dim: usize, key_dim: usize) -> Self {
        GdnState {
            value_heads,
            value_dim,
            key_dim,
            s: vec![0.0; value_heads * value_dim * key_dim],
        }
    }
    #[cfg(test)]
    fn head_mut(&mut self, h: usize) -> &mut [f32] {
        &mut self.s[h * self.value_dim * self.key_dim..(h + 1) * self.value_dim * self.key_dim]
    }
}

#[derive(Debug, Clone)]
pub struct GdnStep<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    /// Raw decay gate (before softplus).
    pub a: &'a [f32],
    /// Output gate input.
    pub b: &'a [f32],
    pub dt_bias: &'a [f32],
    /// `A_log` (log of the per-head decay).
    pub a_log: &'a [f32],
    pub beta: f32,
    pub scale: f32,
}

fn gdn_decode_heads(
    step: &GdnStep<'_>,
    h_start: usize,
    dv: usize,
    dk: usize,
    s_chunk: &mut [f32],
    out_chunk: &mut [f32],
) {
    let head_stride = dv * dk;
    let head_count = out_chunk.len() / dv;
    let mut qhat = vec![0.0f32; dk];
    let mut khat = vec![0.0f32; dk];

    for local in 0..head_count {
        let h = h_start + local;
        let q = &step.q[h * dk..(h + 1) * dk];
        let k = &step.k[h * dk..(h + 1) * dk];
        let v = &step.v[h * dv..(h + 1) * dv];

        let qn = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let kn = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let q_scale = step.scale;
        for (dst, &x) in qhat.iter_mut().zip(q) {
            *dst = x * qn * q_scale;
        }
        for (dst, &x) in khat.iter_mut().zip(k) {
            *dst = x * kn;
        }

        let x = step.a[h] + step.dt_bias[h];
        let bx = step.beta * x;
        let sp = if bx > 20.0 {
            x
        } else {
            (1.0 / step.beta) * bx.exp().ln_1p()
        };
        let g = -step.a_log[h].exp() * sp;
        let decay = g.exp();
        let gate = 1.0 / (1.0 + (-step.b[h]).exp());

        let s = &mut s_chunk[local * head_stride..(local + 1) * head_stride];
        let head_out = &mut out_chunk[local * dv..(local + 1) * dv];
        // Each row `j` of `S` (`dk` floats) is independent: fuse decay,
        // `sk = row · k̂`, rank-1 update `row += d_j * k̂`, and `o_j = row · q̂`
        // per row so `row` stays L1-hot while preserving exact IEEE-754 order.
        for (j, row) in s.chunks_exact_mut(dk).enumerate() {
            let mut sk = 0.0f32;
            for (s_ij, &k_i) in row.iter_mut().zip(&khat) {
                *s_ij *= decay;
                sk += *s_ij * k_i;
            }
            let dj = (v[j] - sk) * gate;
            let mut oj = 0.0f32;
            for (s_ij, (&k_i, &q_i)) in row.iter_mut().zip(khat.iter().zip(&qhat)) {
                *s_ij += dj * k_i;
                oj += *s_ij * q_i;
            }
            head_out[j] = oj;
        }
    }
}

/// One decode step for all value heads, updating `state` in place.
pub fn gdn_decode(step: &GdnStep<'_>, state: &mut GdnState) -> Vec<f32> {
    let hv = state.value_heads;
    let dv = state.value_dim;
    let dk = state.key_dim;
    let mut out = vec![0.0f32; hv * dv];
    if hv == 0 || dv == 0 || dk == 0 {
        return out;
    }

    let work = hv.saturating_mul(dv).saturating_mul(dk);
    let workers = if hv >= 2 && work >= 16_384 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(hv)
    } else {
        1
    };
    if workers <= 1 {
        gdn_decode_heads(step, 0, dv, dk, &mut state.s, &mut out);
        return out;
    }
    let heads_per = hv.div_ceil(workers);
    let s_per = heads_per * dv * dk;
    let out_per = heads_per * dv;
    std::thread::scope(|scope| {
        for (worker_idx, (s_chunk, out_chunk)) in state
            .s
            .chunks_mut(s_per)
            .zip(out.chunks_mut(out_per))
            .enumerate()
        {
            let h_start = worker_idx * heads_per;
            scope.spawn(move || gdn_decode_heads(step, h_start, dv, dk, s_chunk, out_chunk));
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 0.5)
            .collect()
    }

    #[test]
    fn zero_state_emits_zero() {
        let hv = 2;
        let dv = 4;
        let dk = 3;
        let mut st = GdnState::zeros(hv, dv, dk);
        let q = seq(hv * dk, 1.0);
        let k = seq(hv * dk, 2.0);
        let v = seq(hv * dv, 3.0);
        let a = seq(hv, 4.0);
        let b = seq(hv, 5.0);
        let dt = vec![0.0; hv];
        let al = vec![0.0; hv];
        let step = GdnStep {
            q: &q,
            k: &k,
            v: &v,
            a: &a,
            b: &b,
            dt_bias: &dt,
            a_log: &al,
            beta: 1.0,
            scale: 1.0,
        };
        let out = gdn_decode(&step, &mut st);
        // With S = 0: d = v*gate, S = d⊗k̂, o = S q̂ = (v·q̂) k̂ ... check the
        // first head by hand instead of assuming zero.
        let qn = 1.0 / (q[..dk].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let kn = 1.0 / (k[..dk].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let gate = 1.0 / (1.0 + (-b[0]).exp());
        let qhat: Vec<f32> = q[..dk].iter().map(|x| x * qn).collect();
        let khat: Vec<f32> = k[..dk].iter().map(|x| x * kn).collect();
        for j in 0..dv {
            let want = v[j] * gate * qhat.iter().zip(&khat).map(|(a, b)| a * b).sum::<f32>();
            assert!((out[j] - want).abs() < 1e-5, "j={j}: {} vs {want}", out[j]);
        }
    }

    #[test]
    fn decay_shrinks_the_state() {
        let mut st = GdnState::zeros(1, 1, 1);
        st.s[0] = 1.0;
        let q = [0.0f32];
        let k = [0.0f32];
        let v = [0.0f32];
        let a = [0.0f32];
        let b = [0.0f32];
        let dt = [1.0f32];
        let al = [1.0f32]; // decay ~ e^{-e*1}
        let step = GdnStep {
            q: &q,
            k: &k,
            v: &v,
            a: &a,
            b: &b,
            dt_bias: &dt,
            a_log: &al,
            beta: 1.0,
            scale: 1.0,
        };
        gdn_decode(&step, &mut st);
        assert!(st.s[0].abs() < 0.1, "state did not decay: {}", st.s[0]);
    }

    #[test]
    fn gdn_decode_bit_exact_against_four_pass_reference() {
        fn ref_gdn_decode(step: &GdnStep<'_>, state: &mut GdnState) -> Vec<f32> {
            let (hv, dv, dk) = (state.value_heads, state.value_dim, state.key_dim);
            let mut out = vec![0.0f32; hv * dv];
            for h in 0..hv {
                let q = &step.q[h * dk..(h + 1) * dk];
                let k = &step.k[h * dk..(h + 1) * dk];
                let v = &step.v[h * dv..(h + 1) * dv];
                let qn = 1.0 / (q.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                let kn = 1.0 / (k.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                let qhat: Vec<f32> = q.iter().map(|&x| x * qn * step.scale).collect();
                let khat: Vec<f32> = k.iter().map(|&x| x * kn).collect();
                let gate = 1.0 / (1.0 + (-step.b[h]).exp());
                let x = step.a[h] + step.dt_bias[h];
                let bx = step.beta * x;
                let sp = if bx > 20.0 {
                    x
                } else {
                    bx.exp().ln_1p() / step.beta
                };
                let decay = (-step.a_log[h].exp() * sp).exp();

                let s = state.head_mut(h);
                for x in s.iter_mut() {
                    *x *= decay;
                }
                let mut d = vec![0.0f32; dv];
                for j in 0..dv {
                    let row = &s[j * dk..(j + 1) * dk];
                    let pred: f32 = row.iter().zip(&khat).map(|(&a, &b)| a * b).sum();
                    d[j] = (v[j] - pred) * gate;
                }
                for j in 0..dv {
                    let row = &mut s[j * dk..(j + 1) * dk];
                    for i in 0..dk {
                        row[i] += d[j] * khat[i];
                    }
                }
                for j in 0..dv {
                    let row = &s[j * dk..(j + 1) * dk];
                    out[h * dv + j] = row.iter().zip(&qhat).map(|(&a, &b)| a * b).sum();
                }
            }
            out
        }

        let (hv, dv, dk) = (8, 32, 64);
        let mut st_fast = GdnState::zeros(hv, dv, dk);
        let mut st_ref = GdnState::zeros(hv, dv, dk);
        for step_idx in 0..8usize {
            let seed = 0.7 + step_idx as f32 * 0.31;
            let q = seq(hv * dk, seed);
            let k = seq(hv * dk, seed + 1.3);
            let v = seq(hv * dv, seed + 2.9);
            let a = seq(hv, seed + 3.7);
            let b = seq(hv, seed + 4.1);
            let dt = seq(hv, 0.25);
            let al = seq(hv, -0.4);
            let step = GdnStep {
                q: &q,
                k: &k,
                v: &v,
                a: &a,
                b: &b,
                dt_bias: &dt,
                a_log: &al,
                beta: 1.0,
                scale: 0.20412415,
            };
            let fast_out = gdn_decode(&step, &mut st_fast);
            let ref_out = ref_gdn_decode(&step, &mut st_ref);
            let fast_bits: Vec<u32> = fast_out.iter().map(|x| x.to_bits()).collect();
            let ref_bits: Vec<u32> = ref_out.iter().map(|x| x.to_bits()).collect();
            assert_eq!(fast_bits, ref_bits, "step {step_idx} out bits diverged");
            let fast_s_bits: Vec<u32> = st_fast.s.iter().map(|x| x.to_bits()).collect();
            let ref_s_bits: Vec<u32> = st_ref.s.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                fast_s_bits, ref_s_bits,
                "step {step_idx} state bits diverged"
            );
        }
    }
}

//! Gated DeltaNet decode step.
//!
//! Transcribed from the reference vLLM runs
//! (`ops/fused_sigmoid_gating.py`, the Triton kernel behind the
//! `flash_linear_attention` GDN backend) and cross-checked against
//! `the upstream Flare project`'s `kernels/gdn_decode.cu`:
//!
//! ```text
//! x = a[h] + dt_bias[h]
//! sp = x if beta*x > 20 else (1/beta) * log1p(exp(beta*x))
//! g = -exp(A_log[h]) * sp
//! gate = sigmoid(b[h])
//! q̂ = q * rsqrt(Σq² + 1e-6) * scale k̂ = k * rsqrt(Σk² + 1e-6)
//! S *= exp(g) # [V, K] per value head
//! d = (v - S k̂) * gate
//! S += d ⊗ k̂
//! o = S q̂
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

/// One decode step for all value heads, updating `state` in place.
pub fn gdn_decode(step: &GdnStep<'_>, state: &mut GdnState) -> Vec<f32> {
    let hv = state.value_heads;
    let dv = state.value_dim;
    let dk = state.key_dim;
    let mut out = vec![0.0f32; hv * dv];

    for h in 0..hv {
        let q = &step.q[h * dk..(h + 1) * dk];
        let k = &step.k[h * dk..(h + 1) * dk];
        let v = &step.v[h * dv..(h + 1) * dv];

        let qn = 1.0 / (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let kn = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let qhat: Vec<f32> = q.iter().map(|x| x * qn * step.scale).collect();
        let khat: Vec<f32> = k.iter().map(|x| x * kn).collect();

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

        let s = state.head_mut(h);
        for row in s.iter_mut() {
            *row *= decay;
        }
        // d = (v - S k̂) * gate
        let mut d = vec![0.0f32; dv];
        for j in 0..dv {
            let sk: f32 = s[j * dk..(j + 1) * dk]
                .iter()
                .zip(&khat)
                .map(|(a, b)| a * b)
                .sum();
            d[j] = (v[j] - sk) * gate;
        }
        // S += d ⊗ k̂
        for j in 0..dv {
            for i in 0..dk {
                s[j * dk + i] += d[j] * khat[i];
            }
        }
        // o = S q̂
        for j in 0..dv {
            out[h * dv + j] = s[j * dk..(j + 1) * dk]
                .iter()
                .zip(&qhat)
                .map(|(a, b)| a * b)
                .sum();
        }
    }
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
        // With S = 0: d = v*gate, S = d⊗k̂, o = S q̂ = (v·q̂) k̂... check the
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
}

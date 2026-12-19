//! A row-major f32 matrix and the scalar ops that do not need a GPU.

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        Matrix { rows, cols, data }
    }
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        self.row(r).iter().zip(x).map(|(a, b)| a * b).sum()
    }
}

/// `y = W x`
pub fn gemv(w: &Matrix, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.cols, x.len());
    let workers = if w.rows >= 2 && w.rows.saturating_mul(w.cols) >= 65_536 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(w.rows)
    } else {
        1
    };
    if workers <= 1 {
        return (0..w.rows).map(|r| w.dot_row(r, x)).collect();
    }
    let mut out = vec![0.0f32; w.rows];
    let rows_per = w.rows.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per).enumerate() {
            let row_lo = chunk_idx * rows_per;
            scope.spawn(move || {
                for (offset, dst) in out_chunk.iter_mut().enumerate() {
                    *dst = w.dot_row(row_lo + offset, x);
                }
            });
        }
    });
    out
}

/// `y = x * rsqrt(mean(x^2) + eps) * weight`
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// `out = silu(gate) * up`
pub fn silu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
        .collect()
}

/// `out += residual`
pub fn residual_add(out: &mut [f32], residual: &[f32]) {
    for (o, r) in out.iter_mut().zip(residual) {
        *o += r;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// Interleaved rotary embedding (half-split, the HF convention).
pub fn rotary_inplace(x: &mut [f32], pos: usize, base: f32) {
    let d = x.len();
    let half = d / 2;
    for i in 0..half {
        let theta = (pos as f32) / base.powf(2.0 * i as f32 / d as f32);
        let (s, c) = theta.sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_unit_vector_is_weight() {
        let x = vec![1.0f32; 4];
        let w = vec![1.0f32; 4];
        let y = rmsnorm(&x, &w, 1e-6);
        for v in y {
            assert!((v - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn silu_of_zero_is_zero() {
        let y = silu_mul(&[0.0, 1.0], &[1.0, 1.0]);
        assert_eq!(y[0], 0.0);
        assert!((y[1] - 0.7310586).abs() < 1e-6);
    }

    #[test]
    fn rotary_preserves_norm() {
        let mut x = vec![0.3f32, -0.7, 1.1, 0.2];
        let before: f32 = x.iter().map(|v| v * v).sum();
        rotary_inplace(&mut x, 5, 10_000.0);
        let after: f32 = x.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-5);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = vec![1.0f32, 2.0, 3.0];
        softmax_inplace(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn parallel_gemv_is_bit_exact_with_dot_row() {
        let rows = 260usize;
        let cols = 260usize; // 67,600 >= 65,536 parallel threshold
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 199) as f32 - 99.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 97) as f32 - 48.0) * 0.02).collect();
        let m = Matrix::from_vec(rows, cols, data);
        let got = gemv(&m, &x);
        let want: Vec<f32> = (0..rows).map(|r| m.dot_row(r, &x)).collect();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

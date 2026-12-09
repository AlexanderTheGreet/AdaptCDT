//! Step 1: image analysis (ENGINE_SPEC §3.1).
//!
//! * frequency separation (separable Gaussian => `macro_disp`, remainder => `micro_disp`)
//! * curvature / importance map (Laplacian + Sobel gradient of `macro_disp`, normalised 0..1)
//! * Summed Area Tables over `macro_disp` and `importance`
//! * tiling-aware bilinear sampling (`rem_euclid` UV wrap)
//!
//! Convention: image row 0 corresponds to v = 0 (Blender's `Image.pixels` order).

use rayon::prelude::*;

/// Single-channel float image, row-major, `data.len() == w * h`.
#[derive(Clone, Debug)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Gray {
    pub fn new(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), w * h);
        Self { w, h, data }
    }

    #[inline]
    fn at_wrap(&self, x: isize, y: isize) -> f32 {
        let xx = x.rem_euclid(self.w as isize) as usize;
        let yy = y.rem_euclid(self.h as isize) as usize;
        self.data[yy * self.w + xx]
    }

    /// Bilinear sample with tiling. Pixel centres sit at (i + 0.5) / size.
    #[inline]
    pub fn sample(&self, u: f64, v: f64) -> f32 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let u = u.rem_euclid(1.0);
        let v = v.rem_euclid(1.0);
        let fx = u * self.w as f64 - 0.5;
        let fy = v * self.h as f64 - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = (fx - x0) as f32;
        let ty = (fy - y0) as f32;
        let (x0, y0) = (x0 as isize, y0 as isize);
        let a = self.at_wrap(x0, y0);
        let b = self.at_wrap(x0 + 1, y0);
        let c = self.at_wrap(x0, y0 + 1);
        let d = self.at_wrap(x0 + 1, y0 + 1);
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }
}

/// Load a displacement map (8/16-bit PNG/TIFF or 32-bit float EXR) as normalised luma [0,1].
/// Row 0 is v = 0 (the file is flipped vertically, since image files are stored top-down).
pub fn load_disp_map(path: &str) -> Result<Gray, String> {
    let img = image::open(path).map_err(|e| format!("cannot load {path}: {e}"))?;
    let l = img.flipv().to_luma32f();
    let (w, h) = (l.width() as usize, l.height() as usize);
    Ok(Gray::new(w, h, l.into_raw()))
}

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    if sigma <= 1e-4 {
        return vec![1.0];
    }
    let radius = (sigma * 3.0).ceil().max(1.0) as isize;
    let mut k: Vec<f32> = (-radius..=radius)
        .map(|i| (-(i as f32 * i as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|x| *x /= s);
    k
}

/// Separable Gaussian blur with wrap-around (tiling) boundaries, parallel over rows.
pub fn gaussian_blur(img: &Gray, sigma: f32) -> Gray {
    let k = gaussian_kernel(sigma);
    let r = (k.len() / 2) as isize;
    let (w, h) = (img.w, img.h);
    if w == 0 || h == 0 {
        return img.clone();
    }
    // horizontal
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                acc += kv * img.at_wrap(x as isize + i as isize - r, y as isize);
            }
            *out = acc;
        }
    });
    let tmp = Gray::new(w, h, tmp);
    // vertical
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                acc += kv * tmp.at_wrap(x as isize, y as isize + i as isize - r);
            }
            *o = acc;
        }
    });
    Gray::new(w, h, out)
}

/// 3x3 Sobel gradient (gx, gy) at every pixel (wrap boundaries).
pub fn sobel(img: &Gray) -> (Gray, Gray) {
    let (w, h) = (img.w, img.h);
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    gx.par_chunks_mut(w.max(1))
        .zip(gy.par_chunks_mut(w.max(1)))
        .enumerate()
        .for_each(|(y, (rx, ry))| {
            let y = y as isize;
            for x in 0..w {
                let x = x as isize;
                let p = |dx: isize, dy: isize| img.at_wrap(x + dx, y + dy);
                rx[x as usize] = (p(1, -1) + 2.0 * p(1, 0) + p(1, 1))
                    - (p(-1, -1) + 2.0 * p(-1, 0) + p(-1, 1));
                ry[x as usize] = (p(-1, 1) + 2.0 * p(0, 1) + p(1, 1))
                    - (p(-1, -1) + 2.0 * p(0, -1) + p(1, -1));
            }
        });
    (Gray::new(w, h, gx), Gray::new(w, h, gy))
}

/// 5-point Laplacian (second derivative), wrap boundaries.
pub fn laplacian(img: &Gray) -> Gray {
    let (w, h) = (img.w, img.h);
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        let y = y as isize;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as isize;
            *o = img.at_wrap(x - 1, y) + img.at_wrap(x + 1, y) + img.at_wrap(x, y - 1)
                + img.at_wrap(x, y + 1)
                - 4.0 * img.at_wrap(x, y);
        }
    });
    Gray::new(w, h, out)
}

/// Summed area table (f64) with tiling-aware rectangle queries.
#[derive(Clone, Debug)]
pub struct Sat {
    w: usize,
    h: usize,
    /// (w+1) * (h+1), row-major
    t: Vec<f64>,
}

impl Sat {
    pub fn build(img: &Gray) -> Self {
        let (w, h) = (img.w, img.h);
        let mut t = vec![0.0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0.0f64;
            for x in 0..w {
                row += img.data[y * w + x] as f64;
                t[(y + 1) * (w + 1) + (x + 1)] = t[y * (w + 1) + (x + 1)] + row;
            }
        }
        Self { w, h, t }
    }

    fn rect(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
        let s = self.w + 1;
        self.t[y1 * s + x1] - self.t[y0 * s + x1] - self.t[y1 * s + x0] + self.t[y0 * s + x0]
    }

    /// Sum over the pixels covered by the UV rectangle [u0,u1]x[v0,v1] (wrapping).
    /// Pixels are included conservatively (floor/ceil).
    pub fn uv_rect_sum(&self, u0: f64, v0: f64, u1: f64, v1: f64) -> f64 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let spans = |a: f64, b: f64, n: usize| -> Vec<(usize, usize)> {
            if b - a >= 1.0 {
                return vec![(0, n)];
            }
            let a_px = (a * n as f64).floor() as i64;
            let b_px = (b * n as f64).ceil() as i64;
            let len = (b_px - a_px).max(1);
            let start = a_px.rem_euclid(n as i64);
            if start + len <= n as i64 {
                vec![(start as usize, (start + len) as usize)]
            } else {
                vec![(start as usize, n), (0, (start + len - n as i64) as usize)]
            }
        };
        let xs = spans(u0, u1, self.w);
        let ys = spans(v0, v1, self.h);
        let mut sum = 0.0;
        for &(xa, xb) in &xs {
            for &(ya, yb) in &ys {
                sum += self.rect(xa, ya, xb, yb);
            }
        }
        sum
    }

    pub fn uv_rect_mean(&self, u0: f64, v0: f64, u1: f64, v1: f64) -> f64 {
        let px = ((u1 - u0).min(1.0) * self.w as f64).max(1.0) * ((v1 - v0).min(1.0) * self.h as f64).max(1.0);
        self.uv_rect_sum(u0, v0, u1, v1) / px
    }
}

/// Everything Step 1 produces.
pub struct ImageAnalysis {
    pub macro_disp: Gray,
    pub micro_disp: Gray,
    pub importance: Gray,
    pub sat_macro: Sat,
    pub sat_importance: Sat,
}

pub fn analyze(raw: &Gray, sigma_px: f32) -> ImageAnalysis {
    let macro_disp = gaussian_blur(raw, sigma_px);
    let micro = Gray::new(
        raw.w,
        raw.h,
        raw.data.iter().zip(&macro_disp.data).map(|(a, b)| a - b).collect(),
    );

    let lap = laplacian(&macro_disp);
    let (gx, gy) = sobel(&macro_disp);
    let max_lap = lap.data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let grad: Vec<f32> = gx.data.iter().zip(&gy.data).map(|(a, b)| (a * a + b * b).sqrt()).collect();
    let max_grad = grad.iter().fold(0.0f32, |m, v| m.max(*v));
    let importance: Vec<f32> = lap
        .data
        .iter()
        .zip(&grad)
        .map(|(l, g)| {
            let a = if max_lap > 1e-12 { l.abs() / max_lap } else { 0.0 };
            let b = if max_grad > 1e-12 { g / max_grad } else { 0.0 };
            a.max(b).clamp(0.0, 1.0)
        })
        .collect();
    let importance = Gray::new(raw.w, raw.h, importance);

    ImageAnalysis {
        sat_macro: Sat::build(&macro_disp),
        sat_importance: Sat::build(&importance),
        macro_disp,
        micro_disp: micro,
        importance,
    }
}

/// Residual normal map (uint8 RGB, H*W*3) from the micro layer via 3x3 Sobel.
/// `strength` scales the slope; flat regions give (128, 128, 255).
pub fn residual_normal_map(micro: &Gray, strength: f32) -> Vec<u8> {
    let (gx, gy) = sobel(micro);
    let mut out = Vec::with_capacity(micro.w * micro.h * 3);
    for i in 0..micro.w * micro.h {
        let nx = -gx.data[i] * strength;
        let ny = -gy.data[i] * strength;
        let nz = 1.0f32;
        let l = (nx * nx + ny * ny + nz * nz).sqrt();
        for c in [nx / l, ny / l, nz / l] {
            out.push(((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_image_is_flat() {
        let img = Gray::new(8, 8, vec![0.3; 64]);
        let a = analyze(&img, 1.5);
        assert!(a.importance.data.iter().all(|v| *v == 0.0));
        assert!(a.micro_disp.data.iter().all(|v| v.abs() < 1e-6));
        assert!((a.macro_disp.sample(0.37, 0.91) - 0.3).abs() < 1e-5);
        let n = residual_normal_map(&a.micro_disp, 4.0);
        assert!(n.chunks(3).all(|p| p == [128, 128, 255]));
    }

    #[test]
    fn sampling_tiles() {
        let mut d = vec![0.0; 16];
        for (i, v) in d.iter_mut().enumerate() {
            *v = i as f32 / 15.0;
        }
        let img = Gray::new(4, 4, d);
        let a = img.sample(0.3, 0.6);
        assert!((a - img.sample(1.3, 0.6)).abs() < 1e-6);
        assert!((a - img.sample(-0.7, -0.4)).abs() < 1e-6);
    }

    #[test]
    fn sat_matches_brute_force() {
        let d: Vec<f32> = (0..64).map(|i| ((i * 7) % 13) as f32).collect();
        let img = Gray::new(8, 8, d.clone());
        let sat = Sat::build(&img);
        // pixels x in [2,5), y in [1,4)
        let expect: f32 = (1..4).flat_map(|y| (2..5).map(move |x| (x, y))).map(|(x, y)| d[y * 8 + x]).sum();
        let got = sat.uv_rect_sum(2.0 / 8.0, 1.0 / 8.0, 5.0 / 8.0, 4.0 / 8.0);
        assert!((got as f32 - expect).abs() < 1e-4);
        // wrapped rect covers whole image when >= 1
        let total: f32 = d.iter().sum();
        assert!((sat.uv_rect_sum(-0.2, 0.0, 1.5, 1.0) as f32 - total).abs() < 1e-3);
    }

    #[test]
    fn step_edge_has_importance() {
        let mut d = vec![0.0; 64];
        for y in 0..8 {
            for x in 4..8 {
                d[y * 8 + x] = 1.0;
            }
        }
        let a = analyze(&Gray::new(8, 8, d), 1.0);
        assert!(a.importance.data.iter().cloned().fold(0.0, f32::max) > 0.99);
    }
}

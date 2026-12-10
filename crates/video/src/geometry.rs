//! Face alignment geometry, temporal landmark smoothing, bilinear image warping, and
//! feathered jaw/lip mask rasterization.

use lipsync_rs_core::AffineMatrix2x3;

/// Exact 256x256 binary keep-mask used during LatentSync 1.6 training (`1 = keep upper face`,
/// `0 = regenerate mouth/chin with nose-bridge notch`), bit-packed LSB-first (8,192 bytes).
const LATENTSYNC_MASK_256_BITS: &[u8] = include_bytes!("../assets/latentsync_mask_256.bits");

/// Canonical MuseTalk 1.5 V2 upright 5-point face template in `256x256` coordinates.
///
/// Matches MuseTalk 1.5's tight face-bbox training scale (`eye_dist = 108 px`, nose tip at
/// `(128, 126)`), keeping the entire mouth/chin strictly below `y = 128` while maximizing mouth
/// pixel resolution inside the 32x32 latent grid.
pub const CANONICAL_5PT_256: [[f32; 2]; 5] = [
    [74.0, 74.0],   // viewer's left eye
    [182.0, 74.0],  // viewer's right eye
    [128.0, 126.0], // nose tip
    [84.0, 180.0],  // left mouth corner
    [172.0, 180.0], // right mouth corner
];

/// Canonical LatentSync 1.6 3-point upright face template in `420x560` (3:4) coordinates
/// matching `LatentSync/latentsync/utils/affine_transform.py` at `resolution = 512` (`ratio =
/// 5.6`).
pub const CANONICAL_3PT_LS_420X560: [[f32; 2]; 3] = [
    [95.2, 112.0],  // viewer's left eye
    [324.8, 112.0], // viewer's right eye
    [210.0, 224.0], // nose tip
];

/// LatentSync 1.6 intermediate 3:4 crop width (`75 * 5.6 = 420`).
pub const LS_CROP_W: u32 = 420;
/// LatentSync 1.6 intermediate 3:4 crop height (`100 * 5.6 = 560`).
pub const LS_CROP_H: u32 = 560;

/// Estimates a 2D orientation-preserving similarity transform (uniform scale + rotation +
/// translation) mapping `src` points to `dst` points in least squares (2D Umeyama closed form).
#[must_use]
pub fn estimate_similarity_2d(src: &[[f32; 2]], dst: &[[f32; 2]]) -> AffineMatrix2x3 {
    let n = src.len().min(dst.len());
    if n < 2 {
        return AffineMatrix2x3::identity();
    }
    let nf = n as f64;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        sx += f64::from(src[i][0]);
        sy += f64::from(src[i][1]);
        dx += f64::from(dst[i][0]);
        dy += f64::from(dst[i][1]);
    }
    let (msx, msy) = (sx / nf, sy / nf);
    let (mdx, mdy) = (dx / nf, dy / nf);

    let (mut num_a, mut num_b, mut denom) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let ux = f64::from(src[i][0]) - msx;
        let uy = f64::from(src[i][1]) - msy;
        let vx = f64::from(dst[i][0]) - mdx;
        let vy = f64::from(dst[i][1]) - mdy;
        num_a += ux * vx + uy * vy;
        num_b += ux * vy - uy * vx;
        denom += ux * ux + uy * uy;
    }
    if denom < 1e-9 {
        return AffineMatrix2x3::identity();
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mdx - (a * msx - b * msy);
    let ty = mdy - (b * msx + a * msy);

    AffineMatrix2x3 {
        coeffs: [
            a as f32,
            (-b) as f32,
            tx as f32,
            b as f32,
            a as f32,
            ty as f32,
        ],
    }
}

/// Composes two 2x3 affine transforms `second(first(p))`.
#[must_use]
pub fn compose_affine(second: AffineMatrix2x3, first: AffineMatrix2x3) -> AffineMatrix2x3 {
    let [a2, b2, tx2, c2, d2, ty2] = second.coeffs;
    let [a1, b1, tx1, c1, d1, ty1] = first.coeffs;
    AffineMatrix2x3 {
        coeffs: [
            a2 * a1 + b2 * c1,
            a2 * b1 + b2 * d1,
            a2 * tx1 + b2 * ty1 + tx2,
            c2 * a1 + d2 * c1,
            c2 * b1 + d2 * d1,
            c2 * tx1 + d2 * ty1 + ty2,
        ],
    }
}

/// Scales the output coordinates of an affine matrix by `(sx, sy)` (`diag(sx, sy) * m`).
#[must_use]
pub fn scale_affine_out(m: AffineMatrix2x3, sx: f32, sy: f32) -> AffineMatrix2x3 {
    let [a, b, tx, c, d, ty] = m.coeffs;
    AffineMatrix2x3 {
        coeffs: [a * sx, b * sx, tx * sx, c * sy, d * sy, ty * sy],
    }
}

/// Applies an affine matrix to a 2D point `(x, y)`.
#[must_use]
pub fn apply_affine(m: AffineMatrix2x3, p: [f32; 2]) -> [f32; 2] {
    let [a, b, tx, c, d, ty] = m.coeffs;
    [a * p[0] + b * p[1] + tx, c * p[0] + d * p[1] + ty]
}

/// Applies 5-frame Gaussian temporal smoothing `[0.06, 0.24, 0.40, 0.24, 0.06]` to a sequence
/// of 5-point landmarks to eliminate high-frequency detector jitter.
#[must_use]
pub fn smooth_kps5_sequence(raw: &[[[f32; 2]; 5]]) -> Vec<[[f32; 2]; 5]> {
    const WEIGHTS: [f32; 5] = [0.06, 0.24, 0.40, 0.24, 0.06];
    let n = raw.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = [[0.0_f32; 2]; 5];
        for (k, &w) in WEIGHTS.iter().enumerate() {
            let offset = (k as isize) - 2;
            let idx = (i as isize + offset).clamp(0, (n as isize) - 1) as usize;
            for p in 0..5 {
                acc[p][0] += raw[idx][p][0] * w;
                acc[p][1] += raw[idx][p][1] * w;
            }
        }
        out.push(acc);
    }
    out
}

/// Applies 5-frame Gaussian temporal smoothing `[0.06, 0.24, 0.40, 0.24, 0.06]` to a sequence
/// of 3-point LatentSync alignment landmarks.
#[must_use]
pub fn smooth_kps3_sequence(raw: &[[[f32; 2]; 3]]) -> Vec<[[f32; 2]; 3]> {
    const WEIGHTS: [f32; 5] = [0.06, 0.24, 0.40, 0.24, 0.06];
    let n = raw.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = [[0.0_f32; 2]; 3];
        for (k, &w) in WEIGHTS.iter().enumerate() {
            let offset = (k as isize) - 2;
            let idx = (i as isize + offset).clamp(0, (n as isize) - 1) as usize;
            for p in 0..3 {
                acc[p][0] += raw[idx][p][0] * w;
                acc[p][1] += raw[idx][p][1] * w;
            }
        }
        out.push(acc);
    }
    out
}

/// Applies 5-frame Gaussian temporal smoothing to face bounding boxes `[x1, y1, x2, y2]`.
#[must_use]
pub fn smooth_bbox_sequence(raw: &[[f32; 4]]) -> Vec<[f32; 4]> {
    const WEIGHTS: [f32; 5] = [0.06, 0.24, 0.40, 0.24, 0.06];
    let n = raw.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = [0.0_f32; 4];
        for (k, &w) in WEIGHTS.iter().enumerate() {
            let offset = (k as isize) - 2;
            let idx = (i as isize + offset).clamp(0, (n as isize) - 1) as usize;
            for c in 0..4 {
                acc[c] += raw[idx][c] * w;
            }
        }
        out.push(acc);
    }
    out
}

/// Warps an RGB24 image into a `[dst_h, dst_w, 3]` RGB24 crop using bilinear sampling and
/// `m_src_to_dst` (internally inverted to sample source pixels for each destination pixel).
#[must_use]
pub fn warp_affine_rgb_bilinear(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    m_src_to_dst: AffineMatrix2x3,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let inv = m_src_to_dst.invert().unwrap_or(AffineMatrix2x3::identity());
    let [a, b, tx, c, d, ty] = inv.coeffs;
    let sw = src_w as i32;
    let sh = src_h as i32;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0_u8; dw * dh * 3];

    for y in 0..dh {
        let yf = y as f32;
        for x in 0..dw {
            let xf = x as f32;
            let sx = a * xf + b * yf + tx;
            let sy = c * xf + d * yf + ty;
            let px = sample_rgb_bilinear(src_rgb, sw, sh, sx, sy);
            let off = (y * dw + x) * 3;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    out
}

/// Bilinearly resizes an RGB24 buffer from `(src_w, src_h)` to `(dst_w, dst_h)`.
#[must_use]
pub fn resize_rgb_bilinear(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = src_w as i32;
    let sh = src_h as i32;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let scale_x = (src_w as f32) / (dst_w.max(1) as f32);
    let scale_y = (src_h as f32) / (dst_h.max(1) as f32);
    let mut out = vec![0_u8; dw * dh * 3];

    for y in 0..dh {
        let sy = (y as f32 + 0.5) * scale_y - 0.5;
        for x in 0..dw {
            let sx = (x as f32 + 0.5) * scale_x - 0.5;
            let px = sample_rgb_bilinear(src_rgb, sw, sh, sx, sy);
            let off = (y * dw + x) * 3;
            out[off] = px[0];
            out[off + 1] = px[1];
            out[off + 2] = px[2];
        }
    }
    out
}

fn sample_rgb_bilinear(src: &[u8], sw: i32, sh: i32, sx: f32, sy: f32) -> [u8; 3] {
    let sx = sx.clamp(0.0, (sw - 1) as f32);
    let sy = sy.clamp(0.0, (sh - 1) as f32);
    let x0 = sx.floor() as i32;
    let y0 = sy.floor() as i32;
    let x1 = (x0 + 1).min(sw - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let dx = sx - (x0 as f32);
    let dy = sy - (y0 as f32);

    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    let i00 = ((y0 * sw + x0) * 3) as usize;
    let i10 = ((y0 * sw + x1) * 3) as usize;
    let i01 = ((y1 * sw + x0) * 3) as usize;
    let i11 = ((y1 * sw + x1) * 3) as usize;

    let mut rgb = [0_u8; 3];
    for c in 0..3 {
        let v = w00 * f32::from(src[i00 + c])
            + w10 * f32::from(src[i10 + c])
            + w01 * f32::from(src[i01 + c])
            + w11 * f32::from(src[i11 + c]);
        rgb[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    rgb
}

/// Unpacks LatentSync 1.6's exact binary keep-mask (`1.0 = keep upper face`, `0.0 = regenerate
/// mouth/chin`) and resizes it to `[size, size]`.
///
/// For `size == 512`, delegates to [`latentsync_keep_mask_512`] (separable Lanczos-4 matching
/// OpenCV `INTER_LANCZOS4 / 255.0`).
#[must_use]
pub fn latentsync_keep_mask(size: u32) -> Vec<f32> {
    if size == 512 {
        return latentsync_keep_mask_512();
    }
    let base = unpack_latentsync_mask_256_f32();
    if size == 256 {
        return base;
    }
    resize_mask_bilinear(&base, 256, 256, size, size)
}

fn unpack_latentsync_mask_256_f32() -> Vec<f32> {
    let mut base = vec![0.0_f32; 256 * 256];
    for (idx, dst) in base.iter_mut().enumerate() {
        let byte = LATENTSYNC_MASK_256_BITS[idx >> 3];
        let bit = (byte >> (idx & 7)) & 1;
        *dst = if bit == 1 { 1.0 } else { 0.0 };
    }
    base
}

fn lanczos4_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-7 {
        return 1.0;
    }
    if ax >= 4.0 {
        return 0.0;
    }
    let px = std::f64::consts::PI * ax;
    let p4 = px * 0.25;
    (px.sin() / px) * (p4.sin() / p4)
}

/// Resizes LatentSync 1.6's fixed `256x256` keep-mask to `512x512` using separable Lanczos-4
/// (`a = 4`) quantized to `u8 / 255.0`, matching upstream `cv2.resize(mask, (512, 512),
/// cv2.INTER_LANCZOS4) / 255.0` within 1 LSB.
#[must_use]
pub fn latentsync_keep_mask_512() -> Vec<f32> {
    const SRC: usize = 256;
    const DST: usize = 512;
    let src: Vec<f64> = unpack_latentsync_mask_256_f32()
        .into_iter()
        .map(|v| f64::from(v) * 255.0)
        .collect();

    // Precompute 8-tap Lanczos-4 weights per destination coordinate for 2x upscaling.
    let mut taps = Vec::with_capacity(DST);
    for d in 0..DST {
        let s = (d as f64 + 0.5) * 0.5 - 0.5;
        let i0 = s.floor() as isize;
        let mut ws = [0.0_f64; 8];
        let mut wsum = 0.0_f64;
        for (slot, k) in ws.iter_mut().zip(-3_isize..=4_isize) {
            let w = lanczos4_weight(s - ((i0 + k) as f64));
            *slot = w;
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
        for w in &mut ws {
            *w *= inv;
        }
        taps.push((i0, ws));
    }

    // Horizontal pass: 256x256 -> 256x512.
    let mut tmp = vec![0.0_f64; SRC * DST];
    for y in 0..SRC {
        let srow = y * SRC;
        let trow = y * DST;
        for (dx, &(i0, ws)) in taps.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (slot, k) in ws.iter().zip(-3_isize..=4_isize) {
                let ix = (i0 + k).clamp(0, (SRC as isize) - 1) as usize;
                acc += src[srow + ix] * *slot;
            }
            tmp[trow + dx] = acc;
        }
    }

    // Vertical pass: 256x512 -> 512x512, rounding to u8 / 255.0 to match cv2.resize on uint8.
    let mut out = vec![0.0_f32; DST * DST];
    for (dy, &(i0, ws)) in taps.iter().enumerate() {
        let orow = dy * DST;
        for dx in 0..DST {
            let mut acc = 0.0_f64;
            for (slot, k) in ws.iter().zip(-3_isize..=4_isize) {
                let iy = (i0 + k).clamp(0, (SRC as isize) - 1) as usize;
                acc += tmp[iy * DST + dx] * *slot;
            }
            let q = acc.round().clamp(0.0, 255.0) as f32;
            out[orow + dx] = q / 255.0;
        }
    }
    out
}

/// Downsamples [`latentsync_keep_mask_512`] to `64x64` using nearest-neighbor subsampling
/// (`mask_512[y * 8, x * 8]`), matching PyTorch `torch.nn.functional.interpolate(mask,
/// size=(64, 64), mode="nearest")` and preserving the exact Lanczos-4 boundary values the
/// LatentSync 1.6 U-Net was trained on.
#[must_use]
pub fn latentsync_mask_latent_64() -> Vec<f32> {
    let m512 = latentsync_keep_mask_512();
    let mut out = Vec::with_capacity(64 * 64);
    for y in 0..64 {
        let sy = y * 8;
        for x in 0..64 {
            let sx = x * 8;
            out.push(m512[sy * 512 + sx]);
        }
    }
    out
}

/// Builds the soft-feathered LatentSync 1.6 paste-back blend mask (`1.0 = paste generated mouth`,
/// `0.0 = keep original background`) at `size x size`.
///
/// Erodes inward slightly before feathering so the blended region stays strictly inside the
/// clean generated mouth/chin area without leaking boundary-seam pixels onto the cheeks.
#[must_use]
pub fn latentsync_paste_mask(size: u32) -> Vec<f32> {
    let keep = latentsync_keep_mask(size);
    let raw_paste: Vec<f32> = keep.into_iter().map(|v| 1.0 - v).collect();
    let s = size as usize;
    let erode_r = (s / 48).max(2);
    let eroded = erode_binary_mask(&raw_paste, s, s, erode_r);
    let blur_r = (s / 48).max(3);
    separable_box_blur_3pass(&eroded, s, s, blur_r)
}

fn erode_binary_mask(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let mut out = vec![0.0_f32; w * h];
    // Separable min-filter (horizontal then vertical)
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 1.0_f32;
            for k in x0..=x1 {
                if src[row + k] < m {
                    m = src[row + k];
                }
            }
            tmp[row + x] = m;
        }
    }
    for x in 0..w {
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let mut m = 1.0_f32;
            for k in y0..=y1 {
                if tmp[k * w + x] < m {
                    m = tmp[k * w + x];
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// Builds the MuseTalk 1.5 V2 lower-face jaw polygon blend mask (`[size, size]` in `[0.0, 1.0]`).
///
/// - Uses the face contour jawline below the nose tip (`y >= 0.48 * size`), slightly inset so the
///   outer cheek/chin edge blends invisibly into the background.
/// - Applies a smooth 3-pass separable blur (`radius = size / 24`) to feather the cheek/jaw edge.
/// - Stamps the dilated `outer_lips` polygon at solid `1.0` so lip motion never fades or ghosts.
#[must_use]
pub fn rasterize_jaw_mask(
    jaw_contour_src: &[[f32; 2]],
    outer_lips_src: &[[f32; 2]],
    m_src_to_crop: AffineMatrix2x3,
    size: u32,
) -> Vec<f32> {
    let s = size as usize;
    let sf = size as f32;
    let nose_y = 0.48 * sf;

    // 1. Build lower-face polygon in crop coordinates.
    let mut jaw_poly: Vec<[f32; 2]> = jaw_contour_src
        .iter()
        .map(|&p| apply_affine(m_src_to_crop, p))
        .filter(|p| p[1] >= nose_y - 0.04 * sf)
        .collect();

    if jaw_poly.len() < 4 {
        // Fallback: safe lower-face rounded box strictly below nose tip.
        jaw_poly = vec![
            [0.16 * sf, 0.50 * sf],
            [0.84 * sf, 0.50 * sf],
            [0.78 * sf, 0.86 * sf],
            [0.50 * sf, 0.94 * sf],
            [0.22 * sf, 0.86 * sf],
        ];
    } else {
        // Close across the cheeks slightly below nose tip and inset 4% toward mouth center.
        let cx = 0.5 * sf;
        let cy = 0.68 * sf;
        for pt in &mut jaw_poly {
            pt[0] = cx + (pt[0] - cx) * 0.96;
            pt[1] = (cy + (pt[1] - cy) * 0.96).min(sf - 6.0);
        }
        // Ensure polygon top closes neatly at `nose_y`.
        if let (Some(&first), Some(&last)) = (jaw_poly.first(), jaw_poly.last()) {
            jaw_poly.push([last[0], nose_y]);
            jaw_poly.push([first[0], nose_y]);
        }
    }

    let mut mask = rasterize_polygon(&jaw_poly, s, s);
    let blur_r = (s / 42).max(3);
    mask = separable_box_blur_3pass(&mask, s, s, blur_r);

    // Zero out above nose tip (0..0.52*size) and taper cleanly inside the bottom 12px border
    // so extreme head tilts never clip against the 256px crop floor.
    let y_lo = 0.46 * sf;
    let y_hi = 0.52 * sf;
    let bot_hi = sf - 14.0;
    let bot_lo = sf - 4.0;
    for y in 0..s {
        let yf = y as f32;
        let top_ramp = ((yf - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0);
        let bot_ramp = ((bot_lo - yf) / (bot_lo - bot_hi)).clamp(0.0, 1.0);
        let ramp = top_ramp * bot_ramp;
        let row = y * s;
        for x in 0..s {
            mask[row + x] *= ramp;
        }
    }

    // 2. Stamp dilated outer lips as solid 1.0 so lip boundaries stay razor-sharp.
    if outer_lips_src.len() >= 4 {
        let mut lip_poly: Vec<[f32; 2]> = outer_lips_src
            .iter()
            .map(|&p| apply_affine(m_src_to_crop, p))
            .collect();
        let n = lip_poly.len() as f32;
        let (lx, ly) = lip_poly
            .iter()
            .fold((0.0_f32, 0.0_f32), |(ax, ay), p| (ax + p[0], ay + p[1]));
        let (lcx, lcy) = (lx / n, ly / n);
        for pt in &mut lip_poly {
            pt[0] = lcx + (pt[0] - lcx) * 1.35;
            pt[1] = lcy + (pt[1] - lcy) * 1.45;
        }
        let lip_mask = separable_box_blur_3pass(&rasterize_polygon(&lip_poly, s, s), s, s, 2);
        for (m, l) in mask.iter_mut().zip(lip_mask.iter()) {
            if *l > *m {
                *m = *l;
            }
        }
    }

    mask
}

/// Builds a compact mouth-and-upper-chin blend mask (`[size, size]` in `[0.0, 1.0]`) that keeps
/// the source video's original high-resolution chin contour and cheeks untouched while blending
/// only the lips and immediate perioral area with a crisp narrow feather.
#[must_use]
pub fn rasterize_compact_mouth_mask(
    outer_lips_src: &[[f32; 2]],
    m_src_to_crop: AffineMatrix2x3,
    size: u32,
) -> Vec<f32> {
    let s = size as usize;
    let sf = size as f32;

    let (lcx, lcy, rx, ry_up, ry_dn) = if outer_lips_src.len() >= 4 {
        let pts: Vec<[f32; 2]> = outer_lips_src
            .iter()
            .map(|&p| apply_affine(m_src_to_crop, p))
            .collect();
        let min_x = pts.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let max_x = pts.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = pts.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_y = pts.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let half_w = 0.5 * (max_x - min_x);
        let half_h = 0.5 * (max_y - min_y);
        (
            cx,
            cy,
            (half_w * 1.45).max(0.22 * sf),
            (half_h * 1.45).max(0.08 * sf),
            (half_h * 2.15).max(0.14 * sf),
        )
    } else {
        (0.5 * sf, 0.70 * sf, 0.24 * sf, 0.10 * sf, 0.16 * sf)
    };

    let mut mask = vec![0.0_f32; s * s];
    for y in 0..s {
        let dy = (y as f32) - lcy;
        let ry = if dy < 0.0 { ry_up } else { ry_dn };
        let yn = dy / ry;
        let row = y * s;
        for x in 0..s {
            let xn = ((x as f32) - lcx) / rx;
            if xn * xn + yn * yn <= 1.0 {
                mask[row + x] = 1.0;
            }
        }
    }

    let blur_r = (s / 56).max(3);
    mask = separable_box_blur_3pass(&mask, s, s, blur_r);

    // Keep nose tip (above 0.50*size) and outer chin bottom (below 0.90*size) untouched.
    let y_lo = 0.48 * sf;
    let y_hi = 0.54 * sf;
    let bot_hi = 0.86 * sf;
    let bot_lo = 0.93 * sf;
    for y in 0..s {
        let yf = y as f32;
        let top_ramp = ((yf - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0);
        let bot_ramp = ((bot_lo - yf) / (bot_lo - bot_hi)).clamp(0.0, 1.0);
        let ramp = top_ramp * bot_ramp;
        let row = y * s;
        for x in 0..s {
            mask[row + x] *= ramp;
        }
    }

    // Stamp solid 1.0 core over the lips themselves so mouth interior never ghosts.
    if outer_lips_src.len() >= 4 {
        let mut lip_poly: Vec<[f32; 2]> = outer_lips_src
            .iter()
            .map(|&p| apply_affine(m_src_to_crop, p))
            .collect();
        for pt in &mut lip_poly {
            pt[0] = lcx + (pt[0] - lcx) * 1.25;
            pt[1] = lcy + (pt[1] - lcy) * 1.35;
        }
        let lip_mask = separable_box_blur_3pass(&rasterize_polygon(&lip_poly, s, s), s, s, 2);
        for (m, l) in mask.iter_mut().zip(lip_mask.iter()) {
            if *l > *m {
                *m = *l;
            }
        }
    }

    mask
}

fn rasterize_polygon(poly: &[[f32; 2]], width: usize, height: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; width * height];
    let n = poly.len();
    if n < 3 {
        return out;
    }
    let mut xs = Vec::with_capacity(n);
    for y in 0..height {
        let yf = (y as f32) + 0.5;
        xs.clear();
        for i in 0..n {
            let p1 = poly[i];
            let p2 = poly[(i + 1) % n];
            if (p1[1] <= yf && p2[1] > yf) || (p2[1] <= yf && p1[1] > yf) {
                let t = (yf - p1[1]) / (p2[1] - p1[1]);
                xs.push(p1[0] + t * (p2[0] - p1[0]));
            }
        }
        xs.sort_by(f32::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            let x0 = (pair[0].ceil() as isize).clamp(0, width as isize) as usize;
            let x1 = (pair[1].floor() as isize).clamp(0, (width as isize) - 1) as usize;
            if x0 <= x1 {
                let row = y * width;
                for x in x0..=x1 {
                    out[row + x] = 1.0;
                }
            }
        }
    }
    out
}

/// Bilinearly resizes a single-channel float mask from `(sw, sh)` to `(dw, dh)`.
#[must_use]
pub fn resize_mask_bilinear(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    let sw_i = sw as i32;
    let sh_i = sh as i32;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    let scale_x = (sw as f32) / (dw.max(1) as f32);
    let scale_y = (sh as f32) / (dh.max(1) as f32);
    let mut out = vec![0.0_f32; dw_u * dh_u];
    for y in 0..dh_u {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh_i - 1) as f32);
        let y0 = sy.floor() as i32;
        let y1 = (y0 + 1).min(sh_i - 1);
        let dy = sy - (y0 as f32);
        for x in 0..dw_u {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw_i - 1) as f32);
            let x0 = sx.floor() as i32;
            let x1 = (x0 + 1).min(sw_i - 1);
            let dx = sx - (x0 as f32);
            let v00 = src[(y0 * sw_i + x0) as usize];
            let v10 = src[(y0 * sw_i + x1) as usize];
            let v01 = src[(y1 * sw_i + x0) as usize];
            let v11 = src[(y1 * sw_i + x1) as usize];
            out[y * dw_u + x] = (1.0 - dx) * (1.0 - dy) * v00
                + dx * (1.0 - dy) * v10
                + (1.0 - dx) * dy * v01
                + dx * dy * v11;
        }
    }
    out
}

/// 3-pass separable box blur closely approximating a Gaussian feather kernel in O(W*H).
fn separable_box_blur_3pass(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut buf_a = src.to_vec();
    let mut buf_b = vec![0.0_f32; w * h];
    for _ in 0..3 {
        box_blur_h(&buf_a, &mut buf_b, w, h, radius);
        box_blur_v(&buf_b, &mut buf_a, w, h, radius);
    }
    buf_a
}

fn box_blur_h(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / ((2 * r + 1) as f32);
    for y in 0..h {
        let row = y * w;
        let mut acc = src[row] * ((r + 1) as f32);
        for k in 1..=r {
            acc += src[row + k.min(w - 1)];
        }
        for x in 0..w {
            dst[row + x] = acc * inv;
            let add_x = (x + r + 1).min(w - 1);
            let sub_x = x.saturating_sub(r);
            acc += src[row + add_x] - src[row + sub_x];
        }
    }
}

fn box_blur_v(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let inv = 1.0 / ((2 * r + 1) as f32);
    for x in 0..w {
        let mut acc = src[x] * ((r + 1) as f32);
        for k in 1..=r {
            acc += src[k.min(h - 1) * w + x];
        }
        for y in 0..h {
            dst[y * w + x] = acc * inv;
            let add_y = (y + r + 1).min(h - 1);
            let sub_y = y.saturating_sub(r);
            acc += src[add_y * w + x] - src[sub_y * w + x];
        }
    }
}

/// Removes additive blue-violet anti-blue-light screen reflection from eyeglasses inside an
/// `RGB24` video frame using the temporally-smoothed 5-point landmarks (`kps5[0] = left eye`,
/// `kps5[1] = right eye`).
///
/// Estimates the speaker's natural skin `B/G` and `R/G` chromaticity ratios from a small
/// forehead patch above the eyes, then subtracts only excess blue glare inside two soft
/// orientation-aligned lens windows while gently restoring warm skin balance. Non-glare
/// regions (eyes without glasses, background, hair, frames, and mouth) remain untouched.
pub fn remove_glasses_blue_glare_rgb24(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    kps5: &[[f32; 2]; 5],
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return;
    }

    let le = kps5[0];
    let re = kps5[1];
    let dx = re[0] - le[0];
    let dy = re[1] - le[1];
    let eye_d = dx.hypot(dy);
    if eye_d < 12.0 {
        return;
    }

    // Orthonormal head-aligned basis: right vector (ux, uy), down vector (vx, vy).
    let ux = dx / eye_d;
    let uy = dy / eye_d;
    let vx = -uy;
    let vy = ux;

    // 1. Sample forehead patch above mid-eye to adapt to the speaker's skin tone and lighting.
    let mid_x = 0.5 * (le[0] + re[0]) - 0.55 * eye_d * vx;
    let mid_y = 0.5 * (le[1] + re[1]) - 0.55 * eye_d * vy;
    let f_rad = (0.18 * eye_d).max(3.0);
    let fx0 = ((mid_x - f_rad).floor() as isize).clamp(0, (w as isize) - 1) as usize;
    let fx1 = ((mid_x + f_rad).ceil() as isize).clamp(0, (w as isize) - 1) as usize;
    let fy0 = ((mid_y - f_rad).floor() as isize).clamp(0, (h as isize) - 1) as usize;
    let fy1 = ((mid_y + f_rad).ceil() as isize).clamp(0, (h as isize) - 1) as usize;

    let (mut sum_r, mut sum_g, mut sum_b, mut count) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
    for y in fy0..=fy1 {
        let row = y * w;
        for x in fx0..=fx1 {
            let off = (row + x) * 3;
            let r = f64::from(rgb[off]);
            let g = f64::from(rgb[off + 1]);
            let b = f64::from(rgb[off + 2]);
            // Skip bright blue specular outliers or dark hair pixels when estimating skin tone.
            if r > 45.0 && g > 35.0 && b < g * 1.15 {
                sum_r += r;
                sum_g += g;
                sum_b += b;
                count += 1;
            }
        }
    }
    let (skin_bg, skin_rg) = if count >= 16 && sum_g > 1.0 {
        (
            ((sum_b / sum_g) as f32).clamp(0.85, 1.02),
            ((sum_r / sum_g) as f32).clamp(1.15, 1.42),
        )
    } else {
        (0.96_f32, 1.32_f32)
    };

    // 2. Dual head-aligned rounded-rect lens ROIs covering full eyeglass lenses + rims.
    let l_cx = le[0] - 0.06 * eye_d * ux + 0.08 * eye_d * vx;
    let l_cy = le[1] - 0.06 * eye_d * uy + 0.08 * eye_d * vy;
    let r_cx = re[0] + 0.06 * eye_d * ux + 0.08 * eye_d * vx;
    let r_cy = re[1] + 0.06 * eye_d * uy + 0.08 * eye_d * vy;
    let rx = 0.56 * eye_d;
    let ry = 0.44 * eye_d;
    let pad = 1.2 * rx.max(ry);

    let bx0 = ((l_cx.min(r_cx) - pad).floor() as isize).clamp(0, (w as isize) - 1) as usize;
    let bx1 = ((l_cx.max(r_cx) + pad).ceil() as isize).clamp(0, (w as isize) - 1) as usize;
    let by0 = ((l_cy.min(r_cy) - pad).floor() as isize).clamp(0, (h as isize) - 1) as usize;
    let by1 = ((l_cy.max(r_cy) + pad).ceil() as isize).clamp(0, (h as isize) - 1) as usize;

    let lens_weight = |px: f32, py: f32, cx: f32, cy: f32| -> f32 {
        let rel_x = px - cx;
        let rel_y = py - cy;
        let lx = (rel_x * ux + rel_y * uy).abs() / rx;
        let ly = (rel_x * vx + rel_y * vy).abs() / ry;
        let d = lx.max(ly);
        ((1.05 - d) / 0.18).clamp(0.0, 1.0)
    };

    for y in by0..=by1 {
        let py = y as f32;
        let row = y * w;
        for x in bx0..=bx1 {
            let px = x as f32;
            let roi = lens_weight(px, py, l_cx, l_cy).max(lens_weight(px, py, r_cx, r_cy));
            if roi <= 1e-4 {
                continue;
            }
            let off = (row + x) * 3;
            let r = f32::from(rgb[off]);
            let g = f32::from(rgb[off + 1]);
            let b = f32::from(rgb[off + 2]);

            let expected_b = g * skin_bg;
            let excess_b = (b - expected_b).max(0.0) * roi;
            if excess_b <= 0.5 {
                continue;
            }

            let g_clean = (g - excess_b * 0.035).clamp(0.0, 255.0);
            let b_clean = (b - excess_b).clamp(0.0, 255.0);
            let r_target = g_clean * skin_rg;
            let r_deficit = (r_target - r).max(0.0);
            let w_glare = (excess_b / 45.0).clamp(0.0, 1.0);
            let r_clean = (r + r_deficit * w_glare * 0.28 + excess_b * 0.025).clamp(0.0, 255.0);

            rgb[off] = r_clean.round() as u8;
            rgb[off + 1] = g_clean.round() as u8;
            rgb[off + 2] = b_clean.round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_recover_exact_similarity_transform() {
        let angle = 0.25_f32;
        let scale = 1.4_f32;
        let (c, s) = (scale * angle.cos(), scale * angle.sin());
        let expected = AffineMatrix2x3 {
            coeffs: [c, -s, 42.0, s, c, -17.5],
        };
        let dst: Vec<[f32; 2]> = CANONICAL_5PT_256
            .iter()
            .map(|&p| apply_affine(expected, p))
            .collect();
        let est = estimate_similarity_2d(&CANONICAL_5PT_256, &dst);
        for (a, b) in est.coeffs.iter().zip(expected.coeffs.iter()) {
            assert!((a - b).abs() < 1e-4, "expected {b}, got {a}");
        }
    }

    #[test]
    fn test_should_unpack_latentsync_mask_with_nose_notch_and_expected_ratio() {
        let m512 = latentsync_keep_mask(512);
        assert_eq!(m512.len(), 512 * 512);
        let mean: f32 = m512.iter().sum::<f32>() / (m512.len() as f32);
        assert!((mean - 0.593).abs() < 0.01, "mean={mean}");
        // Top-center forehead must be kept (1.0), lower mouth center must be regenerated (0.0).
        assert!(m512[32 * 512 + 256] > 0.99);
        assert!(m512[360 * 512 + 256] < 0.01);

        // Verify exact Lanczos-4 + nearest-neighbor 64x64 boundary fingerprint required by
        // LatentSync 1.6's trained U-Net (nose-notch edge at x=44 and horizontal edge at y=32).
        let m64 = latentsync_mask_latent_64();
        assert_eq!(m64.len(), 64 * 64);
        assert!(m64[24 * 64 + 2] > 0.99, "left border mismatch");
        assert!(
            (m64[24 * 64 + 44] - 0.96).abs() < 0.02,
            "nose-notch right edge={}",
            m64[24 * 64 + 44]
        );
        assert!(
            (m64[32 * 64 + 24] - 0.22).abs() < 0.02,
            "nose-notch bottom edge={}",
            m64[32 * 64 + 24]
        );
    }

    #[test]
    fn test_should_remove_blue_glasses_glare_without_touching_skin_or_background() {
        let (w, h) = (160_u32, 160_u32);
        let mut rgb = vec![0_u8; (w * h * 3) as usize];
        // Fill uniform warm skin (154, 110, 108)
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = 154;
            px[1] = 110;
            px[2] = 108;
        }
        // Inject strong blue screen glare (+90 in B) over left eye (55, 80)
        let glare_off = (80 * (w as usize) + 55) * 3;
        rgb[glare_off + 2] = 198;
        // Inject blue background pixel far outside glasses ROI at (5, 5)
        let bg_off = (5 * (w as usize) + 5) * 3;
        rgb[bg_off] = 40;
        rgb[bg_off + 1] = 60;
        rgb[bg_off + 2] = 220;

        let kps5 = [
            [55.0, 80.0],
            [105.0, 80.0],
            [80.0, 105.0],
            [62.0, 130.0],
            [98.0, 130.0],
        ];
        remove_glasses_blue_glare_rgb24(&mut rgb, w, h, &kps5);

        // Glare pixel's blue excess must be removed cleanly back near warm skin B (~108).
        assert!(
            (i32::from(rgb[glare_off + 2]) - 108).abs() <= 4,
            "blue glare not removed: {:?}",
            &rgb[glare_off..glare_off + 3]
        );
        // Far background blue pixel must remain completely untouched.
        assert_eq!(&rgb[bg_off..bg_off + 3], &[40, 60, 220]);
    }
}

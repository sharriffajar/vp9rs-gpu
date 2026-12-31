//! Cross-platform `wgpu` compute VP9 encoder backend built on `vp9rs-core`.
//!
//! Default builds have zero GPU dependencies and expose the CPU reference
//! parity functions plus binary packing helpers matching the WGSL compute
//! shaders. Enable the `gpu` feature to run real `wgpu` compute passes.

#![forbid(unsafe_code)]

pub mod adapter;
#[cfg(feature = "gpu")]
pub mod wgpu_backend;

pub use adapter::{
    compute_adaptive_splits_from_mvs, gpu_lossy_config, sparse_gpu_to_frame_analysis,
    sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch,
    sparse_gpu_to_frame_analysis_adaptive_with_scratch, sparse_gpu_to_frame_analysis_with_scratch,
    sparse_gpu_to_packed_analysis, AdapterScratch, ChromaUvCoeffs, SparseLumaFrame,
};
pub use vp9rs_core::backend::{
    encode_from_analysis, encode_from_packed_analysis, BlockDecision, EntropyStateSnapshot,
    PackedCoeffBuffer, PackedFrameAnalysis, ZeroCopyFrameDesc,
};

/// Embedded WGSL source for Pass 2 (8x8 block SAD motion estimation).
pub const ME_SAD_WGSL: &str = include_str!("../shaders/me_sad.wgsl");

/// Embedded WGSL source for Pass 2b (bit-exact VP9 8-tap half-pel -> quarter-pel ME).
pub const SUBPEL_ME_WGSL: &str = include_str!("../shaders/subpel_me.wgsl");

/// Embedded WGSL source for Pass 4 (bit-exact 8x8 FDCT + quantize).
pub const TX8X8_QUANT_WGSL: &str = include_str!("../shaders/tx8x8_quant.wgsl");

/// Embedded WGSL source for fused Pass 3+4 (VRAM-resident residual + FDCT8x8 + quantize).
pub const RESIDUAL_TX8X8_QUANT_WGSL: &str = include_str!("../shaders/residual_tx8x8_quant.wgsl");

/// Embedded WGSL source for fused Pass 3+4 with sparse atomic non-zero output stream.
pub const RESIDUAL_TX8X8_QUANT_SPARSE_WGSL: &str =
    include_str!("../shaders/residual_tx8x8_quant_sparse.wgsl");

/// Embedded WGSL source for VRAM-resident chroma UV residual + FDCT8x8 + quantize + sparse output.
pub const CHROMA_UV_SPARSE_WGSL: &str = include_str!("../shaders/chroma_uv_sparse.wgsl");

/// Embedded WGSL source for closed-loop VRAM-resident chroma UV (incl. IDCT8x8 recon).
pub const CHROMA_UV_FULL_WGSL: &str = include_str!("../shaders/chroma_uv_full.wgsl");

/// Embedded WGSL source for fused Pass 3+4+4b (VRAM-resident residual + FDCT8x8 + quant + IDCT8x8 recon).
pub const VRAM_FULL_8X8_WGSL: &str = include_str!("../shaders/vram_full_8x8.wgsl");

/// Embedded WGSL source for Pass 4b (bit-exact 8x8 inverse DCT + clip add).
pub const IDCT8X8_ADD_WGSL: &str = include_str!("../shaders/idct8x8_add.wgsl");

/// Embedded WGSL source for Pass 5 (8-pixel horizontal loop filter edge mask).
pub const LOOPFILTER_MASK_WGSL: &str = include_str!("../shaders/loopfilter_mask.wgsl");

/// Embedded WGSL source for Pass 5b (bit-exact horizontal `filter8` deblocking pass).
pub const LOOPFILTER_APPLY_WGSL: &str = include_str!("../shaders/loopfilter_apply.wgsl");

/// Embedded WGSL source for Pass 5c (bit-exact vertical `filter8` deblocking pass).
pub const LOOPFILTER_APPLY_VERT_WGSL: &str = include_str!("../shaders/loopfilter_apply_vert.wgsl");

/// Exact CPU reference matching `shaders/subpel_me.wgsl` (`vp9rs_core::me::refine_subpel_8tap`).
///
/// Returns `(dy_q8, dx_q8, best_sad)` in `1/8`-pel units (always even / quarter-pel).
pub fn cpu_reference_subpel_me_grid(
    cur_y: &[u8],
    ref_y: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    int_mvs: &[MvCandidate],
) -> Result<Vec<MvCandidate>, GpuBackendError> {
    validate_me_inputs(cur_y, ref_y, width, height, stride)?;
    let bx_count = (width / 8) as usize;
    let by_count = (height / 8) as usize;
    if int_mvs.len() < bx_count * by_count {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "int_mvs too small: got {}, need {}",
            int_mvs.len(),
            bx_count * by_count
        )));
    }
    let w = width as i32;
    let h = height as i32;
    let s = stride as i32;
    let load_clamped = |buf: &[u8], x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, w - 1) as usize;
        let cy = y.clamp(0, h - 1) as usize;
        i32::from(buf[cy * (s as usize) + cx])
    };
    let get_tap = |phase_q4: i32, t: usize| -> i32 {
        match phase_q4 {
            0 => [0, 0, 0, 128, 0, 0, 0, 0][t],
            4 => [-1, 4, -16, 112, 37, -11, 4, -1][t],
            8 => [-1, 6, -19, 78, 78, -19, 6, -1][t],
            _ => [-1, 4, -11, 37, 112, -16, 4, -1][t],
        }
    };
    // Matches shaders/subpel_me.wgsl exact 8-tap EIGHTTAP_REGULAR search
    // (decoupled from vp9rs_core::me::refine_subpel_8tap_rd's bilinear search shortcut).
    let sad_subpel_8x8 = |x0: i32, y0: i32, my8: i32, mx8: i32, limit: u32| -> u32 {
        let my_q4 = my8 * 2;
        let mx_q4 = mx8 * 2;
        let iy_base = my_q4 >> 4;
        let ix_base = mx_q4 >> 4;
        let py = my_q4 - iy_base * 16;
        let px = mx_q4 - ix_base * 16;
        let mut sad = 0u32;
        if py == 0 && px == 0 {
            for r in 0..8 {
                for c in 0..8 {
                    let cv = load_clamped(cur_y, x0 + c, y0 + r);
                    let rv = load_clamped(ref_y, x0 + ix_base + c, y0 + iy_base + r);
                    sad += cv.abs_diff(rv);
                }
                if sad >= limit {
                    return sad;
                }
            }
            return sad;
        }
        if py == 0 {
            for r in 0..8 {
                let ry = y0 + iy_base + r;
                for c in 0..8 {
                    let rx = x0 + ix_base + c;
                    let mut sum = 0i32;
                    for t in 0..8 {
                        sum += load_clamped(ref_y, rx + t as i32 - 3, ry) * get_tap(px, t);
                    }
                    let pv = ((sum + 64) >> 7).clamp(0, 255);
                    let cv = load_clamped(cur_y, x0 + c, y0 + r);
                    sad += cv.abs_diff(pv);
                }
                if sad >= limit {
                    return sad;
                }
            }
            return sad;
        }
        let mut tmp = [0i32; 120];
        for r in 0..15 {
            let ry = y0 + iy_base + r as i32 - 3;
            for c in 0..8 {
                let rx = x0 + ix_base + c as i32;
                let sum = if px == 0 {
                    load_clamped(ref_y, rx, ry)
                } else {
                    let mut acc = 0i32;
                    for t in 0..8 {
                        acc += load_clamped(ref_y, rx + t as i32 - 3, ry) * get_tap(px, t);
                    }
                    ((acc + 64) >> 7).clamp(0, 255)
                };
                tmp[r * 8 + c] = sum;
            }
        }
        for r in 0..8 {
            for c in 0..8 {
                let mut sum = 0i32;
                for t in 0..8 {
                    sum += tmp[(r + t) * 8 + c] * get_tap(py, t);
                }
                let pv = ((sum + 64) >> 7).clamp(0, 255);
                let cv = load_clamped(cur_y, x0 + c as i32, y0 + r as i32);
                sad += cv.abs_diff(pv);
            }
            if sad >= limit {
                return sad;
            }
        }
        sad
    };

    const RING: [(i32, i32); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];
    let mut out = Vec::with_capacity(bx_count * by_count);
    for by in 0..by_count {
        for bx in 0..bx_count {
            let mv = int_mvs[by * bx_count + bx];
            let x0 = (bx * 8) as i32;
            let y0 = (by * 8) as i32;
            let mut best_my8 = i32::from(mv.dy) * 8;
            let mut best_mx8 = i32::from(mv.dx) * 8;
            let mut best_sad = sad_subpel_8x8(x0, y0, best_my8, best_mx8, u32::MAX);
            for step in [4i32, 2i32] {
                if best_sad > 0 {
                    let (base_y, base_x) = (best_my8, best_mx8);
                    for (dy, dx) in RING {
                        let cy = base_y + dy * step;
                        let cx = base_x + dx * step;
                        let cand = sad_subpel_8x8(x0, y0, cy, cx, best_sad);
                        if cand < best_sad {
                            best_sad = cand;
                            best_my8 = cy;
                            best_mx8 = cx;
                        }
                    }
                }
            }
            out.push(MvCandidate {
                dy: best_my8 as i16,
                dx: best_mx8 as i16,
                sad: best_sad,
            });
        }
    }
    Ok(out)
}

/// Exact CPU reference matching `shaders/loopfilter_apply_vert.wgsl` (VP9 `filter8` vertical edges).
pub fn cpu_reference_lf_apply_vert(
    plane: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    lim: u8,
    mblim: u16,
    hev_thr: u8,
) -> Vec<u8> {
    let mut dst = plane.to_vec();
    let s = stride as usize;
    let lim_i = i32::from(lim);
    let mblim_i = i32::from(mblim);
    let hev_i = i32::from(hev_thr);
    let signed_char = |v: i32| (v << 24) >> 24;

    let mut x = 8usize;
    while x + 3 < width as usize {
        for y in 0..height as usize {
            let p3 = i32::from(plane[y * s + x - 4]);
            let p2 = i32::from(plane[y * s + x - 3]);
            let p1 = i32::from(plane[y * s + x - 2]);
            let p0 = i32::from(plane[y * s + x - 1]);
            let q0 = i32::from(plane[y * s + x]);
            let q1 = i32::from(plane[y * s + x + 1]);
            let q2 = i32::from(plane[y * s + x + 2]);
            let q3 = i32::from(plane[y * s + x + 3]);

            let ok = (p3 - p2).abs() <= lim_i
                && (p2 - p1).abs() <= lim_i
                && (p1 - p0).abs() <= lim_i
                && (q3 - q2).abs() <= lim_i
                && (q2 - q1).abs() <= lim_i
                && (q1 - q0).abs() <= lim_i
                && ((p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1)) <= mblim_i;
            if !ok {
                continue;
            }
            let hev = (p1 - p0).abs() > hev_i || (q1 - q0).abs() > hev_i;
            let flat = (p1 - p0).abs() <= 1
                && (q1 - q0).abs() <= 1
                && (p2 - p0).abs() <= 1
                && (q2 - q0).abs() <= 1
                && (p3 - p0).abs() <= 1
                && (q3 - q0).abs() <= 1;
            if !flat {
                let ps1 = p1 - 128;
                let ps0 = p0 - 128;
                let qs0 = q0 - 128;
                let qs1 = q1 - 128;
                let mut filt = if hev { signed_char(ps1 - qs1) } else { 0 };
                filt = signed_char(filt + 3 * (qs0 - ps0));
                let f1 = signed_char(filt + 4) >> 3;
                let f2 = signed_char(filt + 3) >> 3;
                dst[y * s + x] = (qs0 - f1 + 128).clamp(0, 255) as u8;
                dst[y * s + x - 1] = (ps0 + f2 + 128).clamp(0, 255) as u8;
                if !hev {
                    let outer = (f1 + 1) >> 1;
                    dst[y * s + x + 1] = (qs1 - outer + 128).clamp(0, 255) as u8;
                    dst[y * s + x - 2] = (ps1 + outer + 128).clamp(0, 255) as u8;
                }
            } else {
                dst[y * s + x - 3] = ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                dst[y * s + x - 2] = ((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3) as u8;
                dst[y * s + x - 1] = ((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3) as u8;
                dst[y * s + x] = ((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3) as u8;
                dst[y * s + x + 1] = ((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u8;
                dst[y * s + x + 2] = ((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u8;
            }
        }
        x += 8;
    }
    dst
}

/// Exact CPU reference matching `shaders/loopfilter_apply.wgsl` (VP9 `filter8` horizontal edges).
pub fn cpu_reference_lf_apply(
    plane: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    lim: u8,
    mblim: u16,
    hev_thr: u8,
) -> Vec<u8> {
    let mut dst = plane.to_vec();
    let s = stride as usize;
    let lim_i = i32::from(lim);
    let mblim_i = i32::from(mblim);
    let hev_i = i32::from(hev_thr);
    let signed_char = |v: i32| (v << 24) >> 24;

    let mut y = 8usize;
    while y + 3 < height as usize {
        for x in 0..width as usize {
            let p3 = i32::from(plane[(y - 4) * s + x]);
            let p2 = i32::from(plane[(y - 3) * s + x]);
            let p1 = i32::from(plane[(y - 2) * s + x]);
            let p0 = i32::from(plane[(y - 1) * s + x]);
            let q0 = i32::from(plane[y * s + x]);
            let q1 = i32::from(plane[(y + 1) * s + x]);
            let q2 = i32::from(plane[(y + 2) * s + x]);
            let q3 = i32::from(plane[(y + 3) * s + x]);

            let ok = (p3 - p2).abs() <= lim_i
                && (p2 - p1).abs() <= lim_i
                && (p1 - p0).abs() <= lim_i
                && (q3 - q2).abs() <= lim_i
                && (q2 - q1).abs() <= lim_i
                && (q1 - q0).abs() <= lim_i
                && ((p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1)) <= mblim_i;
            if !ok {
                continue;
            }
            let hev = (p1 - p0).abs() > hev_i || (q1 - q0).abs() > hev_i;
            let flat = (p1 - p0).abs() <= 1
                && (q1 - q0).abs() <= 1
                && (p2 - p0).abs() <= 1
                && (q2 - q0).abs() <= 1
                && (p3 - p0).abs() <= 1
                && (q3 - q0).abs() <= 1;
            if !flat {
                let ps1 = p1 - 128;
                let ps0 = p0 - 128;
                let qs0 = q0 - 128;
                let qs1 = q1 - 128;
                let mut filt = if hev { signed_char(ps1 - qs1) } else { 0 };
                filt = signed_char(filt + 3 * (qs0 - ps0));
                let f1 = signed_char(filt + 4) >> 3;
                let f2 = signed_char(filt + 3) >> 3;
                dst[y * s + x] = (qs0 - f1 + 128).clamp(0, 255) as u8;
                dst[(y - 1) * s + x] = (ps0 + f2 + 128).clamp(0, 255) as u8;
                if !hev {
                    let outer = (f1 + 1) >> 1;
                    dst[(y + 1) * s + x] = (qs1 - outer + 128).clamp(0, 255) as u8;
                    dst[(y - 2) * s + x] = (ps1 + outer + 128).clamp(0, 255) as u8;
                }
            } else {
                dst[(y - 3) * s + x] = ((p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                dst[(y - 2) * s + x] = ((p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3) as u8;
                dst[(y - 1) * s + x] = ((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3) as u8;
                dst[y * s + x] = ((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3) as u8;
                dst[(y + 1) * s + x] = ((p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3) as u8;
                dst[(y + 2) * s + x] = ((p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3) as u8;
            }
        }
        y += 8;
    }
    dst
}

/// Exact CPU reference matching `shaders/idct8x8_add.wgsl` (`vp9rs_core::encoder::idct8x8_add`).
pub fn cpu_reference_idct8x8_add(dequant: &[i32], pred: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; pred.len()];
    for ((dq_blk, pred_blk), out_blk) in dequant
        .as_chunks::<64>()
        .0
        .iter()
        .zip(pred.as_chunks::<64>().0.iter())
        .zip(out.as_chunks_mut::<64>().0.iter_mut())
    {
        *out_blk = vp9rs_core::encoder::idct8x8_add(dq_blk, pred_blk);
    }
    out
}

/// Exact CPU reference matching `shaders/tx8x8_quant.wgsl` (`vp9rs_core::encoder::fdct8x8` + quant).
pub fn cpu_reference_tx8x8_quant(residuals: &[i32], q_idx: u8) -> Vec<i32> {
    assert!(q_idx > 0, "q_idx must be in 1..=255 for lossy GPU encoding");
    let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
    let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
    let dc_bias = dc_q >> 1;
    let ac_bias = (ac_q * 3) >> 3;
    let mut out = vec![0i32; residuals.len()];
    for (blk_in, blk_out) in residuals
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<64>().0.iter_mut())
    {
        let mut r16 = [0i16; 64];
        for i in 0..64 {
            r16[i] = blk_in[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
        let dct = vp9rs_core::encoder::fdct8x8(&r16);
        for i in 0..64 {
            let (q, bias) = if i == 0 {
                (dc_q, dc_bias)
            } else {
                (ac_q, ac_bias)
            };
            let c = dct[i];
            let mag = (c.abs() + bias) / q;
            blk_out[i] = if c < 0 { -mag } else { mag };
        }
    }
    out
}

/// Exact CPU reference matching `shaders/loopfilter_mask.wgsl`.
pub fn cpu_reference_lf_mask(
    plane: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    lim: u8,
    mblim: u16,
) -> Vec<u32> {
    let bx_count = (width / 8) as usize;
    let by_count = (height / 8) as usize;
    let s = stride as usize;
    let mut out = vec![0u32; bx_count * by_count];
    for by in 0..by_count {
        let y = by * 8;
        if y < 4 || y + 3 >= height as usize {
            continue;
        }
        for bx in 0..bx_count {
            let x0 = bx * 8;
            let mut mask = 0u32;
            for i in 0..8 {
                let x = x0 + i;
                let p3 = i32::from(plane[(y - 4) * s + x]);
                let p2 = i32::from(plane[(y - 3) * s + x]);
                let p1 = i32::from(plane[(y - 2) * s + x]);
                let p0 = i32::from(plane[(y - 1) * s + x]);
                let q0 = i32::from(plane[y * s + x]);
                let q1 = i32::from(plane[(y + 1) * s + x]);
                let q2 = i32::from(plane[(y + 2) * s + x]);
                let q3 = i32::from(plane[(y + 3) * s + x]);
                let ok = (p3 - p2).abs() <= i32::from(lim)
                    && (p2 - p1).abs() <= i32::from(lim)
                    && (p1 - p0).abs() <= i32::from(lim)
                    && (q3 - q2).abs() <= i32::from(lim)
                    && (q2 - q1).abs() <= i32::from(lim)
                    && (q1 - q0).abs() <= i32::from(lim)
                    && ((p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1)) <= i32::from(mblim);
                if ok {
                    mask |= 1 << i;
                }
            }
            out[by * bx_count + bx] = mask;
        }
    }
    out
}

/// Result of an 8x8 block motion search (`dy_px`, `dx_px`, `sad`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvCandidate {
    pub dy: i16,
    pub dx: i16,
    pub sad: u32,
}

impl MvCandidate {
    /// Unpacks a WGSL `vec2<u32>` output word (`dy | (dx << 16)`, `sad`).
    #[inline]
    pub const fn from_gpu_words(packed_mv: u32, sad: u32) -> Self {
        let dy = (packed_mv & 0xFFFF) as u16 as i16;
        let dx = ((packed_mv >> 16) & 0xFFFF) as u16 as i16;
        Self { dy, dx, sad }
    }
}

/// Configuration for GPU motion search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeConfig {
    /// Even-pel symmetric search radius in luma pixels (e.g. `8` or `16`).
    pub search_range: i32,
}

impl Default for MeConfig {
    fn default() -> Self {
        Self { search_range: 8 }
    }
}

/// Errors returned by `vp9rs-gpu` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuBackendError {
    InvalidDimensions(String),
    AdapterUnavailable,
    DeviceError(String),
    ReadbackError(String),
}

impl std::fmt::Display for GpuBackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimensions(msg) => write!(f, "invalid dimensions: {msg}"),
            Self::AdapterUnavailable => write!(f, "no compatible wgpu adapter found"),
            Self::DeviceError(msg) => write!(f, "wgpu device error: {msg}"),
            Self::ReadbackError(msg) => write!(f, "wgpu readback error: {msg}"),
        }
    }
}

impl std::error::Error for GpuBackendError {}

/// Packs a byte slice (length padded to a multiple of 4) into little-endian `u32` words.
pub fn pack_bytes_u32(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.len().div_ceil(4);
    let mut out = Vec::with_capacity(words);
    for chunk in bytes.chunks(4) {
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        out.push(u32::from_le_bytes(buf));
    }
    out
}

/// Validates that dimensions are non-zero multiples of 8 and stride is a multiple of 4.
pub fn validate_me_inputs(
    cur_y: &[u8],
    ref_y: &[u8],
    width: u32,
    height: u32,
    stride: u32,
) -> Result<(), GpuBackendError> {
    if width == 0 || height == 0 || !width.is_multiple_of(8) || !height.is_multiple_of(8) {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of 8"
        )));
    }
    if stride < width || !stride.is_multiple_of(4) {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "stride ({stride}) must be >= width ({width}) and a multiple of 4"
        )));
    }
    let needed = (stride as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| GpuBackendError::InvalidDimensions("plane byte size overflow".to_owned()))?;
    if cur_y.len() < needed || ref_y.len() < needed {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "plane buffers too small: need {needed} bytes"
        )));
    }
    Ok(())
}

/// Exact CPU reference matching `shaders/me_sad.wgsl` for bit-exact GPU parity tests.
pub fn cpu_reference_me_grid(
    cur_y: &[u8],
    ref_y: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    cfg: MeConfig,
) -> Result<Vec<MvCandidate>, GpuBackendError> {
    validate_me_inputs(cur_y, ref_y, width, height, stride)?;
    let bx_count = (width / 8) as usize;
    let by_count = (height / 8) as usize;
    let s = stride as usize;
    let max_x = width as i32 - 8;
    let max_y = height as i32 - 8;
    let r = cfg.search_range.clamp(0, 128) & !1;
    let mut out = Vec::with_capacity(bx_count * by_count);

    let sad_8x8 = |x0: usize, y0: usize, rx0: usize, ry0: usize| -> u32 {
        let mut sad = 0u32;
        for row in 0..8 {
            let co = (y0 + row) * s + x0;
            let ro = (ry0 + row) * s + rx0;
            for col in 0..8 {
                sad += u32::from(cur_y[co + col].abs_diff(ref_y[ro + col]));
            }
        }
        sad
    };

    for by in 0..by_count {
        let y0 = by * 8;
        for bx in 0..bx_count {
            let x0 = bx * 8;
            let mut best_sad = sad_8x8(x0, y0, x0, y0);
            let mut best_dy = 0i32;
            let mut best_dx = 0i32;
            if best_sad > 0 {
                let mut dy = -r;
                while dy <= r {
                    let ry = y0 as i32 + dy;
                    if ry >= 0 && ry <= max_y {
                        let mut dx = -r;
                        while dx <= r {
                            if dy != 0 || dx != 0 {
                                let rx = x0 as i32 + dx;
                                if rx >= 0 && rx <= max_x {
                                    let val = sad_8x8(x0, y0, rx as usize, ry as usize);
                                    if val < best_sad {
                                        best_sad = val;
                                        best_dy = dy;
                                        best_dx = dx;
                                    }
                                }
                            }
                            dx += 2;
                        }
                    }
                    dy += 2;
                }
            }
            out.push(MvCandidate {
                dy: best_dy as i16,
                dx: best_dx as i16,
                sad: best_sad,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_unpack_mv_candidate() {
        let dy: i16 = -6;
        let dx: i16 = 14;
        let word = (u32::from(dy as u16)) | (u32::from(dx as u16) << 16);
        let mv = MvCandidate::from_gpu_words(word, 123);
        assert_eq!(
            mv,
            MvCandidate {
                dy: -6,
                dx: 14,
                sad: 123
            }
        );
    }

    #[test]
    fn cpu_reference_me_recovers_exact_shift() {
        let w = 32u32;
        let h = 32u32;
        let mut ref_y = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                ref_y[(y * w + x) as usize] = ((x * 7 + y * 13) & 0xFF) as u8;
            }
        }
        let mut cur_y = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let sy = (y as i32 + 2).clamp(0, h as i32 - 1) as u32;
                let sx = (x as i32 - 4).clamp(0, w as i32 - 1) as u32;
                cur_y[(y * w + x) as usize] = ref_y[(sy * w + sx) as usize];
            }
        }
        let mvs = cpu_reference_me_grid(&cur_y, &ref_y, w, h, w, MeConfig { search_range: 8 })
            .expect("me grid");
        assert_eq!(mvs.len(), 16);
        // Interior block (bx=1, by=1) must recover exact shift (dy=+2, dx=-4, sad=0).
        assert_eq!(
            mvs[5],
            MvCandidate {
                dy: 2,
                dx: -4,
                sad: 0
            }
        );
    }

    #[test]
    fn pack_bytes_u32_le_matches_shader_layout() {
        let bytes = [0x11u8, 0x22, 0x33, 0x44, 0xAA, 0xBB];
        let words = pack_bytes_u32(&bytes);
        assert_eq!(words, vec![0x4433_2211, 0x0000_BBAA]);
    }
}

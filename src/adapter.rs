//! Direct adapter from GPU sparse VRAM output + chroma UV coefficients to
//! `vp9rs_core::backend::PackedFrameAnalysis` (bypassing `CpuAnalysisBackend`).

use vp9rs_core::backend::{BlockDecision, FrameAnalysis, PackedFrameAnalysis};
use vp9rs_core::encoder::LossyConfig;

use crate::{GpuBackendError, MvCandidate};

/// Borrowed view over a GPU sparse 8x8 luma analysis frame.
#[derive(Debug, Clone, Copy)]
pub struct SparseLumaFrame<'a> {
    /// One motion vector candidate per 8x8 luma block (`(width / 8) * (height / 8)`).
    pub mvs: &'a [MvCandidate],
    /// Total non-zero coefficients produced by the GPU pass.
    pub total_nz: u32,
    /// `(linear_coeff_idx, qcoeff)` pairs where `linear_coeff_idx = blk * 64 + k`.
    pub entries: &'a [(u32, i32)],
}

/// Borrowed flat 8x8 quantized chroma UV coefficient planes produced by `tx8x8_quant.wgsl`.
///
/// Layout: `(width / 16) * (height / 16)` blocks of 64 `i32` coefficients in raster order.
#[derive(Debug, Clone, Copy)]
pub struct ChromaUvCoeffs<'a> {
    pub u_8: &'a [i32],
    pub v_8: &'a [i32],
}

/// Default `LossyConfig` matching the GPU 8x8 fixed-partition (`adaptive_split = false`) path.
///
/// `loop_filter_level` is forced to `0` until the GPU loop filter pass is wired into the
/// closed-loop VRAM reconstruction buffers, preventing encoder/decoder reference drift.
#[must_use]
pub fn gpu_lossy_config(q_idx: u8, is_keyframe: bool) -> LossyConfig {
    let mut cfg = LossyConfig::new(q_idx);
    cfg.tx_8x8 = true;
    cfg.tx_16x16 = false;
    cfg.tx_32x32 = false;
    cfg.tx_select = false;
    cfg.intra_modes = false;
    cfg.adaptive_split = false;
    cfg.loop_filter_level = 0;
    cfg.inter_me = !is_keyframe;
    cfg
}

/// Reusable host-side scratch buffers for zero-allocation-per-frame GPU-to-CPU analysis adaptation.
#[derive(Debug, Default)]
pub struct AdapterScratch {
    y_grid: Vec<[i32; 64]>,
    leaf_y: Vec<[i32; 64]>,
    leaf_u: Vec<[i32; 64]>,
    leaf_v: Vec<[i32; 64]>,
}

impl AdapterScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Computes VP9 `adaptive_split` decisions (`64->32->16`) directly from the GPU 8x8 MV/SAD grid.
///
/// Returns `(splits, leaf_origins)` where:
/// - `splits` matches `vp9rs_core::backend::FrameAnalysis::splits` preorder traversal
///   (only pushed when `has_rows && has_cols && bs_mi >= 4`).
/// - `leaf_origins` has length `(width / 8) * (height / 8)`, packing `leaf_bx | (leaf_by << 16)`
///   so GPU residual/IDCT shaders can snap every 8x8 block to its exact leaf block's MV.
pub fn compute_adaptive_splits_from_mvs(
    width: u32,
    height: u32,
    mvs: &[MvCandidate],
) -> Result<(Vec<bool>, Vec<u32>), GpuBackendError> {
    if width == 0 || height == 0 || !width.is_multiple_of(8) || !height.is_multiple_of(8) {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of 8"
        )));
    }
    let mi_cols = (width / 8) as usize;
    let mi_rows = (height / 8) as usize;
    let total_blocks = mi_cols * mi_rows;
    if mvs.len() < total_blocks {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "mvs too small: got {}, need {total_blocks}",
            mvs.len()
        )));
    }

    let mut splits = Vec::new();
    let mut leaf_origins = vec![0u32; total_blocks];
    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);

    #[allow(clippy::too_many_arguments)]
    fn walk_split(
        mi_row: usize,
        mi_col: usize,
        bs_mi: usize,
        mi_cols: usize,
        mi_rows: usize,
        mvs: &[MvCandidate],
        splits: &mut Vec<bool>,
        leaf_origins: &mut [u32],
    ) {
        if mi_row >= mi_rows || mi_col >= mi_cols {
            return;
        }
        let half = bs_mi >> 1;
        let has_rows = mi_row + half < mi_rows;
        let has_cols = mi_col + half < mi_cols;
        let overhangs = mi_row + bs_mi > mi_rows || mi_col + bs_mi > mi_cols;

        let do_split = if bs_mi == 1 {
            false
        } else if !(has_rows && has_cols) {
            true
        } else if bs_mi >= 4 {
            let s = if overhangs {
                true
            } else {
                let mut max_q = 0u64;
                let mut min_q = u64::MAX;
                for qi in 0..4usize {
                    let qr = mi_row + (qi >> 1) * half;
                    let qc = mi_col + (qi & 1) * half;
                    let mut sum = 0u64;
                    for r in qr..(qr + half) {
                        let off = r * mi_cols;
                        for c in qc..(qc + half) {
                            sum += u64::from(mvs[off + c].sad);
                        }
                    }
                    max_q = max_q.max(sum);
                    min_q = min_q.min(sum);
                }
                let q_pixels = (half * half * 64) as u64;
                let thresh = q_pixels * 3;
                let high_thresh = q_pixels * 10;
                (max_q >= thresh && (min_q == 0 || min_q * 4 < max_q))
                    || (max_q >= high_thresh && max_q > min_q * 2)
            };
            splits.push(s);
            s
        } else {
            overhangs
        };

        if do_split {
            walk_split(
                mi_row,
                mi_col,
                half,
                mi_cols,
                mi_rows,
                mvs,
                splits,
                leaf_origins,
            );
            walk_split(
                mi_row,
                mi_col + half,
                half,
                mi_cols,
                mi_rows,
                mvs,
                splits,
                leaf_origins,
            );
            walk_split(
                mi_row + half,
                mi_col,
                half,
                mi_cols,
                mi_rows,
                mvs,
                splits,
                leaf_origins,
            );
            walk_split(
                mi_row + half,
                mi_col + half,
                half,
                mi_cols,
                mi_rows,
                mvs,
                splits,
                leaf_origins,
            );
            return;
        }

        let max_r = (mi_row + bs_mi).min(mi_rows);
        let max_c = (mi_col + bs_mi).min(mi_cols);
        // Majority/mode vote across all 8x8 blocks in this leaf with a ZERO_MV bias
        // (tie-break toward (0,0) and lowest SAD) using a compact stack table
        // (zero heap alloc; typically 1-4 unique MVs per leaf).
        let mut unique = [(0i16, 0i16, 0u32, u32::MAX, 0u32); 64]; // (dy, dx, votes, min_sad, origin)
        let mut unique_len = 0usize;
        for r in mi_row..max_r {
            let off = r * mi_cols;
            for c in mi_col..max_c {
                let cand = mvs[off + c];
                let origin = (c as u32) | ((r as u32) << 16);
                let mut found = false;
                for entry in &mut unique[..unique_len] {
                    if entry.0 == cand.dy && entry.1 == cand.dx {
                        entry.2 += 1;
                        if cand.sad < entry.3 {
                            entry.3 = cand.sad;
                            entry.4 = origin;
                        }
                        found = true;
                        break;
                    }
                }
                if !found && unique_len < unique.len() {
                    unique[unique_len] = (cand.dy, cand.dx, 1, cand.sad, origin);
                    unique_len += 1;
                }
            }
        }
        let mut best_score: u32 = 0;
        let mut best_is_zero = false;
        let mut best_sad = u32::MAX;
        let mut best_origin = (mi_col as u32) | ((mi_row as u32) << 16);
        for &(dy, dx, votes, sad, origin) in &unique[..unique_len] {
            let is_zero = dy == 0 && dx == 0;
            // Slight ZERO_MV preference matches VP9's cheaper ZEROMV signaling.
            let score = votes + u32::from(is_zero) * 2;
            let better = score > best_score
                || (score == best_score && is_zero && !best_is_zero)
                || (score == best_score && is_zero == best_is_zero && sad < best_sad);
            if better {
                best_score = score;
                best_is_zero = is_zero;
                best_sad = sad;
                best_origin = origin;
            }
        }
        for r in mi_row..max_r {
            let off = r * mi_cols;
            for c in mi_col..max_c {
                leaf_origins[off + c] = best_origin;
            }
        }
    }

    for sb_row in 0..sb_rows {
        for sb_col in 0..sb_cols {
            walk_split(
                sb_row * 8,
                sb_col * 8,
                8,
                mi_cols,
                mi_rows,
                mvs,
                &mut splits,
                &mut leaf_origins,
            );
        }
    }

    Ok((splits, leaf_origins))
}

/// Converts a GPU [`SparseLumaFrame`] and optional [`ChromaUvCoeffs`] directly into a validated
/// [`FrameAnalysis`] using reusable [`AdapterScratch`] buffers (no `V9CB` pack/unpack roundtrip
/// and no per-frame `8.3 MB` luma grid allocation).
pub fn sparse_gpu_to_frame_analysis_with_scratch(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
    scratch: &mut AdapterScratch,
) -> Result<FrameAnalysis, GpuBackendError> {
    sparse_gpu_to_frame_analysis_inner(
        width,
        height,
        is_keyframe,
        q_idx,
        luma,
        chroma,
        None,
        None,
        false,
        scratch,
    )
}

/// Adaptive-partition variant of [`sparse_gpu_to_frame_analysis_with_scratch`].
///
/// Consumes `splits` and `leaf_origins` (produced by [`compute_adaptive_splits_from_mvs`]) and sets
/// `cfg.adaptive_split = true`, matching `vp9rs-core`'s `64->32->16` partition traversal.
#[allow(clippy::too_many_arguments)]
pub fn sparse_gpu_to_frame_analysis_adaptive_with_scratch(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
    splits: &[bool],
    leaf_origins: &[u32],
    scratch: &mut AdapterScratch,
) -> Result<FrameAnalysis, GpuBackendError> {
    sparse_gpu_to_frame_analysis_inner(
        width,
        height,
        is_keyframe,
        q_idx,
        luma,
        chroma,
        Some(splits),
        Some(leaf_origins),
        false,
        scratch,
    )
}

/// Sub-pixel variant of [`sparse_gpu_to_frame_analysis_adaptive_with_scratch`].
///
/// Expects `luma.mvs` in `1/8`-pel units (from `subpel_me.wgsl`, always even / quarter-pel)
/// and scales them to `TileEncoder`'s `1/16`-pel Q4 units (`* 2`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
    splits: &[bool],
    leaf_origins: &[u32],
    scratch: &mut AdapterScratch,
) -> Result<FrameAnalysis, GpuBackendError> {
    sparse_gpu_to_frame_analysis_inner(
        width,
        height,
        is_keyframe,
        q_idx,
        luma,
        chroma,
        Some(splits),
        Some(leaf_origins),
        true,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn sparse_gpu_to_frame_analysis_inner(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
    adaptive_splits: Option<&[bool]>,
    leaf_origins: Option<&[u32]>,
    subpel_mv: bool,
    scratch: &mut AdapterScratch,
) -> Result<FrameAnalysis, GpuBackendError> {
    if width == 0 || height == 0 || !width.is_multiple_of(8) || !height.is_multiple_of(8) {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "width ({width}) and height ({height}) must be non-zero multiples of 8"
        )));
    }
    if width > 4096 {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "width ({width}) exceeds single-tile VP9 limit of 4096"
        )));
    }
    if q_idx == 0 {
        return Err(GpuBackendError::InvalidDimensions(
            "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
        ));
    }

    let mi_cols = (width / 8) as usize;
    let mi_rows = (height / 8) as usize;
    let total_y_blocks = mi_cols * mi_rows;

    if !is_keyframe && luma.mvs.len() < total_y_blocks {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "luma.mvs too small: got {}, need {total_y_blocks}",
            luma.mvs.len()
        )));
    }
    if luma.total_nz as usize > luma.entries.len() {
        return Err(GpuBackendError::ReadbackError(format!(
            "sparse GPU output overflowed: total_nz={} > entries.len()={}",
            luma.total_nz,
            luma.entries.len()
        )));
    }

    let uv_bx_count = (width / 16) as usize;
    let uv_by_count = (height / 16) as usize;
    let needed_uv = uv_bx_count * uv_by_count * 64;
    if let Some(uv) = chroma {
        if uv.u_8.len() < needed_uv || uv.v_8.len() < needed_uv {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "chroma UV coeff slices too small: need {needed_uv} i32s each"
            )));
        }
    }

    // Reuse and clear only the grid needed for this frame.
    if scratch.y_grid.len() != total_y_blocks {
        scratch.y_grid.resize(total_y_blocks, [0i32; 64]);
    }
    let active_entries = &luma.entries[..(luma.total_nz as usize).min(luma.entries.len())];
    for (i, &(linear_idx, qcoeff)) in active_entries.iter().enumerate() {
        if qcoeff == 0 {
            continue;
        }
        let blk = (linear_idx / 64) as usize;
        let k = (linear_idx % 64) as usize;
        if blk >= total_y_blocks {
            // Reset entries already written before returning error.
            for &(prev_idx, prev_q) in &active_entries[..i] {
                if prev_q != 0 {
                    scratch.y_grid[(prev_idx / 64) as usize][(prev_idx % 64) as usize] = 0;
                }
            }
            return Err(GpuBackendError::InvalidDimensions(format!(
                "sparse luma block index out of range: blk={blk} >= total_y_blocks={total_y_blocks}"
            )));
        }
        scratch.y_grid[blk][k] = qcoeff;
    }

    let mut cfg = gpu_lossy_config(q_idx, is_keyframe);
    cfg.adaptive_split = adaptive_splits.is_some();
    cfg.subpel_me = subpel_mv;
    let est_leaves = if let Some(s) = adaptive_splits {
        (s.len() * 3).max(total_y_blocks / 16).min(total_y_blocks)
    } else {
        (mi_cols.div_ceil(8) * mi_rows.div_ceil(8)).max(1)
    };
    let mut analysis = FrameAnalysis {
        width,
        height,
        is_keyframe,
        cfg,
        mi_cols,
        mi_rows,
        splits: adaptive_splits.map(<[bool]>::to_vec).unwrap_or_default(),
        blocks: Vec::with_capacity(est_leaves),
        y_coeffs_32: Vec::new(),
        u_coeffs_32: Vec::new(),
        v_coeffs_32: Vec::new(),
        y_coeffs_16: Vec::new(),
        u_coeffs_16: Vec::new(),
        v_coeffs_16: Vec::new(),
        y_coeffs_8: Vec::with_capacity(total_y_blocks),
        u_coeffs_8: Vec::with_capacity(if chroma.is_some() {
            uv_bx_count * uv_by_count
        } else {
            0
        }),
        v_coeffs_8: Vec::with_capacity(if chroma.is_some() {
            uv_bx_count * uv_by_count
        } else {
            0
        }),
        y_coeffs_4: Vec::new(),
        u_coeffs_4: Vec::new(),
        v_coeffs_4: Vec::new(),
    };

    let sb_cols = mi_cols.div_ceil(8);
    let sb_rows = mi_rows.div_ceil(8);
    if scratch.leaf_y.capacity() < 64 {
        scratch.leaf_y.reserve(64);
    }
    if scratch.leaf_u.capacity() < 16 {
        scratch.leaf_u.reserve(16);
    }
    if scratch.leaf_v.capacity() < 16 {
        scratch.leaf_v.reserve(16);
    }

    let mut split_idx = 0usize;
    let mut walk_res: Result<(), GpuBackendError> = Ok(());
    'outer: for sb_row in 0..sb_rows {
        for sb_col in 0..sb_cols {
            if let Err(e) = walk_partition(
                sb_row * 8,
                sb_col * 8,
                8,
                mi_cols,
                mi_rows,
                uv_bx_count,
                uv_by_count,
                is_keyframe,
                luma.mvs,
                &scratch.y_grid,
                chroma,
                adaptive_splits,
                leaf_origins,
                subpel_mv,
                &mut split_idx,
                &mut scratch.leaf_y,
                &mut scratch.leaf_u,
                &mut scratch.leaf_v,
                &mut analysis,
            ) {
                walk_res = Err(e);
                break 'outer;
            }
        }
    }

    // Sparse reset: ALWAYS clear touched blocks even if walk_partition returned Err.
    for &(linear_idx, qcoeff) in active_entries {
        if qcoeff == 0 {
            continue;
        }
        let blk = (linear_idx / 64) as usize;
        let k = (linear_idx % 64) as usize;
        if blk < total_y_blocks {
            scratch.y_grid[blk][k] = 0;
        }
    }
    walk_res?;

    analysis
        .validate()
        .map_err(|e| GpuBackendError::InvalidDimensions(format!("FrameAnalysis invalid: {e}")))?;

    Ok(analysis)
}

/// Converts a GPU [`SparseLumaFrame`] and optional [`ChromaUvCoeffs`] directly into a validated
/// [`FrameAnalysis`] ready for [`vp9rs_core::backend::encode_from_analysis`].
pub fn sparse_gpu_to_frame_analysis(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
) -> Result<FrameAnalysis, GpuBackendError> {
    let mut scratch = AdapterScratch::new();
    sparse_gpu_to_frame_analysis_with_scratch(
        width,
        height,
        is_keyframe,
        q_idx,
        luma,
        chroma,
        &mut scratch,
    )
}

/// Converts a GPU [`SparseLumaFrame`] and optional [`ChromaUvCoeffs`] into a validated
/// [`PackedFrameAnalysis`] ready for [`vp9rs_core::backend::encode_from_packed_analysis`].
///
/// This bypasses `CpuAnalysisBackend` completely: block partition traversal mirrors
/// `vp9rs-core`'s `TileEncoder::encode_partition` for `adaptive_split = false`,
/// converting GPU integer-pel MVs into Q4 (`1/16`-pel) units and emitting sparse
/// `V9CB` coefficient streams in the exact order expected by `encode_frame_from_cache`.
pub fn sparse_gpu_to_packed_analysis(
    width: u32,
    height: u32,
    is_keyframe: bool,
    q_idx: u8,
    luma: &SparseLumaFrame<'_>,
    chroma: Option<ChromaUvCoeffs<'_>>,
) -> Result<PackedFrameAnalysis, GpuBackendError> {
    let analysis = sparse_gpu_to_frame_analysis(width, height, is_keyframe, q_idx, luma, chroma)?;
    Ok(PackedFrameAnalysis::from_analysis(&analysis))
}

#[allow(clippy::too_many_arguments)]
fn walk_partition(
    mi_row: usize,
    mi_col: usize,
    bs_mi: usize,
    mi_cols: usize,
    mi_rows: usize,
    uv_bx_count: usize,
    uv_by_count: usize,
    is_keyframe: bool,
    mvs: &[MvCandidate],
    y_grid: &[[i32; 64]],
    chroma: Option<ChromaUvCoeffs<'_>>,
    adaptive_splits: Option<&[bool]>,
    leaf_origins: Option<&[u32]>,
    subpel_mv: bool,
    split_idx: &mut usize,
    leaf_y: &mut Vec<[i32; 64]>,
    leaf_u: &mut Vec<[i32; 64]>,
    leaf_v: &mut Vec<[i32; 64]>,
    out: &mut FrameAnalysis,
) -> Result<(), GpuBackendError> {
    if mi_row >= mi_rows || mi_col >= mi_cols {
        return Ok(());
    }

    let half = bs_mi >> 1;
    let has_rows = mi_row + half < mi_rows;
    let has_cols = mi_col + half < mi_cols;
    let overhangs = mi_row + bs_mi > mi_rows || mi_col + bs_mi > mi_cols;

    // Mirror TileEncoder::encode_partition (VP9 spec 6.4.6):
    // - Edge blocks where !(has_rows && has_cols) always split when bs_mi > 1.
    // - When adaptive_splits is Some, consume split decisions for bs_mi >= 4 interior blocks.
    let do_split = if bs_mi == 1 {
        false
    } else if !(has_rows && has_cols) {
        true
    } else if let Some(sp) = adaptive_splits {
        if bs_mi >= 4 {
            let Some(&s) = sp.get(*split_idx) else {
                return Err(GpuBackendError::InvalidDimensions(format!(
                    "adaptive_splits truncated at index {}",
                    *split_idx
                )));
            };
            *split_idx += 1;
            s
        } else {
            overhangs
        }
    } else {
        overhangs
    };
    if do_split {
        walk_partition(
            mi_row,
            mi_col,
            half,
            mi_cols,
            mi_rows,
            uv_bx_count,
            uv_by_count,
            is_keyframe,
            mvs,
            y_grid,
            chroma,
            adaptive_splits,
            leaf_origins,
            subpel_mv,
            split_idx,
            leaf_y,
            leaf_u,
            leaf_v,
            out,
        )?;
        walk_partition(
            mi_row,
            mi_col + half,
            half,
            mi_cols,
            mi_rows,
            uv_bx_count,
            uv_by_count,
            is_keyframe,
            mvs,
            y_grid,
            chroma,
            adaptive_splits,
            leaf_origins,
            subpel_mv,
            split_idx,
            leaf_y,
            leaf_u,
            leaf_v,
            out,
        )?;
        walk_partition(
            mi_row + half,
            mi_col,
            half,
            mi_cols,
            mi_rows,
            uv_bx_count,
            uv_by_count,
            is_keyframe,
            mvs,
            y_grid,
            chroma,
            adaptive_splits,
            leaf_origins,
            subpel_mv,
            split_idx,
            leaf_y,
            leaf_u,
            leaf_v,
            out,
        )?;
        walk_partition(
            mi_row + half,
            mi_col + half,
            half,
            mi_cols,
            mi_rows,
            uv_bx_count,
            uv_by_count,
            is_keyframe,
            mvs,
            y_grid,
            chroma,
            adaptive_splits,
            leaf_origins,
            subpel_mv,
            split_idx,
            leaf_y,
            leaf_u,
            leaf_v,
            out,
        )?;
        return Ok(());
    }

    // Leaf block covering `y_w8 x y_h8` 8x8 luma blocks.
    let y_w8 = (mi_cols - mi_col).min(bs_mi);
    let y_h8 = (mi_rows - mi_row).min(bs_mi);

    let (mv_y_q8, mv_x_q8) = if is_keyframe {
        (0, 0)
    } else {
        let mv = if let Some(origins) = leaf_origins {
            let idx = mi_row * mi_cols + mi_col;
            let &origin = origins.get(idx).ok_or_else(|| {
                GpuBackendError::InvalidDimensions(format!(
                    "leaf_origins truncated at index {idx} (len={})",
                    origins.len()
                ))
            })?;
            let lbx = (origin & 0xFFFF) as usize;
            let lby = (origin >> 16) as usize;
            let mv_idx = lby
                .checked_mul(mi_cols)
                .and_then(|r| r.checked_add(lbx))
                .ok_or_else(|| {
                    GpuBackendError::InvalidDimensions("leaf origin MV overflow".into())
                })?;
            *mvs.get(mv_idx).ok_or_else(|| {
                GpuBackendError::InvalidDimensions(format!(
                    "leaf origin MV out of bounds: ({lbx},{lby}) idx={mv_idx} len={}",
                    mvs.len()
                ))
            })?
        } else {
            let idx = mi_row * mi_cols + mi_col;
            *mvs.get(idx).ok_or_else(|| {
                GpuBackendError::InvalidDimensions(format!(
                    "mvs truncated at index {idx} (len={})",
                    mvs.len()
                ))
            })?
        };
        // vp9rs-core TileEncoder expects Q4 (1/16-pel) units in mv_y_q8/mv_x_q8.
        let scale = if subpel_mv { 2 } else { 16 };
        (i32::from(mv.dy) * scale, i32::from(mv.dx) * scale)
    };

    leaf_y.clear();
    let mut nz_y = false;
    for by in 0..y_h8 {
        let row_off = (mi_row + by) * mi_cols;
        for bx in 0..y_w8 {
            let blk = y_grid[row_off + mi_col + bx];
            if !nz_y && blk.iter().any(|&c| c != 0) {
                nz_y = true;
            }
            leaf_y.push(blk);
        }
    }

    let use_uv_8 = bs_mi >= 2;
    let mut nz_u = false;
    let mut nz_v = false;
    leaf_u.clear();
    leaf_v.clear();

    if use_uv_8 {
        let uv_w8 = y_w8 / 2;
        let uv_h8 = y_h8 / 2;
        let uv_r0 = mi_row / 2;
        let uv_c0 = mi_col / 2;
        for by in 0..uv_h8 {
            for bx in 0..uv_w8 {
                let uy = uv_r0 + by;
                let ux = uv_c0 + bx;
                let mut ub = [0i32; 64];
                let mut vb = [0i32; 64];
                if let Some(uv) = chroma {
                    if uy < uv_by_count && ux < uv_bx_count {
                        let base = (uy * uv_bx_count + ux) * 64;
                        ub.copy_from_slice(&uv.u_8[base..base + 64]);
                        vb.copy_from_slice(&uv.v_8[base..base + 64]);
                    }
                }
                if !nz_u && ub.iter().any(|&c| c != 0) {
                    nz_u = true;
                }
                if !nz_v && vb.iter().any(|&c| c != 0) {
                    nz_v = true;
                }
                leaf_u.push(ub);
                leaf_v.push(vb);
            }
        }
    }

    out.blocks.push(BlockDecision {
        mv_y_q8,
        mv_x_q8,
        nz_y,
        nz_u,
        nz_v,
        has_inter_ref: false,
        tx_32: false,
        y_mode: 0,
        uv_mode: 0,
        is_intra: false,
    });

    if nz_y || nz_u || nz_v {
        out.y_coeffs_8.extend_from_slice(leaf_y);
        if use_uv_8 {
            out.u_coeffs_8.extend_from_slice(leaf_u);
            out.v_coeffs_8.extend_from_slice(leaf_v);
        } else {
            let uv_blocks_w = y_w8.max(1);
            let uv_blocks_h = y_h8.max(1);
            for _ in 0..(uv_blocks_w * uv_blocks_h) {
                out.u_coeffs_4.push([0i32; 16]);
                out.v_coeffs_4.push([0i32; 16]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vp9rs_core::backend::encode_from_packed_analysis;
    use vp9rs_core::webm::{mux_webm_vp9, WebmFrame};

    #[test]
    fn adapter_encodes_1080p_key_and_inter_without_cpu_backend() {
        let (w, h) = (1920u32, 1080u32);
        let mi_cols = (w / 8) as usize;
        let mi_rows = (h / 8) as usize;
        let mvs = vec![
            MvCandidate {
                dy: 2,
                dx: -4,
                sad: 12
            };
            mi_cols * mi_rows
        ];
        let uv_len = ((w / 16) * (h / 16) * 64) as usize;
        let mut u_8 = vec![0i32; uv_len];
        let mut v_8 = vec![0i32; uv_len];
        u_8[0] = 3;
        v_8[64] = -2;

        // Non-zero DC coefficients on a couple of blocks including bottom overhang row.
        let last_blk = (mi_rows - 1) * mi_cols + (mi_cols - 1);
        let entries = vec![(0u32, 7i32), (65u32, -3i32), ((last_blk * 64) as u32, 4i32)];
        let luma = SparseLumaFrame {
            mvs: &mvs,
            total_nz: entries.len() as u32,
            entries: &entries,
        };
        let chroma = ChromaUvCoeffs {
            u_8: &u_8,
            v_8: &v_8,
        };

        let kf_packed = sparse_gpu_to_packed_analysis(w, h, true, 96, &luma, Some(chroma))
            .expect("keyframe adapter");
        let pf_packed = sparse_gpu_to_packed_analysis(w, h, false, 96, &luma, Some(chroma))
            .expect("inter adapter");

        let kf_pkt = encode_from_packed_analysis(&kf_packed).expect("encode keyframe");
        let pf_pkt = encode_from_packed_analysis(&pf_packed).expect("encode inter");
        assert!(!kf_pkt.is_empty());
        assert!(!pf_pkt.is_empty());

        let webm = mux_webm_vp9(
            w,
            h,
            30,
            1,
            false,
            &[
                WebmFrame {
                    is_keyframe: true,
                    timestamp_ms: 0,
                    color: kf_pkt,
                    alpha: None,
                },
                WebmFrame {
                    is_keyframe: false,
                    timestamp_ms: 33,
                    color: pf_pkt,
                    alpha: None,
                },
            ],
        )
        .expect("mux webm");
        assert!(webm.len() > 200);
    }

    #[test]
    fn adapter_rejects_sparse_overflow() {
        let mvs = vec![
            MvCandidate {
                dy: 0,
                dx: 0,
                sad: 0
            };
            16
        ];
        let luma = SparseLumaFrame {
            mvs: &mvs,
            total_nz: 5,
            entries: &[(0, 1)],
        };
        let err = sparse_gpu_to_packed_analysis(32, 32, false, 96, &luma, None).unwrap_err();
        assert!(matches!(err, GpuBackendError::ReadbackError(_)));
    }

    #[test]
    fn compute_adaptive_splits_from_mvs_1080p() {
        let (w, h) = (1920u32, 1080u32);
        let mi_cols = (w / 8) as usize;
        let mi_rows = (h / 8) as usize;
        let mut mvs = vec![
            MvCandidate {
                dy: 0,
                dx: 0,
                sad: 0
            };
            mi_cols * mi_rows
        ];
        // Trigger localized motion inside the top-left 64x64 superblock (first 16x16 quadrant).
        mvs[0].sad = 2000;
        mvs[1].sad = 2000;
        mvs[mi_cols].sad = 2000;
        mvs[mi_cols + 1].sad = 2000;
        let (splits, origins) = compute_adaptive_splits_from_mvs(w, h, &mvs).expect("splits");
        assert_eq!(origins.len(), mi_cols * mi_rows);
        assert!(
            splits[0],
            "top-left 64x64 SB must split on localized motion"
        );
        // Block (bx=4, by=0) is inside the right 32x32 quadrant, so its origin is (4, 0).
        assert_eq!(origins[4], 4);
        // Bottom overhang row (by=134) is populated and non-zero.
        assert_ne!(origins[134 * mi_cols + 200], 0);

        // Encode through vp9rs_core::backend::encode_from_analysis with adaptive_split = true.
        let mut scratch = AdapterScratch::new();
        let luma = SparseLumaFrame {
            mvs: &mvs,
            total_nz: 1,
            entries: &[(0, 5)],
        };
        let analysis = sparse_gpu_to_frame_analysis_adaptive_with_scratch(
            w,
            h,
            false,
            96,
            &luma,
            None,
            &splits,
            &origins,
            &mut scratch,
        )
        .expect("adaptive frame analysis");
        assert!(analysis.cfg.adaptive_split);
        let pkt = vp9rs_core::backend::encode_from_analysis(&analysis).expect("encode adaptive");
        assert!(!pkt.is_empty());
    }

    #[test]
    fn adapter_rejects_truncated_splits_and_leaf_origins_without_dirtying_scratch() {
        let (w, h) = (64u32, 64u32);
        let mvs = vec![MvCandidate::from_gpu_words(0, 0); 64];
        let entries = vec![(0u32, 12i32)];
        let luma = SparseLumaFrame {
            mvs: &mvs,
            total_nz: 1,
            entries: &entries,
        };
        let mut scratch = AdapterScratch::new();
        // Truncated adaptive_splits: root splits (true) but no child split decisions.
        let res = sparse_gpu_to_frame_analysis_adaptive_with_scratch(
            w,
            h,
            false,
            96,
            &luma,
            None,
            &[true],
            &vec![0u32; 64],
            &mut scratch,
        );
        assert!(res.is_err());
        assert_eq!(scratch.y_grid[0][0], 0, "y_grid must be reset on Err");

        // Truncated leaf_origins.
        let res2 = sparse_gpu_to_frame_analysis_adaptive_with_scratch(
            w,
            h,
            false,
            96,
            &luma,
            None,
            &[false],
            &[],
            &mut scratch,
        );
        assert!(res2.is_err());
        assert_eq!(scratch.y_grid[0][0], 0, "y_grid must be reset on Err");
    }
}

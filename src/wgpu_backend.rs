//! `wgpu` compute execution backend for `vp9rs-gpu` with persistent buffer reuse.

use crate::{
    validate_me_inputs, GpuBackendError, MeConfig, MvCandidate, IDCT8X8_ADD_WGSL,
    LOOPFILTER_APPLY_VERT_WGSL, LOOPFILTER_APPLY_WGSL, LOOPFILTER_MASK_WGSL, ME_SAD_WGSL,
    RESIDUAL_TX8X8_QUANT_SPARSE_WGSL, RESIDUAL_TX8X8_QUANT_WGSL, TX8X8_QUANT_WGSL,
    VRAM_FULL_8X8_WGSL,
};
use std::borrow::Cow;
use wgpu::util::DeviceExt;

struct MeScratch {
    width: u32,
    height: u32,
    stride: u32,
    params_buf: wgpu::Buffer,
    cur_buf: wgpu::Buffer,
    ref_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct TxScratch {
    total_blocks: u32,
    params_buf: wgpu::Buffer,
    res_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct IdctScratch {
    total_blocks: u32,
    params_buf: wgpu::Buffer,
    dq_buf: wgpu::Buffer,
    pred_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct FullVramScratch {
    width: u32,
    height: u32,
    stride: u32,
    flip: bool,
    me_params_buf: wgpu::Buffer,
    tx_params_buf: wgpu::Buffer,
    slot_a: wgpu::Buffer,
    slot_b: wgpu::Buffer,
    leaf_origins_buf: wgpu::Buffer,
    mv_buf: wgpu::Buffer,
    _subpel_mv_buf: wgpu::Buffer,
    subpel_params_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    sparse_buf: wgpu::Buffer,
    mv_staging: wgpu::Buffer,
    count_staging: wgpu::Buffer,
    sparse_staging: wgpu::Buffer,
    me_bg_ab: wgpu::BindGroup,
    me_bg_ba: wgpu::BindGroup,
    subpel_bg_ab: wgpu::BindGroup,
    subpel_bg_ba: wgpu::BindGroup,
    full_bg_ab: wgpu::BindGroup,
    full_bg_ba: wgpu::BindGroup,
    /// Cached MVs from Phase A (`run_full_vram_me_*`) to skip redundant readback in Phase B.
    last_mvs: Vec<MvCandidate>,
}

struct Lf2dScratch {
    width: u32,
    height: u32,
    stride: u32,
    params_buf: wgpu::Buffer,
    src_buf: wgpu::Buffer,
    _mid_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    vert_bg: wgpu::BindGroup,
    horiz_bg: wgpu::BindGroup,
}

struct LfApplyScratch {
    width: u32,
    height: u32,
    stride: u32,
    params_buf: wgpu::Buffer,
    src_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct LfScratch {
    width: u32,
    height: u32,
    stride: u32,
    params_buf: wgpu::Buffer,
    plane_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct FusedScratch {
    width: u32,
    height: u32,
    stride: u32,
    me_params_buf: wgpu::Buffer,
    tx_params_buf: wgpu::Buffer,
    cur_buf: wgpu::Buffer,
    ref_buf: wgpu::Buffer,
    mv_buf: wgpu::Buffer,
    qcoeff_buf: wgpu::Buffer,
    mv_staging: wgpu::Buffer,
    qcoeff_staging: wgpu::Buffer,
    me_bg: wgpu::BindGroup,
    fused_bg: wgpu::BindGroup,
}

struct SparseScratch {
    width: u32,
    height: u32,
    stride: u32,
    /// `false` => slot A is cur, slot B is ref. `true` => slot B is cur, slot A is ref.
    flip: bool,
    me_params_buf: wgpu::Buffer,
    tx_params_buf: wgpu::Buffer,
    slot_a: wgpu::Buffer,
    slot_b: wgpu::Buffer,
    mv_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    sparse_buf: wgpu::Buffer,
    mv_staging: wgpu::Buffer,
    count_staging: wgpu::Buffer,
    sparse_staging: wgpu::Buffer,
    me_bg_ab: wgpu::BindGroup,
    me_bg_ba: wgpu::BindGroup,
    sp_bg_ab: wgpu::BindGroup,
    sp_bg_ba: wgpu::BindGroup,
}

/// Sparse non-zero coefficient stream returned by [`WgpuContext::run_sparse_pipeline_next`].
pub struct SparseVramFrame {
    pub mvs: Vec<MvCandidate>,
    /// Total non-zero coefficients produced by the GPU (if `> entries.len()`, caller can fall back).
    pub total_nz: u32,
    /// `(linear_coeff_idx, qcoeff)` pairs where `linear_coeff_idx = blk * 64 + k`.
    pub entries: Vec<(u32, i32)>,
}

impl SparseVramFrame {
    /// Returns a borrowed view compatible with [`crate::sparse_gpu_to_packed_analysis`].
    #[must_use]
    pub fn as_view(&self) -> crate::adapter::SparseLumaFrame<'_> {
        crate::adapter::SparseLumaFrame {
            mvs: &self.mvs,
            total_nz: self.total_nz,
            entries: &self.entries,
        }
    }
}

/// Sparse non-zero coefficient stream returned by [`WgpuContext::run_chroma_sparse_next`].
pub struct SparseChromaFrame {
    /// Total non-zero chroma coefficients across both U and V planes.
    pub total_nz: u32,
    /// `(linear_coeff_idx, qcoeff)` pairs for U plane (`blk * 64 + k`).
    pub u_entries: Vec<(u32, i32)>,
    /// `(linear_coeff_idx, qcoeff)` pairs for V plane (`blk * 64 + k`).
    pub v_entries: Vec<(u32, i32)>,
}

struct SubpelScratch {
    width: u32,
    height: u32,
    stride: u32,
    params_buf: wgpu::Buffer,
    cur_buf: wgpu::Buffer,
    ref_buf: wgpu::Buffer,
    int_mv_buf: wgpu::Buffer,
    out_mv_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct ChromaFullScratch {
    uv_w: u32,
    uv_h: u32,
    uv_stride: u32,
    luma_blocks_x: u32,
    flip: bool,
    u_params_buf: wgpu::Buffer,
    v_params_buf: wgpu::Buffer,
    u_slot_a: wgpu::Buffer,
    v_slot_a: wgpu::Buffer,
    u_slot_b: wgpu::Buffer,
    v_slot_b: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    sparse_buf: wgpu::Buffer,
    count_staging: wgpu::Buffer,
    sparse_staging: wgpu::Buffer,
    u_bg_ab: wgpu::BindGroup,
    u_bg_ba: wgpu::BindGroup,
    v_bg_ab: wgpu::BindGroup,
    v_bg_ba: wgpu::BindGroup,
}

struct ChromaSparseScratch {
    uv_w: u32,
    uv_h: u32,
    uv_stride: u32,
    luma_blocks_x: u32,
    flip: bool,
    u_params_buf: wgpu::Buffer,
    v_params_buf: wgpu::Buffer,
    u_slot_a: wgpu::Buffer,
    u_slot_b: wgpu::Buffer,
    v_slot_a: wgpu::Buffer,
    v_slot_b: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    sparse_buf: wgpu::Buffer,
    count_staging: wgpu::Buffer,
    sparse_staging: wgpu::Buffer,
    u_bg_ab: wgpu::BindGroup,
    u_bg_ba: wgpu::BindGroup,
    v_bg_ab: wgpu::BindGroup,
    v_bg_ba: wgpu::BindGroup,
}

/// Output of the single-submission VRAM-resident frame pipeline (`Pass 2 -> Pass 3+4`).
pub struct VramFrameResult {
    pub mvs: Vec<MvCandidate>,
    pub qcoeffs: Vec<i32>,
}

/// Holds an active `wgpu` device, queue, compiled compute pipelines, and reusable scratch buffers.
pub struct WgpuContext {
    pub adapter_name: String,
    pub backend: String,
    pub is_software_adapter: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    me_pipeline: wgpu::ComputePipeline,
    me_bgl: wgpu::BindGroupLayout,
    tx_pipeline: wgpu::ComputePipeline,
    tx_bgl: wgpu::BindGroupLayout,
    lf_pipeline: wgpu::ComputePipeline,
    lf_bgl: wgpu::BindGroupLayout,
    fused_pipeline: wgpu::ComputePipeline,
    fused_bgl: wgpu::BindGroupLayout,
    sparse_pipeline: wgpu::ComputePipeline,
    sparse_bgl: wgpu::BindGroupLayout,
    idct_pipeline: wgpu::ComputePipeline,
    idct_bgl: wgpu::BindGroupLayout,
    full_pipeline: wgpu::ComputePipeline,
    full_bgl: wgpu::BindGroupLayout,
    lf_apply_pipeline: wgpu::ComputePipeline,
    lf_apply_bgl: wgpu::BindGroupLayout,
    lf_vert_pipeline: wgpu::ComputePipeline,
    chroma_sparse_pipeline: wgpu::ComputePipeline,
    chroma_sparse_scratch: Option<ChromaSparseScratch>,
    chroma_full_pipeline: wgpu::ComputePipeline,
    chroma_full_scratch: Option<ChromaFullScratch>,
    subpel_pipeline: wgpu::ComputePipeline,
    subpel_bgl: wgpu::BindGroupLayout,
    subpel_scratch: Option<SubpelScratch>,
    lf_2d_scratch: Option<Lf2dScratch>,
    me_scratch: Option<MeScratch>,
    tx_scratch: Option<TxScratch>,
    lf_scratch: Option<LfScratch>,
    fused_scratch: Option<FusedScratch>,
    sparse_scratch: Option<SparseScratch>,
    last_luma_was_full: bool,
    idct_scratch: Option<IdctScratch>,
    full_scratch: Option<FullVramScratch>,
    lf_apply_scratch: Option<LfApplyScratch>,
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pack_plane_u32_le(bytes: &[u8], stride: u32, height: u32) -> Cow<'_, [u8]> {
    let needed = (stride as usize).saturating_mul(height as usize);
    pack_bytes_padded_u32_le(&bytes[..bytes.len().min(needed)])
}

/// Returns a 4-byte-aligned little-endian view of `bytes`, borrowing with zero allocation
/// when `bytes.len()` is already a multiple of 4 (true for all standard frame sizes).
fn pack_bytes_padded_u32_le(bytes: &[u8]) -> Cow<'_, [u8]> {
    if bytes.len().is_multiple_of(4) {
        Cow::Borrowed(bytes)
    } else {
        let padded_len = bytes.len().div_ceil(4) * 4;
        let mut out = vec![0u8; padded_len];
        out[..bytes.len()].copy_from_slice(bytes);
        Cow::Owned(out)
    }
}

fn read_sparse_prefix(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sparse_buf: &wgpu::Buffer,
    sparse_staging: &wgpu::Buffer,
    keep: usize,
) -> Result<Vec<(u32, i32)>, GpuBackendError> {
    if keep == 0 {
        return Ok(Vec::new());
    }
    let byte_len = (keep as u64) * 8;
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sparse prefix readback encoder"),
    });
    enc.copy_buffer_to_buffer(sparse_buf, 0, sparse_staging, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let sp_slice = sparse_staging.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    sp_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
        .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

    let sp_data = sp_slice.get_mapped_range();
    let mut entries = Vec::with_capacity(keep);
    for chunk in sp_data[..keep * 8].as_chunks::<8>().0 {
        let idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let qc = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        entries.push((idx, qc));
    }
    drop(sp_data);
    sparse_staging.unmap();
    Ok(entries)
}

fn u32_slice_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn validate_chroma_inputs(
    u: &[u8],
    v: &[u8],
    uv_w: u32,
    uv_h: u32,
    uv_stride: u32,
    luma_blocks_x: u32,
) -> Result<(), GpuBackendError> {
    if uv_w < 8 || uv_h < 8 || luma_blocks_x == 0 {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "chroma dims must be >= 8 and luma_blocks_x > 0: uv={uv_w}x{uv_h} luma_blocks_x={luma_blocks_x}"
        )));
    }
    let uv_blocks_x = uv_w / 8;
    if uv_blocks_x * 2 > luma_blocks_x {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "chroma blocks_x*2 ({}) exceeds luma_blocks_x ({luma_blocks_x})",
            uv_blocks_x * 2
        )));
    }
    if uv_stride < uv_w || !uv_stride.is_multiple_of(4) {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "chroma stride ({uv_stride}) must be >= uv_w ({uv_w}) and a multiple of 4"
        )));
    }
    let needed = (uv_stride as usize)
        .checked_mul(uv_h as usize)
        .ok_or_else(|| GpuBackendError::InvalidDimensions("chroma plane size overflow".into()))?;
    if u.len() < needed || v.len() < needed {
        return Err(GpuBackendError::InvalidDimensions(format!(
            "chroma plane buffers too small: need {needed} bytes each"
        )));
    }
    Ok(())
}

fn i32_slice_to_le_bytes(words: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

impl WgpuContext {
    /// Initializes a high-performance `wgpu` adapter and compiles all compute pipelines.
    pub fn new() -> Result<Self, GpuBackendError> {
        pollster::block_on(Self::new_async())
    }

    /// Async initializer for environments with an existing executor (e.g. WebGPU).
    pub async fn new_async() -> Result<Self, GpuBackendError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuBackendError::AdapterUnavailable)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("vp9rs-gpu device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| GpuBackendError::DeviceError(e.to_string()))?;
        device.on_uncaptured_error(Box::new(|err| {
            eprintln!("vp9rs-gpu uncaptured wgpu error: {err}");
        }));

        // Pass 2: ME SAD
        let me_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("me_sad.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(ME_SAD_WGSL)),
        });
        let me_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("me bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let me_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("me pl"),
            bind_group_layouts: &[&me_bgl],
            push_constant_ranges: &[],
        });
        let me_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("me pipeline"),
            layout: Some(&me_pl),
            module: &me_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 4: TX8x8 + Quant
        let tx_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tx8x8_quant.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(TX8X8_QUANT_WGSL)),
        });
        let tx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tx bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let tx_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tx pl"),
            bind_group_layouts: &[&tx_bgl],
            push_constant_ranges: &[],
        });
        let tx_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tx pipeline"),
            layout: Some(&tx_pl),
            module: &tx_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 5: Loopfilter Mask
        let lf_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loopfilter_mask.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(LOOPFILTER_MASK_WGSL)),
        });
        let lf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lf bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let lf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lf pl"),
            bind_group_layouts: &[&lf_bgl],
            push_constant_ranges: &[],
        });
        let lf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lf pipeline"),
            layout: Some(&lf_pl),
            module: &lf_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Fused Pass 3+4: VRAM-resident residual + FDCT8x8 + quant
        let fused_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("residual_tx8x8_quant.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(RESIDUAL_TX8X8_QUANT_WGSL)),
        });
        let fused_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fused bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let fused_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fused pl"),
            bind_group_layouts: &[&fused_bgl],
            push_constant_ranges: &[],
        });
        let fused_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fused pipeline"),
            layout: Some(&fused_pl),
            module: &fused_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Fused Pass 3+4 sparse: VRAM-resident ping-pong + atomic non-zero output stream
        let sparse_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("residual_tx8x8_quant_sparse.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(RESIDUAL_TX8X8_QUANT_SPARSE_WGSL)),
        });
        let sparse_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sparse bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let sparse_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sparse pl"),
            bind_group_layouts: &[&sparse_bgl],
            push_constant_ranges: &[],
        });
        let sparse_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sparse pipeline"),
            layout: Some(&sparse_pl),
            module: &sparse_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 4b: Bit-exact IDCT8x8 + clip add
        let idct_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idct8x8_add.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(IDCT8X8_ADD_WGSL)),
        });
        let idct_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("idct bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let idct_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("idct pl"),
            bind_group_layouts: &[&idct_bgl],
            push_constant_ranges: &[],
        });
        let idct_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("idct pipeline"),
            layout: Some(&idct_pl),
            module: &idct_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Fused Pass 3+4+4b: VRAM-resident residual + FDCT8x8 + quant + sparse + IDCT8x8 recon
        let full_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vram_full_8x8.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(VRAM_FULL_8X8_WGSL)),
        });
        let full_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("full bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let full_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("full pl"),
            bind_group_layouts: &[&full_bgl],
            push_constant_ranges: &[],
        });
        let full_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("full pipeline"),
            layout: Some(&full_pl),
            module: &full_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 5b: Bit-exact horizontal filter8 deblocking
        let lf_apply_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loopfilter_apply.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(LOOPFILTER_APPLY_WGSL)),
        });
        let lf_apply_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lf_apply bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let lf_apply_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lf_apply pl"),
            bind_group_layouts: &[&lf_apply_bgl],
            push_constant_ranges: &[],
        });
        let lf_apply_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lf_apply pipeline"),
            layout: Some(&lf_apply_pl),
            module: &lf_apply_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 5c: Bit-exact vertical filter8 deblocking (reuses lf_apply_bgl)
        let lf_vert_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loopfilter_apply_vert.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(LOOPFILTER_APPLY_VERT_WGSL)),
        });
        let lf_vert_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lf_vert pipeline"),
            layout: Some(&lf_apply_pl),
            module: &lf_vert_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // VRAM-resident Chroma UV sparse pipeline (reuses sparse_bgl / sparse_pl)
        let chroma_sparse_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chroma_uv_sparse.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(crate::CHROMA_UV_SPARSE_WGSL)),
        });
        let chroma_sparse_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chroma_sparse pl"),
            bind_group_layouts: &[&sparse_bgl],
            push_constant_ranges: &[],
        });
        let chroma_sparse_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("chroma_sparse pipeline"),
                layout: Some(&chroma_sparse_pl),
                module: &chroma_sparse_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Closed-loop VRAM-resident Chroma UV pipeline (reuses full_bgl)
        let chroma_full_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chroma_uv_full.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(crate::CHROMA_UV_FULL_WGSL)),
        });
        let chroma_full_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chroma_full pl"),
            bind_group_layouts: &[&full_bgl],
            push_constant_ranges: &[],
        });
        let chroma_full_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("chroma_full pipeline"),
                layout: Some(&chroma_full_pl),
                module: &chroma_full_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Pass 2b: Bit-exact 8-tap sub-pixel ME (half-pel -> quarter-pel)
        let subpel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subpel_me.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(crate::SUBPEL_ME_WGSL)),
        });
        let subpel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subpel bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let subpel_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subpel pl"),
            bind_group_layouts: &[&subpel_bgl],
            push_constant_ranges: &[],
        });
        let subpel_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subpel pipeline"),
            layout: Some(&subpel_pl),
            module: &subpel_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            is_software_adapter: info.device_type == wgpu::DeviceType::Cpu,
            device,
            queue,
            me_pipeline,
            me_bgl,
            tx_pipeline,
            tx_bgl,
            lf_pipeline,
            lf_bgl,
            fused_pipeline,
            fused_bgl,
            sparse_pipeline,
            sparse_bgl,
            idct_pipeline,
            idct_bgl,
            full_pipeline,
            full_bgl,
            lf_apply_pipeline,
            lf_apply_bgl,
            lf_vert_pipeline,
            chroma_sparse_pipeline,
            chroma_sparse_scratch: None,
            last_luma_was_full: false,
            chroma_full_pipeline,
            chroma_full_scratch: None,
            subpel_pipeline,
            subpel_bgl,
            subpel_scratch: None,
            lf_2d_scratch: None,
            me_scratch: None,
            tx_scratch: None,
            lf_scratch: None,
            fused_scratch: None,
            sparse_scratch: None,
            idct_scratch: None,
            full_scratch: None,
            lf_apply_scratch: None,
        })
    }

    /// Runs Pass 2 (`me_sad.wgsl`) with reusable GPU buffers and returns per-8x8-block MVs.
    pub fn compute_me_grid(
        &mut self,
        cur_y: &[u8],
        ref_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
    ) -> Result<Vec<MvCandidate>, GpuBackendError> {
        validate_me_inputs(cur_y, ref_y, width, height, stride)?;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let out_byte_len = (total_blocks as u64) * 8;

        let params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            cfg.search_range.max(0) as u32,
            0,
            0,
        ];
        let params_bytes = u32_slice_to_le_bytes(&params);
        let cur_bytes = pack_plane_u32_le(cur_y, stride, height);
        let ref_bytes = pack_plane_u32_le(ref_y, stride, height);

        let need_alloc = !matches!(
            &self.me_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("me params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let cur_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("me cur_y"),
                    contents: &cur_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let ref_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("me ref_y"),
                    contents: &ref_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("me out_mv"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("me staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("me bg"),
                layout: &self.me_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            self.me_scratch = Some(MeScratch {
                width,
                height,
                stride,
                params_buf,
                cur_buf,
                ref_buf,
                out_buf,
                staging_buf,
                bg,
            });
        } else if let Some(s) = &self.me_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.cur_buf, 0, &cur_bytes);
            self.queue.write_buffer(&s.ref_buf, 0, &ref_bytes);
        }

        let s = self.me_scratch.as_ref().expect("me_scratch initialized");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("me encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("me pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.me_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(total_blocks.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.out_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(total_blocks as usize);
        for chunk in data.as_chunks::<8>().0 {
            let packed_mv = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            out.push(MvCandidate::from_gpu_words(packed_mv, sad));
        }
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    /// Runs Pass 4 (`tx8x8_quant.wgsl`) with reusable GPU buffers (bit-exact vs `fdct8x8` + quant).
    pub fn compute_tx8x8_quant(
        &mut self,
        residuals: &[i32],
        q_idx: u8,
    ) -> Result<Vec<i32>, GpuBackendError> {
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        if residuals.is_empty() || !residuals.len().is_multiple_of(64) {
            return Err(GpuBackendError::InvalidDimensions(
                "residuals length must be a positive multiple of 64".to_owned(),
            ));
        }
        let total_blocks = (residuals.len() / 64) as u32;
        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let params: [i32; 8] = [
            total_blocks as i32,
            dc_q,
            ac_q,
            dc_q >> 1,
            (ac_q * 3) >> 3,
            0,
            0,
            0,
        ];
        let params_bytes = i32_slice_to_le_bytes(&params);
        let res_bytes = i32_slice_to_le_bytes(residuals);
        let out_byte_len = (residuals.len() as u64) * 4;

        let need_alloc = !matches!(&self.tx_scratch, Some(s) if s.total_blocks == total_blocks);
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tx params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let res_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tx res"),
                    contents: &res_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tx out"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tx staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tx bg"),
                layout: &self.tx_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: res_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            self.tx_scratch = Some(TxScratch {
                total_blocks,
                params_buf,
                res_buf,
                out_buf,
                staging_buf,
                bg,
            });
        } else if let Some(s) = &self.tx_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.res_buf, 0, &res_bytes);
        }

        let s = self.tx_scratch.as_ref().expect("tx_scratch initialized");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tx encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tx pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.tx_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(total_blocks.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.out_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(residuals.len());
        for chunk in data.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    /// Runs Pass 5 (`loopfilter_mask.wgsl`) with reusable GPU buffers.
    pub fn compute_lf_mask(
        &mut self,
        plane: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        lim: u8,
        mblim: u16,
    ) -> Result<Vec<u32>, GpuBackendError> {
        validate_me_inputs(plane, plane, width, height, stride)?;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_edges = blocks_x * blocks_y;
        let out_byte_len = (total_edges as u64) * 4;
        let params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            u32::from(lim),
            u32::from(mblim),
            0,
        ];
        let params_bytes = u32_slice_to_le_bytes(&params);
        let plane_bytes = pack_plane_u32_le(plane, stride, height);

        let need_alloc = !matches!(
            &self.lf_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let plane_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf plane"),
                    contents: &plane_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf out"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lf bg"),
                layout: &self.lf_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: plane_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            self.lf_scratch = Some(LfScratch {
                width,
                height,
                stride,
                params_buf,
                plane_buf,
                out_buf,
                staging_buf,
                bg,
            });
        } else if let Some(s) = &self.lf_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.plane_buf, 0, &plane_bytes);
        }

        let s = self.lf_scratch.as_ref().expect("lf_scratch initialized");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lf encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lf pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lf_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(total_edges.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.out_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(total_edges as usize);
        for chunk in data.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    /// Runs Pass 2 (`me_sad.wgsl`) + fused Pass 3+4 (`residual_tx8x8_quant.wgsl`)
    /// in a single VRAM-resident command buffer with zero residual PCIe roundtrip.
    #[allow(clippy::too_many_arguments)]
    pub fn run_vram_pipeline(
        &mut self,
        cur_y: &[u8],
        ref_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<VramFrameResult, GpuBackendError> {
        validate_me_inputs(cur_y, ref_y, width, height, stride)?;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let mv_bytes_len = (total_blocks as u64) * 8;
        let qcoeff_bytes_len = (total_blocks as u64) * 64 * 4;

        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let me_params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            cfg.search_range.max(0) as u32,
            0,
            0,
        ];
        let tx_params: [u32; 12] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            dc_q as u32,
            ac_q as u32,
            (dc_q >> 1) as u32,
            ((ac_q * 3) >> 3) as u32,
            0,
            0,
            0,
        ];
        let me_params_bytes = u32_slice_to_le_bytes(&me_params);
        let tx_params_bytes = u32_slice_to_le_bytes(&tx_params);
        let cur_bytes = pack_plane_u32_le(cur_y, stride, height);
        let ref_bytes = pack_plane_u32_le(ref_y, stride, height);

        let need_alloc = !matches!(
            &self.fused_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if need_alloc {
            let me_params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fused me params"),
                    contents: &me_params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let tx_params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fused tx params"),
                    contents: &tx_params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let cur_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fused cur_y"),
                    contents: &cur_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let ref_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fused ref_y"),
                    contents: &ref_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused mv_buf"),
                size: mv_bytes_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let qcoeff_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused qcoeff_buf"),
                size: qcoeff_bytes_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mv_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused mv_staging"),
                size: mv_bytes_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let qcoeff_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused qcoeff_staging"),
                size: qcoeff_bytes_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let me_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fused me bg"),
                layout: &self.me_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: me_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                ],
            });
            let fused_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fused tx bg"),
                layout: &self.fused_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tx_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: qcoeff_buf.as_entire_binding(),
                    },
                ],
            });
            self.fused_scratch = Some(FusedScratch {
                width,
                height,
                stride,
                me_params_buf,
                tx_params_buf,
                cur_buf,
                ref_buf,
                mv_buf,
                qcoeff_buf,
                mv_staging,
                qcoeff_staging,
                me_bg,
                fused_bg,
            });
        } else if let Some(s) = &self.fused_scratch {
            self.queue
                .write_buffer(&s.me_params_buf, 0, &me_params_bytes);
            self.queue
                .write_buffer(&s.tx_params_buf, 0, &tx_params_bytes);
            self.queue.write_buffer(&s.cur_buf, 0, &cur_bytes);
            self.queue.write_buffer(&s.ref_buf, 0, &ref_bytes);
        }

        let s = self
            .fused_scratch
            .as_ref()
            .expect("fused_scratch initialized");
        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fused pipeline encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused me+tx pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.me_pipeline);
            pass.set_bind_group(0, &s.me_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.fused_pipeline);
            pass.set_bind_group(0, &s.fused_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.mv_buf, 0, &s.mv_staging, 0, mv_bytes_len);
        encoder.copy_buffer_to_buffer(&s.qcoeff_buf, 0, &s.qcoeff_staging, 0, qcoeff_bytes_len);
        self.queue.submit(Some(encoder.finish()));

        let mv_slice = s.mv_staging.slice(..);
        let qc_slice = s.qcoeff_staging.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        mv_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx1.send(res);
        });
        qc_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let r1 = rx1
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        let r2 = rx2
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        if let Err(e) = r1.and(r2) {
            s.mv_staging.unmap();
            s.qcoeff_staging.unmap();
            return Err(e);
        }

        let mv_data = mv_slice.get_mapped_range();
        let mut mvs = Vec::with_capacity(total_blocks as usize);
        for chunk in mv_data.as_chunks::<8>().0 {
            let packed_mv = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            mvs.push(MvCandidate::from_gpu_words(packed_mv, sad));
        }
        drop(mv_data);
        s.mv_staging.unmap();

        let qc_data = qc_slice.get_mapped_range();
        let mut qcoeffs = Vec::with_capacity((total_blocks as usize) * 64);
        for chunk in qc_data.as_chunks::<4>().0 {
            qcoeffs.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(qc_data);
        s.qcoeff_staging.unmap();

        Ok(VramFrameResult { mvs, qcoeffs })
    }

    fn ensure_sparse_scratch(&mut self, width: u32, height: u32, stride: u32, max_sparse: u32) {
        let need_alloc = !matches!(
            &self.sparse_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if !need_alloc {
            return;
        }
        // Invalidate chroma bind groups that reference the previous luma mv_buf.
        self.chroma_sparse_scratch = None;
        self.chroma_full_scratch = None;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let plane_bytes_len = (stride as u64) * (height as u64);
        let mv_bytes_len = (total_blocks as u64) * 8;
        let sparse_bytes_len = (max_sparse as u64) * 8;

        let me_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp me params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tx_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp tx params"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slot_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp slot_a"),
            size: plane_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slot_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp slot_b"),
            size: plane_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp mv_buf"),
            size: mv_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp count_buf"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sparse_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp sparse_buf"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mv_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp mv_staging"),
            size: mv_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp count_staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sparse_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sp sparse_staging"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_me_bg = |cur: &wgpu::Buffer, refb: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sp me bg"),
                layout: &self.me_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: me_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let make_sp_bg = |cur: &wgpu::Buffer, refb: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sp tx bg"),
                layout: &self.sparse_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tx_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sparse_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let me_bg_ab = make_me_bg(&slot_a, &slot_b);
        let me_bg_ba = make_me_bg(&slot_b, &slot_a);
        let sp_bg_ab = make_sp_bg(&slot_a, &slot_b);
        let sp_bg_ba = make_sp_bg(&slot_b, &slot_a);

        self.sparse_scratch = Some(SparseScratch {
            width,
            height,
            stride,
            flip: false,
            me_params_buf,
            tx_params_buf,
            slot_a,
            slot_b,
            mv_buf,
            count_buf,
            sparse_buf,
            mv_staging,
            count_staging,
            sparse_staging,
            me_bg_ab,
            me_bg_ba,
            sp_bg_ab,
            sp_bg_ba,
        });
    }

    /// Seeds the VRAM-resident reference plane (`ref_y`) for subsequent ping-pong calls.
    pub fn push_sparse_ref(
        &mut self,
        ref_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<(), GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576; // 8 MiB sparse readback cap
        validate_me_inputs(ref_y, ref_y, width, height, stride)?;
        self.ensure_sparse_scratch(width, height, stride, MAX_SPARSE);
        if self.last_luma_was_full {
            self.chroma_sparse_scratch = None;
            self.last_luma_was_full = false;
        }
        let ref_bytes = pack_plane_u32_le(ref_y, stride, height);
        let s = self.sparse_scratch.as_mut().expect("sparse_scratch init");
        s.flip = false; // next call writes cur into slot_a, reads ref from slot_b
        self.queue.write_buffer(&s.slot_b, 0, &ref_bytes);
        Ok(())
    }

    /// Runs the VRAM-resident ping-pong pipeline uploading ONLY `cur_y` and reading back
    /// only non-zero quantized coefficients (`<= 1 MiB` fast path), then swaps `cur <-> ref`
    /// in VRAM with zero copy.
    pub fn run_sparse_pipeline_next(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576; // 8 MiB sparse readback cap
        validate_me_inputs(cur_y, cur_y, width, height, stride)?;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        self.ensure_sparse_scratch(width, height, stride, MAX_SPARSE);
        if self.last_luma_was_full {
            self.chroma_sparse_scratch = None;
            self.last_luma_was_full = false;
        }

        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let mv_bytes_len = (total_blocks as u64) * 8;

        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let me_params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            cfg.search_range.max(0) as u32,
            0,
            0,
        ];
        let tx_params: [u32; 12] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            dc_q as u32,
            ac_q as u32,
            (dc_q >> 1) as u32,
            ((ac_q * 3) >> 3) as u32,
            MAX_SPARSE,
            0,
            0,
        ];
        let cur_bytes = pack_plane_u32_le(cur_y, stride, height);

        let s = self.sparse_scratch.as_ref().expect("sparse_scratch init");
        let cur_buf = if !s.flip { &s.slot_a } else { &s.slot_b };
        let me_bg = if !s.flip { &s.me_bg_ab } else { &s.me_bg_ba };
        let sp_bg = if !s.flip { &s.sp_bg_ab } else { &s.sp_bg_ba };

        self.queue
            .write_buffer(&s.me_params_buf, 0, &u32_slice_to_le_bytes(&me_params));
        self.queue
            .write_buffer(&s.tx_params_buf, 0, &u32_slice_to_le_bytes(&tx_params));
        self.queue.write_buffer(cur_buf, 0, &cur_bytes);
        self.queue
            .write_buffer(&s.count_buf, 0, &0u32.to_le_bytes());

        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse pipeline encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sparse me+tx pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.me_pipeline);
            pass.set_bind_group(0, me_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.sparse_pipeline);
            pass.set_bind_group(0, sp_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.mv_buf, 0, &s.mv_staging, 0, mv_bytes_len);
        encoder.copy_buffer_to_buffer(&s.count_buf, 0, &s.count_staging, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        let mv_slice = s.mv_staging.slice(..);
        let cnt_slice = s.count_staging.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        mv_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx1.send(res);
        });
        cnt_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let r1 = rx1
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        let r2 = rx2
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        if let Err(e) = r1.and(r2) {
            s.mv_staging.unmap();
            s.count_staging.unmap();
            return Err(e);
        }

        let mv_data = mv_slice.get_mapped_range();
        let mut mvs = Vec::with_capacity(total_blocks as usize);
        for chunk in mv_data.as_chunks::<8>().0 {
            let packed_mv = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            mvs.push(MvCandidate::from_gpu_words(packed_mv, sad));
        }
        drop(mv_data);
        s.mv_staging.unmap();

        let cnt_data = cnt_slice.get_mapped_range();
        let total_nz = u32::from_le_bytes([cnt_data[0], cnt_data[1], cnt_data[2], cnt_data[3]]);
        drop(cnt_data);
        s.count_staging.unmap();

        if total_nz > MAX_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "luma sparse GPU output overflowed: total_nz={total_nz} > cap={MAX_SPARSE}"
            )));
        }
        let keep = total_nz as usize;
        let entries = read_sparse_prefix(
            &self.device,
            &self.queue,
            &s.sparse_buf,
            &s.sparse_staging,
            keep,
        )?;

        // Zero-copy VRAM ping-pong: this frame's cur_y becomes the next frame's ref_y.
        if let Some(s) = &mut self.sparse_scratch {
            s.flip = !s.flip;
        }
        Ok(SparseVramFrame {
            mvs,
            total_nz,
            entries,
        })
    }

    /// Runs Pass 4b (`idct8x8_add.wgsl`) with reusable GPU buffers (bit-exact vs `idct8x8_add`).
    pub fn compute_idct8x8_add(
        &mut self,
        dequant: &[i32],
        pred: &[u8],
    ) -> Result<Vec<u8>, GpuBackendError> {
        if dequant.is_empty() || dequant.len() % 64 != 0 || dequant.len() != pred.len() {
            return Err(GpuBackendError::InvalidDimensions(
                "dequant and pred must have equal length, positive multiple of 64".to_owned(),
            ));
        }
        let total_blocks = (dequant.len() / 64) as u32;
        let params: [u32; 4] = [total_blocks, 0, 0, 0];
        let params_bytes = u32_slice_to_le_bytes(&params);
        let dq_bytes = i32_slice_to_le_bytes(dequant);
        let pred_u32: Vec<u32> = pred.iter().map(|&b| u32::from(b)).collect();
        let pred_bytes = u32_slice_to_le_bytes(&pred_u32);
        let out_byte_len = (pred.len() as u64) * 4;

        let need_alloc = !matches!(
            &self.idct_scratch,
            Some(s) if s.total_blocks == total_blocks
        );
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("idct params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let dq_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("idct dq"),
                    contents: &dq_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let pred_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("idct pred"),
                    contents: &pred_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("idct out"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("idct staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("idct bg"),
                layout: &self.idct_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dq_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pred_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            self.idct_scratch = Some(IdctScratch {
                total_blocks,
                params_buf,
                dq_buf,
                pred_buf,
                out_buf,
                staging_buf,
                bg,
            });
        } else if let Some(s) = &self.idct_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.dq_buf, 0, &dq_bytes);
            self.queue.write_buffer(&s.pred_buf, 0, &pred_bytes);
        }

        let s = self.idct_scratch.as_ref().expect("idct_scratch init");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("idct encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("idct pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.idct_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(total_blocks.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.out_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(pred.len());
        for chunk in data.as_chunks::<4>().0 {
            out.push(chunk[0]);
        }
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    fn ensure_full_scratch(&mut self, width: u32, height: u32, stride: u32, max_sparse: u32) {
        let need_alloc = !matches!(
            &self.full_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if !need_alloc {
            return;
        }
        // Invalidate chroma bind groups that reference previous luma mv_buf/leaf_origins_buf.
        self.chroma_sparse_scratch = None;
        self.chroma_full_scratch = None;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let plane_bytes_len = (stride as u64) * (height as u64);
        let mv_bytes_len = (total_blocks as u64) * 8;
        let sparse_bytes_len = (max_sparse as u64) * 8;

        let me_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full me params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tx_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full tx params"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slot_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full slot_a"),
            size: plane_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slot_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full slot_b"),
            size: plane_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full mv_buf"),
            size: mv_bytes_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let subpel_mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full subpel mv_buf"),
            size: mv_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let subpel_params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full subpel params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full count_buf"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sparse_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full sparse_buf"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mv_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full mv_staging"),
            size: mv_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full count_staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sparse_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full sparse_staging"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_me_bg = |cur: &wgpu::Buffer, refb: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("full me bg"),
                layout: &self.me_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: me_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                ],
            })
        };
        // In-place reconstruction into `cur`: thread owns exclusive 8x8 block (zero races),
        // wait: `cur` is read_only in WGSL binding 1, so we write recon into a 3rd buffer?
        // Actually in WGSL we already read all 64 cur pixels in the shader, writing into `recon_y`
        // (slot_c) keeps bindings strictly non-aliasing! Here we ping-pong `ref` safely by
        // keeping `slot_a` as `cur` upload and `slot_b` as `ref` -> for true zero-alias we
        // allocate a tiny 2 MB `recon_buf` and swap! Wait: pass `cur` as `recon_y` only if
        // separate buffer. Let's allocate `recon_buf` cleanly inside `full_bg`? Actually
        // reusing `slot_b` as `recon_y` isn't allowed if `slot_b` is also read_only `ref_y`
        // in the same dispatch! Create `slot_c` (2.07 MB at 1080p) so bindings NEVER alias.
        let slot_c = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full slot_c"),
            size: plane_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let leaf_origins_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("full leaf_origins"),
            size: (((width / 8) * (height / 8)) as u64 * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_full_bg = |cur: &wgpu::Buffer, refb: &wgpu::Buffer, recon: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("full tx+idct bg"),
                layout: &self.full_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tx_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sparse_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: recon.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: leaf_origins_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let make_subpel_bg = |cur: &wgpu::Buffer, refb: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("full subpel bg"),
                layout: &self.subpel_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: subpel_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: subpel_mv_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let me_bg_ab = make_me_bg(&slot_a, &slot_b);
        let me_bg_ba = make_me_bg(&slot_a, &slot_c);
        let subpel_bg_ab = make_subpel_bg(&slot_a, &slot_b);
        let subpel_bg_ba = make_subpel_bg(&slot_a, &slot_c);
        let full_bg_ab = make_full_bg(&slot_a, &slot_b, &slot_c);
        let full_bg_ba = make_full_bg(&slot_a, &slot_c, &slot_b);

        self.full_scratch = Some(FullVramScratch {
            width,
            height,
            stride,
            flip: false,
            me_params_buf,
            tx_params_buf,
            slot_a,
            slot_b,
            leaf_origins_buf,
            mv_buf,
            _subpel_mv_buf: subpel_mv_buf,
            subpel_params_buf,
            count_buf,
            sparse_buf,
            mv_staging,
            count_staging,
            sparse_staging,
            me_bg_ab,
            me_bg_ba,
            subpel_bg_ab,
            subpel_bg_ba,
            full_bg_ab,
            full_bg_ba,
            last_mvs: Vec::new(),
        });
    }

    /// Seeds the VRAM-resident reconstructed reference plane for `run_full_vram_pipeline_next`.
    pub fn push_full_vram_ref(
        &mut self,
        ref_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<(), GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576;
        validate_me_inputs(ref_y, ref_y, width, height, stride)?;
        self.ensure_full_scratch(width, height, stride, MAX_SPARSE);
        if !self.last_luma_was_full {
            self.chroma_sparse_scratch = None;
            self.last_luma_was_full = true;
        }
        let ref_bytes = pack_plane_u32_le(ref_y, stride, height);
        let s = self.full_scratch.as_mut().expect("full_scratch init");
        s.flip = false; // ref in slot_b, recon written to slot_c
        s.last_mvs.clear();
        self.queue.write_buffer(&s.slot_b, 0, &ref_bytes);
        Ok(())
    }

    /// Runs **ME + residual + FDCT8x8 + quant + sparse readback + IDCT8x8 recon** in ONE
    /// VRAM-resident submit (non-aliasing triple buffer: `slot_a = cur`, `slot_b <-> slot_c = ref/recon`).
    pub fn run_full_vram_pipeline_next(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        self.run_full_vram_pipeline_inner(cur_y, width, height, stride, cfg, q_idx, 0, true, false)
    }

    /// Closed-loop variant of [`Self::run_full_vram_pipeline_next`] that snaps every 8x8 block's
    /// residual and `IDCT8x8` reconstruction to the **64x64 superblock top-left MV**, matching
    /// `vp9rs_gpu::sparse_gpu_to_frame_analysis_with_scratch` (`adaptive_split = false`) with
    /// zero MV-granularity drift.
    pub fn run_full_vram_pipeline_sb_next(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        self.run_full_vram_pipeline_inner(cur_y, width, height, stride, cfg, q_idx, 1, true, false)
    }

    /// Sub-pixel adaptive Phase A: uploads `cur_y` to `full_scratch.slot_a`, runs `me_pipeline`
    /// followed by `subpel_pipeline` in ONE VRAM submit, copies `subpel_mv_buf -> mv_buf` in VRAM,
    /// and returns per-8x8 `1/8`-pel MVs/SADs.
    pub fn run_full_vram_me_and_subpel(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
    ) -> Result<Vec<MvCandidate>, GpuBackendError> {
        self.run_full_vram_me_inner(cur_y, width, height, stride, cfg, true)
    }

    /// Adaptive-split Phase A: uploads `cur_y` to `full_scratch.slot_a`, runs ONLY `me_pipeline`
    /// against the current VRAM reconstructed reference, and returns per-8x8 MVs/SADs so the host
    /// can call `compute_adaptive_splits_from_mvs`.
    pub fn run_full_vram_me_only(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
    ) -> Result<Vec<MvCandidate>, GpuBackendError> {
        self.run_full_vram_me_inner(cur_y, width, height, stride, cfg, false)
    }

    fn run_full_vram_me_inner(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        with_subpel: bool,
    ) -> Result<Vec<MvCandidate>, GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576;
        validate_me_inputs(cur_y, cur_y, width, height, stride)?;
        self.ensure_full_scratch(width, height, stride, MAX_SPARSE);

        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let mv_bytes_len = (total_blocks as u64) * 8;
        let me_params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            cfg.search_range.max(0) as u32,
            0,
            0,
        ];
        let subpel_params: [u32; 8] = [width, height, stride, blocks_x, blocks_y, 0, 0, 0];
        let cur_bytes = pack_plane_u32_le(cur_y, stride, height);

        let s = self.full_scratch.as_mut().expect("full_scratch init");
        let me_bg = if !s.flip { &s.me_bg_ab } else { &s.me_bg_ba };
        let subpel_bg = if !s.flip {
            &s.subpel_bg_ab
        } else {
            &s.subpel_bg_ba
        };
        self.queue
            .write_buffer(&s.me_params_buf, 0, &u32_slice_to_le_bytes(&me_params));
        if with_subpel {
            self.queue.write_buffer(
                &s.subpel_params_buf,
                0,
                &u32_slice_to_le_bytes(&subpel_params),
            );
        }
        self.queue.write_buffer(&s.slot_a, 0, &cur_bytes);

        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("full vram me_only encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("full vram me_only pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.me_pipeline);
            pass.set_bind_group(0, me_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            if with_subpel {
                pass.set_pipeline(&self.subpel_pipeline);
                pass.set_bind_group(0, subpel_bg, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        if with_subpel {
            // Issue both copies directly from _subpel_mv_buf to avoid a RAW barrier.
            encoder.copy_buffer_to_buffer(&s._subpel_mv_buf, 0, &s.mv_buf, 0, mv_bytes_len);
            encoder.copy_buffer_to_buffer(&s._subpel_mv_buf, 0, &s.mv_staging, 0, mv_bytes_len);
        } else {
            encoder.copy_buffer_to_buffer(&s.mv_buf, 0, &s.mv_staging, 0, mv_bytes_len);
        }
        self.queue.submit(Some(encoder.finish()));

        let mv_slice = s.mv_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        mv_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let mv_data = mv_slice.get_mapped_range();
        let mut mvs = Vec::with_capacity(total_blocks as usize);
        for chunk in mv_data.as_chunks::<8>().0 {
            let packed = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            mvs.push(MvCandidate::from_gpu_words(packed, sad));
        }
        drop(mv_data);
        s.mv_staging.unmap();
        if let Some(s) = &mut self.full_scratch {
            s.last_mvs.clone_from(&mvs);
        }
        Ok(mvs)
    }

    /// Adaptive-split Phase B: uploads `leaf_origins` (`leaf_bx | (leaf_by << 16)` per 8x8 block)
    /// and runs `vram_full_8x8` (`mv_mode = 2`) reusing `slot_a` and `mv_buf` from Phase A.
    pub fn run_full_vram_pipeline_adaptive_after_me(
        &mut self,
        leaf_origins: &[u32],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        let need = ((width / 8) as usize)
            .checked_mul((height / 8) as usize)
            .ok_or_else(|| GpuBackendError::InvalidDimensions("luma block grid overflow".into()))?;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        if leaf_origins.len() < need {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "leaf_origins too small: got {}, need {need}",
                leaf_origins.len()
            )));
        }
        let s = self.full_scratch.as_ref().ok_or_else(|| {
            GpuBackendError::DeviceError("call run_full_vram_me_only first".into())
        })?;
        if s.width != width || s.height != height || s.stride != stride {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "full_scratch dim mismatch: scratch={}x{}@{}, requested={width}x{height}@{stride}",
                s.width, s.height, s.stride
            )));
        }
        self.queue.write_buffer(
            &s.leaf_origins_buf,
            0,
            &u32_slice_to_le_bytes(&leaf_origins[..need]),
        );
        self.run_full_vram_pipeline_inner(&[], width, height, stride, cfg, q_idx, 2, false, false)
    }

    /// Sub-pixel adaptive Phase B: runs `vram_full_8x8` using `1/8`-pel MVs from
    /// [`Self::run_full_vram_me_and_subpel`] with 8-tap `EIGHTTAP_REGULAR` interpolation (`pad2 = 1`).
    pub fn run_full_vram_pipeline_adaptive_subpel_after_me(
        &mut self,
        leaf_origins: &[u32],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        let need = ((width / 8) as usize)
            .checked_mul((height / 8) as usize)
            .ok_or_else(|| GpuBackendError::InvalidDimensions("luma block grid overflow".into()))?;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        if leaf_origins.len() < need {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "leaf_origins too small: got {}, need {need}",
                leaf_origins.len()
            )));
        }
        let s = self.full_scratch.as_ref().ok_or_else(|| {
            GpuBackendError::DeviceError("call run_full_vram_me_and_subpel first".into())
        })?;
        if s.width != width || s.height != height || s.stride != stride {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "full_scratch dim mismatch: scratch={}x{}@{}, requested={width}x{height}@{stride}",
                s.width, s.height, s.stride
            )));
        }
        self.queue.write_buffer(
            &s.leaf_origins_buf,
            0,
            &u32_slice_to_le_bytes(&leaf_origins[..need]),
        );
        self.run_full_vram_pipeline_inner(&[], width, height, stride, cfg, q_idx, 2, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_full_vram_pipeline_inner(
        &mut self,
        cur_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        cfg: MeConfig,
        q_idx: u8,
        mv_mode: u32,
        run_me: bool,
        subpel_mode: bool,
    ) -> Result<SparseVramFrame, GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576;
        if run_me {
            validate_me_inputs(cur_y, cur_y, width, height, stride)?;
        }
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        self.ensure_full_scratch(width, height, stride, MAX_SPARSE);

        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let mv_bytes_len = (total_blocks as u64) * 8;

        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let me_params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            cfg.search_range.max(0) as u32,
            0,
            0,
        ];
        let tx_params: [u32; 12] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            dc_q as u32,
            ac_q as u32,
            (dc_q >> 1) as u32,
            ((ac_q * 3) >> 3) as u32,
            MAX_SPARSE,
            mv_mode,
            u32::from(subpel_mode),
        ];
        let cur_bytes = if run_me {
            pack_plane_u32_le(cur_y, stride, height)
        } else {
            Cow::Borrowed(&[][..])
        };

        let s = self.full_scratch.as_mut().expect("full_scratch init");
        let me_bg = if !s.flip { &s.me_bg_ab } else { &s.me_bg_ba };
        let full_bg = if !s.flip {
            &s.full_bg_ab
        } else {
            &s.full_bg_ba
        };

        if run_me {
            self.queue
                .write_buffer(&s.me_params_buf, 0, &u32_slice_to_le_bytes(&me_params));
            self.queue.write_buffer(&s.slot_a, 0, &cur_bytes);
        }
        self.queue
            .write_buffer(&s.tx_params_buf, 0, &u32_slice_to_le_bytes(&tx_params));
        self.queue
            .write_buffer(&s.count_buf, 0, &0u32.to_le_bytes());

        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("full vram encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("full vram me+tx+idct pass"),
                timestamp_writes: None,
            });
            if run_me {
                pass.set_pipeline(&self.me_pipeline);
                pass.set_bind_group(0, me_bg, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            pass.set_pipeline(&self.full_pipeline);
            pass.set_bind_group(0, full_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let reuse_cached_mvs = !run_me && s.last_mvs.len() == total_blocks as usize;
        if run_me {
            s.last_mvs.clear();
        }
        if !reuse_cached_mvs {
            encoder.copy_buffer_to_buffer(&s.mv_buf, 0, &s.mv_staging, 0, mv_bytes_len);
        }
        encoder.copy_buffer_to_buffer(&s.count_buf, 0, &s.count_staging, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        let cnt_slice = s.count_staging.slice(..);
        let (tx2, rx2) = std::sync::mpsc::channel();
        cnt_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        let mvs = if reuse_cached_mvs {
            self.device.poll(wgpu::Maintain::Wait);
            let r2 = rx2
                .recv()
                .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
                .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
            if let Err(e) = r2 {
                s.count_staging.unmap();
                return Err(e);
            }
            s.last_mvs.clone()
        } else {
            let mv_slice = s.mv_staging.slice(..);
            let (tx1, rx1) = std::sync::mpsc::channel();
            mv_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx1.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            let r1 = rx1
                .recv()
                .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
                .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
            let r2 = rx2
                .recv()
                .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
                .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
            if let Err(e) = r1.and(r2) {
                s.mv_staging.unmap();
                s.count_staging.unmap();
                return Err(e);
            }

            let mv_data = mv_slice.get_mapped_range();
            let mut decoded = Vec::with_capacity(total_blocks as usize);
            for chunk in mv_data.as_chunks::<8>().0 {
                let packed_mv = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                decoded.push(MvCandidate::from_gpu_words(packed_mv, sad));
            }
            drop(mv_data);
            s.mv_staging.unmap();
            decoded
        };

        let cnt_data = cnt_slice.get_mapped_range();
        let total_nz = u32::from_le_bytes([cnt_data[0], cnt_data[1], cnt_data[2], cnt_data[3]]);
        drop(cnt_data);
        s.count_staging.unmap();

        if total_nz > MAX_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "luma sparse GPU output overflowed: total_nz={total_nz} > cap={MAX_SPARSE}"
            )));
        }
        let keep = total_nz as usize;
        let entries = read_sparse_prefix(
            &self.device,
            &self.queue,
            &s.sparse_buf,
            &s.sparse_staging,
            keep,
        )?;

        // Zero-copy VRAM ping-pong: this frame's recon becomes next frame's ref!
        if let Some(s) = &mut self.full_scratch {
            s.flip = !s.flip;
        }
        Ok(SparseVramFrame {
            mvs,
            total_nz,
            entries,
        })
    }

    /// Runs Pass 5b (`loopfilter_apply.wgsl`) horizontal `filter8` deblocking on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_lf_apply(
        &mut self,
        plane: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        lim: u8,
        mblim: u16,
        hev_thr: u8,
    ) -> Result<Vec<u8>, GpuBackendError> {
        validate_me_inputs(plane, plane, width, height, stride)?;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_edges = blocks_x * blocks_y;
        let out_byte_len = (stride as u64) * (height as u64);
        let params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            u32::from(lim),
            u32::from(mblim),
            u32::from(hev_thr),
        ];
        let params_bytes = u32_slice_to_le_bytes(&params);
        let plane_bytes = pack_plane_u32_le(plane, stride, height);

        let need_alloc = !matches!(
            &self.lf_apply_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf_apply params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let src_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf_apply src"),
                    contents: &plane_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf_apply dst"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf_apply staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lf_apply bg"),
                layout: &self.lf_apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            self.lf_apply_scratch = Some(LfApplyScratch {
                width,
                height,
                stride,
                params_buf,
                src_buf,
                dst_buf,
                staging_buf,
                bg,
            });
        } else if let Some(s) = &self.lf_apply_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.src_buf, 0, &plane_bytes);
        }

        let s = self
            .lf_apply_scratch
            .as_ref()
            .expect("lf_apply_scratch init");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lf_apply encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lf_apply pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lf_apply_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(total_edges.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.dst_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let out = data[..plane.len()].to_vec();
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    /// Runs full 2D VP9 `filter8` deblocking (`vertical -> horizontal`) in ONE GPU submit.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_lf_2d(
        &mut self,
        plane: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        lim: u8,
        mblim: u16,
        hev_thr: u8,
    ) -> Result<Vec<u8>, GpuBackendError> {
        validate_me_inputs(plane, plane, width, height, stride)?;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_edges = blocks_x * blocks_y;
        let out_byte_len = (stride as u64) * (height as u64);
        let params: [u32; 8] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            u32::from(lim),
            u32::from(mblim),
            u32::from(hev_thr),
        ];
        let params_bytes = u32_slice_to_le_bytes(&params);
        let plane_bytes = pack_plane_u32_le(plane, stride, height);

        let need_alloc = !matches!(
            &self.lf_2d_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        if need_alloc {
            let params_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf2d params"),
                    contents: &params_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let src_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lf2d src"),
                    contents: &plane_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let mid_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf2d mid"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf2d dst"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf2d staging"),
                size: out_byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let vert_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lf2d vert bg"),
                layout: &self.lf_apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: mid_buf.as_entire_binding(),
                    },
                ],
            });
            let horiz_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lf2d horiz bg"),
                layout: &self.lf_apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: mid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            self.lf_2d_scratch = Some(Lf2dScratch {
                width,
                height,
                stride,
                params_buf,
                src_buf,
                _mid_buf: mid_buf,
                dst_buf,
                staging_buf,
                vert_bg,
                horiz_bg,
            });
        } else if let Some(s) = &self.lf_2d_scratch {
            self.queue.write_buffer(&s.params_buf, 0, &params_bytes);
            self.queue.write_buffer(&s.src_buf, 0, &plane_bytes);
        }

        let s = self.lf_2d_scratch.as_ref().expect("lf_2d_scratch init");
        let groups = total_edges.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lf2d encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lf2d vert+horiz pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lf_vert_pipeline);
            pass.set_bind_group(0, &s.vert_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.lf_apply_pipeline);
            pass.set_bind_group(0, &s.horiz_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.dst_buf, 0, &s.staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let out = data[..plane.len()].to_vec();
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }

    fn ensure_chroma_sparse_scratch(
        &mut self,
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        max_sparse: u32,
    ) -> Result<(), GpuBackendError> {
        let luma_mv = if self.last_luma_was_full {
            if let Some(fs) = self.full_scratch.as_ref() {
                &fs.mv_buf
            } else {
                &self
                    .sparse_scratch
                    .as_ref()
                    .ok_or_else(|| {
                        GpuBackendError::DeviceError(
                            "call push_sparse_ref or push_full_vram_ref before chroma sparse pipeline"
                                .to_owned(),
                        )
                    })?
                    .mv_buf
            }
        } else if let Some(ss) = self.sparse_scratch.as_ref() {
            &ss.mv_buf
        } else {
            &self
                .full_scratch
                .as_ref()
                .ok_or_else(|| {
                    GpuBackendError::DeviceError(
                        "call push_sparse_ref or push_full_vram_ref before chroma sparse pipeline"
                            .to_owned(),
                    )
                })?
                .mv_buf
        };

        let needs_alloc = match &self.chroma_sparse_scratch {
            Some(s) => {
                s.uv_w != uv_w
                    || s.uv_h != uv_h
                    || s.uv_stride != uv_stride
                    || s.luma_blocks_x != luma_blocks_x
            }
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }

        let plane_words = ((uv_stride as usize) * (uv_h as usize)).div_ceil(4);
        let plane_bytes_len = (plane_words as u64) * 4;
        let sparse_bytes_len = (max_sparse as u64) * 8;
        let plane_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let mk_params = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 48,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mk_plane = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: plane_bytes_len,
                usage: plane_usage,
                mapped_at_creation: false,
            })
        };
        let u_params_buf = mk_params("chroma u params");
        let v_params_buf = mk_params("chroma v params");
        let u_slot_a = mk_plane("chroma u slot a");
        let u_slot_b = mk_plane("chroma u slot b");
        let v_slot_a = mk_plane("chroma v slot a");
        let v_slot_b = mk_plane("chroma v slot b");
        let count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma sparse count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sparse_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma sparse out"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma count staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sparse_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma sparse staging"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mk_bg = |label, params: &wgpu::Buffer, cur: &wgpu::Buffer, refb: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.sparse_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: luma_mv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sparse_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let u_bg_ab = mk_bg("chroma u ab", &u_params_buf, &u_slot_a, &u_slot_b);
        let u_bg_ba = mk_bg("chroma u ba", &u_params_buf, &u_slot_b, &u_slot_a);
        let v_bg_ab = mk_bg("chroma v ab", &v_params_buf, &v_slot_a, &v_slot_b);
        let v_bg_ba = mk_bg("chroma v ba", &v_params_buf, &v_slot_b, &v_slot_a);

        self.chroma_sparse_scratch = Some(ChromaSparseScratch {
            uv_w,
            uv_h,
            uv_stride,
            luma_blocks_x,
            flip: false,
            u_params_buf,
            v_params_buf,
            u_slot_a,
            u_slot_b,
            v_slot_a,
            v_slot_b,
            count_buf,
            sparse_buf,
            count_staging,
            sparse_staging,
            u_bg_ab,
            u_bg_ba,
            v_bg_ab,
            v_bg_ba,
        });
        Ok(())
    }

    /// Seeds the VRAM-resident reference U and V planes for subsequent chroma ping-pong calls.
    /// Must be called after `push_sparse_ref` so the chroma bind groups point at luma `mv_buf`.
    pub fn push_chroma_sparse_ref(
        &mut self,
        ref_u: &[u8],
        ref_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
    ) -> Result<(), GpuBackendError> {
        const MAX_CHROMA_SPARSE: u32 = 262_144; // 2 MiB shared cap for U+V
        validate_chroma_inputs(ref_u, ref_v, uv_w, uv_h, uv_stride, luma_blocks_x)?;
        self.ensure_chroma_sparse_scratch(uv_w, uv_h, uv_stride, luma_blocks_x, MAX_CHROMA_SPARSE)?;
        let u_bytes = pack_plane_u32_le(ref_u, uv_stride, uv_h);
        let v_bytes = pack_plane_u32_le(ref_v, uv_stride, uv_h);
        let s = self
            .chroma_sparse_scratch
            .as_mut()
            .expect("chroma_sparse_scratch init");
        s.flip = false;
        self.queue.write_buffer(&s.u_slot_b, 0, &u_bytes);
        self.queue.write_buffer(&s.v_slot_b, 0, &v_bytes);
        Ok(())
    }

    /// Runs VRAM-resident Chroma U+V residual + FDCT8x8 + quantize + sparse atomic output
    /// in a single submission, reading the GPU luma `mv_buf` directly from VRAM with zero MV copy.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chroma_sparse_next(
        &mut self,
        cur_u: &[u8],
        cur_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        q_idx: u8,
    ) -> Result<SparseChromaFrame, GpuBackendError> {
        const MAX_CHROMA_SPARSE: u32 = 262_144;
        const PLANE_V_FLAG: u32 = 0x8000_0000;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU chroma path".to_owned(),
            ));
        }
        validate_chroma_inputs(cur_u, cur_v, uv_w, uv_h, uv_stride, luma_blocks_x)?;
        self.ensure_chroma_sparse_scratch(uv_w, uv_h, uv_stride, luma_blocks_x, MAX_CHROMA_SPARSE)?;

        let uv_blocks_x = uv_w / 8;
        let uv_blocks_y = uv_h / 8;
        let total_blocks = uv_blocks_x * uv_blocks_y;
        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let dc_bias = dc_q >> 1;
        let ac_bias = (ac_q * 3) >> 3;

        let u_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            luma_blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            0,
        ];
        let v_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            luma_blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            PLANE_V_FLAG,
        ];

        let u_bytes = pack_plane_u32_le(cur_u, uv_stride, uv_h);
        let v_bytes = pack_plane_u32_le(cur_v, uv_stride, uv_h);
        let zero_count = 0u32.to_le_bytes();

        let s = self
            .chroma_sparse_scratch
            .as_mut()
            .expect("chroma_sparse_scratch init");
        let flip = s.flip;

        if !flip {
            self.queue.write_buffer(&s.u_slot_a, 0, &u_bytes);
            self.queue.write_buffer(&s.v_slot_a, 0, &v_bytes);
        } else {
            self.queue.write_buffer(&s.u_slot_b, 0, &u_bytes);
            self.queue.write_buffer(&s.v_slot_b, 0, &v_bytes);
        }
        self.queue
            .write_buffer(&s.u_params_buf, 0, &u32_slice_to_le_bytes(&u_params));
        self.queue
            .write_buffer(&s.v_params_buf, 0, &u32_slice_to_le_bytes(&v_params));
        self.queue.write_buffer(&s.count_buf, 0, &zero_count);

        let (u_bg, v_bg) = if !flip {
            (&s.u_bg_ab, &s.v_bg_ab)
        } else {
            (&s.u_bg_ba, &s.v_bg_ba)
        };
        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chroma_sparse encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chroma_sparse U+V pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.chroma_sparse_pipeline);
            pass.set_bind_group(0, u_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_bind_group(0, v_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.count_buf, 0, &s.count_staging, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        // Two-step readback: fetch total_nz (4 B) first, then copy only the populated prefix.
        let c_slice = s.count_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        c_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let c_data = c_slice.get_mapped_range();
        let total_nz = u32::from_le_bytes([c_data[0], c_data[1], c_data[2], c_data[3]]);
        drop(c_data);
        s.count_staging.unmap();
        if total_nz > MAX_CHROMA_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "chroma sparse GPU output overflowed: total_nz={total_nz} > cap={MAX_CHROMA_SPARSE}"
            )));
        }

        let keep = total_nz as usize;
        let raw_entries = read_sparse_prefix(
            &self.device,
            &self.queue,
            &s.sparse_buf,
            &s.sparse_staging,
            keep,
        )?;
        let mut u_entries = Vec::new();
        let mut v_entries = Vec::new();
        for (raw_idx, qcoeff) in raw_entries {
            if (raw_idx & PLANE_V_FLAG) != 0 {
                v_entries.push((raw_idx & !PLANE_V_FLAG, qcoeff));
            } else {
                u_entries.push((raw_idx, qcoeff));
            }
        }
        s.flip = !flip;

        Ok(SparseChromaFrame {
            total_nz,
            u_entries,
            v_entries,
        })
    }

    fn ensure_chroma_full_scratch(
        &mut self,
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        max_sparse: u32,
    ) -> Result<(), GpuBackendError> {
        let full_scratch = self.full_scratch.as_ref().ok_or_else(|| {
            GpuBackendError::DeviceError(
                "call push_full_vram_ref before chroma full pipeline".to_owned(),
            )
        })?;
        let luma_mv = &full_scratch.mv_buf;
        let leaf_origins_buf = &full_scratch.leaf_origins_buf;

        let needs_alloc = match &self.chroma_full_scratch {
            Some(s) => {
                s.uv_w != uv_w
                    || s.uv_h != uv_h
                    || s.uv_stride != uv_stride
                    || s.luma_blocks_x != luma_blocks_x
            }
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }

        let plane_words = ((uv_stride as usize) * (uv_h as usize)).div_ceil(4);
        let plane_bytes_len = (plane_words as u64) * 4;
        let sparse_bytes_len = (max_sparse as u64) * 8;
        let plane_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let mk_params = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 48,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mk_plane = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: plane_bytes_len,
                usage: plane_usage,
                mapped_at_creation: false,
            })
        };

        let u_params_buf = mk_params("chroma full u params");
        let v_params_buf = mk_params("chroma full v params");
        let u_slot_a = mk_plane("chroma full u slot_a");
        let u_slot_b = mk_plane("chroma full u slot_b");
        let u_slot_c = mk_plane("chroma full u slot_c");
        let v_slot_a = mk_plane("chroma full v slot_a");
        let v_slot_b = mk_plane("chroma full v slot_b");
        let v_slot_c = mk_plane("chroma full v slot_c");
        let count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma full count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sparse_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma full sparse"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let count_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma full count staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sparse_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chroma full sparse staging"),
            size: sparse_bytes_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mk_bg = |label,
                     params: &wgpu::Buffer,
                     cur: &wgpu::Buffer,
                     refb: &wgpu::Buffer,
                     recon: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.full_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: refb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: luma_mv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sparse_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: recon.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: leaf_origins_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let u_bg_ab = mk_bg(
            "chroma full u ab",
            &u_params_buf,
            &u_slot_a,
            &u_slot_b,
            &u_slot_c,
        );
        let u_bg_ba = mk_bg(
            "chroma full u ba",
            &u_params_buf,
            &u_slot_a,
            &u_slot_c,
            &u_slot_b,
        );
        let v_bg_ab = mk_bg(
            "chroma full v ab",
            &v_params_buf,
            &v_slot_a,
            &v_slot_b,
            &v_slot_c,
        );
        let v_bg_ba = mk_bg(
            "chroma full v ba",
            &v_params_buf,
            &v_slot_a,
            &v_slot_c,
            &v_slot_b,
        );

        self.chroma_full_scratch = Some(ChromaFullScratch {
            uv_w,
            uv_h,
            uv_stride,
            luma_blocks_x,
            flip: false,
            u_params_buf,
            v_params_buf,
            u_slot_a,
            v_slot_a,
            u_slot_b,
            v_slot_b,
            count_buf,
            sparse_buf,
            count_staging,
            sparse_staging,
            u_bg_ab,
            u_bg_ba,
            v_bg_ab,
            v_bg_ba,
        });
        Ok(())
    }

    /// Seeds the closed-loop VRAM-resident reconstructed U and V reference planes.
    pub fn push_chroma_full_ref(
        &mut self,
        ref_u: &[u8],
        ref_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
    ) -> Result<(), GpuBackendError> {
        const MAX_CHROMA_SPARSE: u32 = 262_144;
        validate_chroma_inputs(ref_u, ref_v, uv_w, uv_h, uv_stride, luma_blocks_x)?;
        self.ensure_chroma_full_scratch(uv_w, uv_h, uv_stride, luma_blocks_x, MAX_CHROMA_SPARSE)?;
        let u_bytes = pack_plane_u32_le(ref_u, uv_stride, uv_h);
        let v_bytes = pack_plane_u32_le(ref_v, uv_stride, uv_h);
        let s = self
            .chroma_full_scratch
            .as_mut()
            .expect("chroma_full_scratch init");
        s.flip = false; // ref in slot_b, recon written to slot_c
        self.queue.write_buffer(&s.u_slot_b, 0, &u_bytes);
        self.queue.write_buffer(&s.v_slot_b, 0, &v_bytes);
        Ok(())
    }

    /// Runs closed-loop Chroma U+V (**residual + FDCT8x8 + quant + sparse + IDCT8x8 recon**)
    /// in a single submission using non-aliasing triple buffers per plane.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chroma_full_next(
        &mut self,
        cur_u: &[u8],
        cur_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        q_idx: u8,
    ) -> Result<SparseChromaFrame, GpuBackendError> {
        self.run_chroma_full_inner(
            cur_u,
            cur_v,
            uv_w,
            uv_h,
            uv_stride,
            luma_blocks_x,
            q_idx,
            false,
            false,
        )
    }

    /// Adaptive-split variant of [`Self::run_chroma_full_next`] that looks up the leaf origin
    /// per chroma block from `full_scratch.leaf_origins_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chroma_full_adaptive_next(
        &mut self,
        cur_u: &[u8],
        cur_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        q_idx: u8,
    ) -> Result<SparseChromaFrame, GpuBackendError> {
        self.run_chroma_full_inner(
            cur_u,
            cur_v,
            uv_w,
            uv_h,
            uv_stride,
            luma_blocks_x,
            q_idx,
            true,
            false,
        )
    }

    /// Adaptive-split + sub-pixel 8-tap variant of [`Self::run_chroma_full_next`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_chroma_full_adaptive_subpel_next(
        &mut self,
        cur_u: &[u8],
        cur_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        q_idx: u8,
    ) -> Result<SparseChromaFrame, GpuBackendError> {
        self.run_chroma_full_inner(
            cur_u,
            cur_v,
            uv_w,
            uv_h,
            uv_stride,
            luma_blocks_x,
            q_idx,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chroma_full_inner(
        &mut self,
        cur_u: &[u8],
        cur_v: &[u8],
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        luma_blocks_x: u32,
        q_idx: u8,
        use_leaf_origins: bool,
        use_subpel: bool,
    ) -> Result<SparseChromaFrame, GpuBackendError> {
        const MAX_CHROMA_SPARSE: u32 = 262_144;
        const PLANE_V_FLAG: u32 = 0x8000_0000;
        const USE_LEAF_FLAG: u32 = 0x4000_0000;
        const USE_SUBPEL_FLAG: u32 = 0x2000_0000;
        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU chroma path".to_owned(),
            ));
        }
        validate_chroma_inputs(cur_u, cur_v, uv_w, uv_h, uv_stride, luma_blocks_x)?;
        let mode_flag = (if use_leaf_origins { USE_LEAF_FLAG } else { 0 })
            | (if use_subpel { USE_SUBPEL_FLAG } else { 0 });
        self.ensure_chroma_full_scratch(uv_w, uv_h, uv_stride, luma_blocks_x, MAX_CHROMA_SPARSE)?;

        let uv_blocks_x = uv_w / 8;
        let uv_blocks_y = uv_h / 8;
        let total_blocks = uv_blocks_x * uv_blocks_y;
        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let dc_bias = dc_q >> 1;
        let ac_bias = (ac_q * 3) >> 3;

        let u_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            luma_blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            mode_flag,
        ];
        let v_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            luma_blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            PLANE_V_FLAG | mode_flag,
        ];

        let u_bytes = pack_plane_u32_le(cur_u, uv_stride, uv_h);
        let v_bytes = pack_plane_u32_le(cur_v, uv_stride, uv_h);
        let zero_count = 0u32.to_le_bytes();

        let s = self
            .chroma_full_scratch
            .as_mut()
            .expect("chroma_full_scratch init");
        let flip = s.flip;

        self.queue.write_buffer(&s.u_slot_a, 0, &u_bytes);
        self.queue.write_buffer(&s.v_slot_a, 0, &v_bytes);
        self.queue
            .write_buffer(&s.u_params_buf, 0, &u32_slice_to_le_bytes(&u_params));
        self.queue
            .write_buffer(&s.v_params_buf, 0, &u32_slice_to_le_bytes(&v_params));
        self.queue.write_buffer(&s.count_buf, 0, &zero_count);

        let (u_bg, v_bg) = if !flip {
            (&s.u_bg_ab, &s.v_bg_ab)
        } else {
            (&s.u_bg_ba, &s.v_bg_ba)
        };
        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chroma_full encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chroma_full U+V pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.chroma_full_pipeline);
            pass.set_bind_group(0, u_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_bind_group(0, v_bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.count_buf, 0, &s.count_staging, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        // Two-step readback: fetch total_nz (4 B) first, then copy only the populated prefix.
        let c_slice = s.count_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        c_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let c_data = c_slice.get_mapped_range();
        let total_nz = u32::from_le_bytes([c_data[0], c_data[1], c_data[2], c_data[3]]);
        drop(c_data);
        s.count_staging.unmap();
        if total_nz > MAX_CHROMA_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "chroma sparse GPU output overflowed: total_nz={total_nz} > cap={MAX_CHROMA_SPARSE}"
            )));
        }

        let keep = total_nz as usize;
        let raw_entries = read_sparse_prefix(
            &self.device,
            &self.queue,
            &s.sparse_buf,
            &s.sparse_staging,
            keep,
        )?;
        let mut u_entries = Vec::new();
        let mut v_entries = Vec::new();
        for (raw_idx, qcoeff) in raw_entries {
            if (raw_idx & PLANE_V_FLAG) != 0 {
                v_entries.push((raw_idx & !PLANE_V_FLAG, qcoeff));
            } else {
                u_entries.push((raw_idx, qcoeff));
            }
        }
        s.flip = !flip;

        Ok(SparseChromaFrame {
            total_nz,
            u_entries,
            v_entries,
        })
    }

    /// Fused Phase B for adaptive subpel encoding: runs luma `vram_full_8x8` and chroma
    /// `chroma_uv_full` (U+V) in a single GPU submit + count poll, then reads back both
    /// sparse prefixes in a second fused submit + poll (cutting per-frame syncs from 5 to 3).
    #[allow(clippy::too_many_arguments)]
    pub fn run_full_vram_luma_and_chroma_adaptive_subpel_after_me(
        &mut self,
        leaf_origins: &[u32],
        cur_u: &[u8],
        cur_v: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        uv_w: u32,
        uv_h: u32,
        uv_stride: u32,
        q_idx: u8,
    ) -> Result<(SparseVramFrame, SparseChromaFrame), GpuBackendError> {
        const MAX_SPARSE: u32 = 1_048_576;
        const MAX_CHROMA_SPARSE: u32 = 262_144;
        const PLANE_V_FLAG: u32 = 0x8000_0000;
        const USE_LEAF_FLAG: u32 = 0x4000_0000;
        const USE_SUBPEL_FLAG: u32 = 0x2000_0000;

        if q_idx == 0 {
            return Err(GpuBackendError::InvalidDimensions(
                "q_idx must be in 1..=255 for lossy GPU encoding".to_owned(),
            ));
        }
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        let need_leaf = total_blocks as usize;
        if leaf_origins.len() < need_leaf {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "leaf_origins too small: got {}, need {need_leaf}",
                leaf_origins.len()
            )));
        }
        validate_chroma_inputs(cur_u, cur_v, uv_w, uv_h, uv_stride, blocks_x)?;
        let uv_blocks_y = uv_h / 8;
        if uv_blocks_y * 2 > blocks_y {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "chroma blocks_y*2 ({}) exceeds luma_blocks_y ({blocks_y})",
                uv_blocks_y * 2
            )));
        }

        let ls_check = self.full_scratch.as_ref().ok_or_else(|| {
            GpuBackendError::DeviceError("call run_full_vram_me_and_subpel first".into())
        })?;
        if ls_check.width != width || ls_check.height != height || ls_check.stride != stride {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "full_scratch dim mismatch: scratch={}x{}@{}, requested={width}x{height}@{stride}",
                ls_check.width, ls_check.height, ls_check.stride
            )));
        }
        self.ensure_chroma_full_scratch(uv_w, uv_h, uv_stride, blocks_x, MAX_CHROMA_SPARSE)?;

        let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[usize::from(q_idx)]);
        let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[usize::from(q_idx)]);
        let dc_bias = dc_q >> 1;
        let ac_bias = (ac_q * 3) >> 3;
        let luma_tx_params: [u32; 12] = [
            width,
            height,
            stride,
            blocks_x,
            blocks_y,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_SPARSE,
            2, // mv_mode = leaf_origins
            1, // subpel_mode = true
        ];

        let uv_blocks_x = uv_w / 8;
        let uv_blocks_y = uv_h / 8;
        let uv_total_blocks = uv_blocks_x * uv_blocks_y;
        let mode_flag = USE_LEAF_FLAG | USE_SUBPEL_FLAG;
        let u_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            mode_flag,
        ];
        let v_params: [u32; 12] = [
            uv_w,
            uv_h,
            uv_stride,
            uv_blocks_x,
            uv_blocks_y,
            blocks_x,
            dc_q as u32,
            ac_q as u32,
            dc_bias as u32,
            ac_bias as u32,
            MAX_CHROMA_SPARSE,
            PLANE_V_FLAG | mode_flag,
        ];

        let u_bytes = pack_plane_u32_le(cur_u, uv_stride, uv_h);
        let v_bytes = pack_plane_u32_le(cur_v, uv_stride, uv_h);
        let zero_count = 0u32.to_le_bytes();

        let ls = self.full_scratch.as_ref().expect("full_scratch init");
        let cs = self
            .chroma_full_scratch
            .as_ref()
            .expect("chroma_full_scratch init");
        let luma_flip = ls.flip;
        let chroma_flip = cs.flip;

        self.queue.write_buffer(
            &ls.leaf_origins_buf,
            0,
            &u32_slice_to_le_bytes(&leaf_origins[..need_leaf]),
        );
        self.queue.write_buffer(
            &ls.tx_params_buf,
            0,
            &u32_slice_to_le_bytes(&luma_tx_params),
        );
        self.queue.write_buffer(&ls.count_buf, 0, &zero_count);

        self.queue.write_buffer(&cs.u_slot_a, 0, &u_bytes);
        self.queue.write_buffer(&cs.v_slot_a, 0, &v_bytes);
        self.queue
            .write_buffer(&cs.u_params_buf, 0, &u32_slice_to_le_bytes(&u_params));
        self.queue
            .write_buffer(&cs.v_params_buf, 0, &u32_slice_to_le_bytes(&v_params));
        self.queue.write_buffer(&cs.count_buf, 0, &zero_count);

        let full_bg = if !luma_flip {
            &ls.full_bg_ab
        } else {
            &ls.full_bg_ba
        };
        let (u_bg, v_bg) = if !chroma_flip {
            (&cs.u_bg_ab, &cs.v_bg_ab)
        } else {
            (&cs.u_bg_ba, &cs.v_bg_ba)
        };
        let luma_groups = total_blocks.div_ceil(64);
        let uv_groups = uv_total_blocks.div_ceil(64);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fused luma+chroma adaptive subpel encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused luma+chroma pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.full_pipeline);
            pass.set_bind_group(0, full_bg, &[]);
            pass.dispatch_workgroups(luma_groups, 1, 1);
            pass.set_pipeline(&self.chroma_full_pipeline);
            pass.set_bind_group(0, u_bg, &[]);
            pass.dispatch_workgroups(uv_groups, 1, 1);
            pass.set_bind_group(0, v_bg, &[]);
            pass.dispatch_workgroups(uv_groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&ls.count_buf, 0, &ls.count_staging, 0, 4);
        encoder.copy_buffer_to_buffer(&cs.count_buf, 0, &cs.count_staging, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        // Poll #1: read both 4-byte counts together.
        let lc_slice = ls.count_staging.slice(..);
        let cc_slice = cs.count_staging.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        lc_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx1.send(res);
        });
        cc_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let r1 = rx1
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        let r2 = rx2
            .recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))
            .and_then(|r| r.map_err(|e| GpuBackendError::ReadbackError(e.to_string())));
        if let Err(e) = r1.and(r2) {
            ls.count_staging.unmap();
            cs.count_staging.unmap();
            return Err(e);
        }

        let lc_data = lc_slice.get_mapped_range();
        let luma_nz = u32::from_le_bytes([lc_data[0], lc_data[1], lc_data[2], lc_data[3]]);
        drop(lc_data);
        ls.count_staging.unmap();

        let cc_data = cc_slice.get_mapped_range();
        let chroma_nz = u32::from_le_bytes([cc_data[0], cc_data[1], cc_data[2], cc_data[3]]);
        drop(cc_data);
        cs.count_staging.unmap();

        if chroma_nz > MAX_CHROMA_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "chroma sparse GPU output overflowed: total_nz={chroma_nz} > cap={MAX_CHROMA_SPARSE}"
            )));
        }

        if luma_nz > MAX_SPARSE {
            return Err(GpuBackendError::ReadbackError(format!(
                "luma sparse GPU output overflowed: total_nz={luma_nz} > cap={MAX_SPARSE}"
            )));
        }
        let luma_keep = luma_nz as usize;
        let chroma_keep = chroma_nz as usize;
        let mut luma_entries = Vec::with_capacity(luma_keep);
        let mut u_entries = Vec::new();
        let mut v_entries = Vec::new();

        // Poll #2: copy and map both populated sparse prefixes in a single submit + poll.
        if luma_keep > 0 || chroma_keep > 0 {
            let luma_bytes = (luma_keep as u64) * 8;
            let chroma_bytes = (chroma_keep as u64) * 8;
            let mut enc2 = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fused sparse prefix readback encoder"),
                });
            if luma_keep > 0 {
                enc2.copy_buffer_to_buffer(&ls.sparse_buf, 0, &ls.sparse_staging, 0, luma_bytes);
            }
            if chroma_keep > 0 {
                enc2.copy_buffer_to_buffer(&cs.sparse_buf, 0, &cs.sparse_staging, 0, chroma_bytes);
            }
            self.queue.submit(Some(enc2.finish()));

            let l_rx = if luma_keep > 0 {
                let s = ls.sparse_staging.slice(..luma_bytes);
                let (tx, rx) = std::sync::mpsc::channel();
                s.map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
                Some((s, rx))
            } else {
                None
            };
            let c_rx = if chroma_keep > 0 {
                let s = cs.sparse_staging.slice(..chroma_bytes);
                let (tx, rx) = std::sync::mpsc::channel();
                s.map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
                Some((s, rx))
            } else {
                None
            };
            self.device.poll(wgpu::Maintain::Wait);
            if let Some((s, rx)) = l_rx {
                rx.recv()
                    .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
                    .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;
                let data = s.get_mapped_range();
                for chunk in data[..luma_keep * 8].as_chunks::<8>().0 {
                    let idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let qc = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    luma_entries.push((idx, qc));
                }
                drop(data);
                ls.sparse_staging.unmap();
            }
            if let Some((s, rx)) = c_rx {
                rx.recv()
                    .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
                    .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;
                let data = s.get_mapped_range();
                for chunk in data[..chroma_keep * 8].as_chunks::<8>().0 {
                    let raw_idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let qc = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    if (raw_idx & PLANE_V_FLAG) != 0 {
                        v_entries.push((raw_idx & !PLANE_V_FLAG, qc));
                    } else {
                        u_entries.push((raw_idx, qc));
                    }
                }
                drop(data);
                cs.sparse_staging.unmap();
            }
        }

        let mvs = if ls.last_mvs.len() == need_leaf {
            ls.last_mvs.clone()
        } else {
            Vec::new()
        };

        if let Some(ls) = &mut self.full_scratch {
            ls.flip = !luma_flip;
        }
        if let Some(cs) = &mut self.chroma_full_scratch {
            cs.flip = !chroma_flip;
        }

        Ok((
            SparseVramFrame {
                total_nz: luma_nz,
                mvs,
                entries: luma_entries,
            },
            SparseChromaFrame {
                total_nz: chroma_nz,
                u_entries,
                v_entries,
            },
        ))
    }

    /// Runs Pass 2b (`subpel_me.wgsl`, bit-exact VP9 8-tap half-pel -> quarter-pel refinement)
    /// over an 8x8 integer MV grid and returns `(dy_q8, dx_q8, best_sad)` in `1/8`-pel units.
    pub fn compute_subpel_me_grid(
        &mut self,
        cur_y: &[u8],
        ref_y: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        int_mvs: &[MvCandidate],
    ) -> Result<Vec<MvCandidate>, GpuBackendError> {
        validate_me_inputs(cur_y, ref_y, width, height, stride)?;
        let blocks_x = width / 8;
        let blocks_y = height / 8;
        let total_blocks = blocks_x * blocks_y;
        if int_mvs.len() < total_blocks as usize {
            return Err(GpuBackendError::InvalidDimensions(format!(
                "int_mvs too small: got {}, need {total_blocks}",
                int_mvs.len()
            )));
        }

        let need_alloc = !matches!(
            &self.subpel_scratch,
            Some(s) if s.width == width && s.height == height && s.stride == stride
        );
        let plane_bytes = ((stride as usize) * (height as usize)).div_ceil(4) as u64 * 4;
        let mv_bytes_len = (total_blocks as u64) * 8;
        if need_alloc {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel params"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let cur_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel cur_y"),
                size: plane_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ref_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel ref_y"),
                size: plane_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let int_mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel int_mv"),
                size: mv_bytes_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_mv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel out_mv"),
                size: mv_bytes_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subpel staging"),
                size: mv_bytes_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subpel bg"),
                layout: &self.subpel_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: int_mv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_mv_buf.as_entire_binding(),
                    },
                ],
            });
            self.subpel_scratch = Some(SubpelScratch {
                width,
                height,
                stride,
                params_buf,
                cur_buf,
                ref_buf,
                int_mv_buf,
                out_mv_buf,
                staging_buf,
                bg,
            });
        }

        let params: [u32; 8] = [width, height, stride, blocks_x, blocks_y, 0, 0, 0];
        let mut int_mv_words = Vec::with_capacity(total_blocks as usize * 2);
        for mv in &int_mvs[..total_blocks as usize] {
            let packed = (u32::from(mv.dy as u16)) | (u32::from(mv.dx as u16) << 16);
            int_mv_words.push(packed);
            int_mv_words.push(mv.sad);
        }

        let s = self.subpel_scratch.as_ref().expect("subpel_scratch init");
        self.queue
            .write_buffer(&s.params_buf, 0, &u32_slice_to_le_bytes(&params));
        self.queue
            .write_buffer(&s.cur_buf, 0, &pack_plane_u32_le(cur_y, stride, height));
        self.queue
            .write_buffer(&s.ref_buf, 0, &pack_plane_u32_le(ref_y, stride, height));
        self.queue
            .write_buffer(&s.int_mv_buf, 0, &u32_slice_to_le_bytes(&int_mv_words));

        let groups = total_blocks.div_ceil(64);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subpel encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subpel pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.subpel_pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&s.out_mv_buf, 0, &s.staging_buf, 0, mv_bytes_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = s.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?
            .map_err(|e| GpuBackendError::ReadbackError(e.to_string()))?;

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(total_blocks as usize);
        for i in 0..total_blocks as usize {
            let off = i * 8;
            let packed =
                u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            let sad =
                u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            out.push(MvCandidate::from_gpu_words(packed, sad));
        }
        drop(data);
        s.staging_buf.unmap();
        Ok(out)
    }
}

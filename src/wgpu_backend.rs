//! `wgpu` compute execution backend for `vp9rs-gpu`.

use crate::{
    pack_bytes_u32, validate_me_inputs, GpuBackendError, MeConfig, MvCandidate, ME_SAD_WGSL,
};
use std::borrow::Cow;
use wgpu::util::DeviceExt;

/// Holds an active `wgpu` device, queue, and compiled Pass 2 ME compute pipeline.
pub struct WgpuContext {
    pub adapter_name: String,
    pub backend: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    me_pipeline: wgpu::ComputePipeline,
    me_bgl: wgpu::BindGroupLayout,
}

impl WgpuContext {
    /// Initializes a high-performance `wgpu` adapter and compiles the ME shader.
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vp9rs-gpu me_sad.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(ME_SAD_WGSL)),
        });
        let me_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vp9rs-gpu me bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vp9rs-gpu me pipeline layout"),
            bind_group_layouts: &[&me_bgl],
            push_constant_ranges: &[],
        });
        let me_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vp9rs-gpu me pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            device,
            queue,
            me_pipeline,
            me_bgl,
        })
    }

    /// Runs Pass 2 (`me_sad.wgsl`) on the GPU and returns per-8x8-block `(dy, dx, sad)`.
    pub fn compute_me_grid(
        &self,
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
        let params_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cur_words = pack_bytes_u32(cur_y);
        let ref_words = pack_bytes_u32(ref_y);
        let cur_bytes: Vec<u8> = cur_words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ref_bytes: Vec<u8> = ref_words.iter().flat_map(|v| v.to_le_bytes()).collect();

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("me params"),
                contents: &params_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cur_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("me cur_y"),
                contents: &cur_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ref_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("me ref_y"),
                contents: &ref_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_byte_len = (total_blocks as u64) * 8;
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
            pass.set_bind_group(0, &bg, &[]);
            let groups = total_blocks.div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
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
        for chunk in data.chunks_exact(8) {
            let packed_mv = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let sad = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            out.push(MvCandidate::from_gpu_words(packed_mv, sad));
        }
        drop(data);
        staging_buf.unmap();
        Ok(out)
    }
}

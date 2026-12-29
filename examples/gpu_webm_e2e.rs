//! Real moving 1080p end-to-end test:
//! 1. Runs `WgpuContext::run_sparse_pipeline_next` (VRAM ping-pong ME + residual + FDCT8x8 + sparse readback)
//!    on real moving YUV420p frames (reporting true `total_nz`, PCIe savings, and GPU `ms/frame`).
//! 2. Runs the locked `vp9rs_core::backend::PackedFrameAnalysis` -> `encode_from_packed_analysis`
//!    -> `mux_webm_vp9` contract to produce a real `.webm` ready for FFmpeg / `libvpx-vp9` verify.

use std::env;
use std::fs;
use std::time::Instant;
use vp9rs_core::backend::{
    encode_from_packed_analysis, AnalysisBackend, CpuAnalysisBackend, PackedFrameAnalysis,
};
use vp9rs_core::encoder::{LossyConfig, Yuv420Buf, Yuv420Frame};
use vp9rs_core::webm::{mux_webm_vp9, WebmFrame};
use vp9rs_gpu::wgpu_backend::WgpuContext;
use vp9rs_gpu::MeConfig;

fn gen_moving_frame(width: u32, height: u32, t: u32) -> Yuv420Buf {
    let y_len = (width * height) as usize;
    let uv_w = width / 2;
    let uv_h = height / 2;
    let uv_len = (uv_w * uv_h) as usize;
    let mut y = vec![0u8; y_len];
    let mut u = vec![128u8; uv_len];
    let mut v = vec![128u8; uv_len];

    let ox = (t * 4) as i32;
    let oy = (t * 2) as i32;
    for py in 0..height {
        for px in 0..width {
            let sx = px as i32 - ox;
            let sy = py as i32 - oy;
            let grad = ((px * 255 / width) + (py * 128 / height)) as u8;
            let box_hit = (sx >= 240 && sx < 760 && sy >= 180 && sy < 620)
                || (sx >= 1000 && sx < 1520 && sy >= 320 && sy < 780);
            let pattern = if box_hit {
                (((sx ^ sy) * 3) & 0x7F) as u8 + 100
            } else {
                grad.wrapping_add(((t * 3) & 0x0F) as u8)
            };
            y[(py * width + px) as usize] = pattern;
        }
    }
    for py in 0..uv_h {
        for px in 0..uv_w {
            u[(py * uv_w + px) as usize] = (96 + ((px + t * 2) & 0x3F)) as u8;
            v[(py * uv_w + px) as usize] = (112 + ((py + t) & 0x3F)) as u8;
        }
    }
    Yuv420Buf {
        width,
        height,
        y,
        u,
        v,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_webm = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/tmp/gpu_e2e_1080p.webm");
    let num_frames: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let (w, h) = (1920u32, 1080u32);
    let q_idx: u8 = 96;
    let me_cfg = MeConfig { search_range: 8 };
    let lossy_cfg = LossyConfig::new(q_idx);

    let mut ctx = WgpuContext::new().expect("wgpu init");
    println!(
        "adapter={} backend={} frames={num_frames} res={w}x{h} q={q_idx}",
        ctx.adapter_name, ctx.backend
    );

    let frames: Vec<Yuv420Buf> = (0..num_frames).map(|t| gen_moving_frame(w, h, t)).collect();

    // 1. Real moving-sequence GPU sparse ping-pong run
    ctx.push_sparse_ref(&frames[0].y, w, h, w)
        .expect("push ref");
    let mut total_nz_sum: u64 = 0;
    let t_gpu = Instant::now();
    for frame in &frames[1..] {
        let res = ctx
            .run_sparse_pipeline_next(&frame.y, w, h, w, me_cfg, q_idx)
            .expect("sparse gpu");
        total_nz_sum += u64::from(res.total_nz);
    }
    let gpu_elapsed = t_gpu.elapsed();
    let inter_count = (num_frames - 1) as f64;
    let gpu_ms = gpu_elapsed.as_secs_f64() * 1000.0 / inter_count;
    let avg_nz = total_nz_sum as f64 / inter_count;
    let dense_coeffs = ((w / 8) * (h / 8) * 64) as f64;
    let sparsity_pct = (1.0 - avg_nz / dense_coeffs) * 100.0;
    println!(
        "gpu_real_motion_1080p={gpu_ms:.2}ms/frame ({:.1} fps) avg_nz={avg_nz:.0}/{} ({sparsity_pct:.1}% zeros)",
        1000.0 / gpu_ms,
        dense_coeffs as u64
    );

    // 2. End-to-end PackedFrameAnalysis (V9CB) -> encode_from_packed_analysis -> WebM mux
    let mut cpu_backend = CpuAnalysisBackend;
    let mut webm_frames: Vec<WebmFrame> = Vec::with_capacity(num_frames as usize);
    let mut prev_rec: Option<Yuv420Buf> = None;
    let mut total_packed_bytes: usize = 0;
    let t_enc = Instant::now();
    for (i, frame) in frames.iter().enumerate() {
        let f_view = Yuv420Frame {
            width: w,
            height: h,
            y: &frame.y,
            u: &frame.u,
            v: &frame.v,
        };
        let is_key = i == 0;
        let p_view = prev_rec.as_ref().map(|b| b.as_frame());
        let (analysis, rec) = cpu_backend
            .analyze_frame(&f_view, p_view.as_ref(), lossy_cfg)
            .expect("analyze_frame");
        let packed = PackedFrameAnalysis::from_analysis(&analysis);
        total_packed_bytes += packed.coeffs.to_le_bytes().len();
        let pkt = encode_from_packed_analysis(&packed).expect("encode_from_packed_analysis");
        prev_rec = Some(rec);
        webm_frames.push(WebmFrame {
            is_keyframe: is_key,
            timestamp_ms: (i as u64) * 1000 / 30,
            color: pkt,
            alpha: None,
        });
    }
    let webm_bytes = mux_webm_vp9(w, h, 30, 1, false, &webm_frames).expect("mux webm");
    fs::write(out_webm, &webm_bytes).expect("write webm");
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0 / f64::from(num_frames);
    let avg_v9cb_kb = total_packed_bytes as f64 / f64::from(num_frames) / 1024.0;
    println!(
        "packed_v9cb_e2e_webm={out_webm} bytes={} avg_v9cb={avg_v9cb_kb:.1}KB/frame cpu_contract={enc_ms:.2}ms/frame",
        webm_bytes.len()
    );
}

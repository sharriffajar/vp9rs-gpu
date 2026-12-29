//! Real moving 1080p end-to-end test:
//! 1. Runs `WgpuContext::run_sparse_pipeline_next` (VRAM ping-pong ME + residual + FDCT8x8 + sparse readback)
//!    plus GPU `compute_tx8x8_quant` for full-color Chroma UV (`960x540`, `8,040` blocks per plane).
//! 2. Feeds GPU `SparseVramFrame` + GPU Chroma UV directly through
//!    `sparse_gpu_to_frame_analysis_with_scratch` -> `encode_from_analysis` -> `mux_webm_vp9`
//!    (zero `CpuAnalysisBackend` on inter frames, zero `V9CB` pack/unpack roundtrip!)
//!    to produce a real full-color `.webm` ready for FFmpeg / `libvpx-vp9` verify.

use std::env;
use std::fs;
use std::time::Instant;
use vp9rs_core::backend::{
    encode_from_analysis, encode_from_packed_analysis, AnalysisBackend, CpuAnalysisBackend,
    PackedFrameAnalysis,
};
use vp9rs_core::encoder::{LossyConfig, Yuv420Buf, Yuv420Frame};
use vp9rs_core::webm::{mux_webm_vp9, WebmFrame};
use vp9rs_gpu::wgpu_backend::WgpuContext;
use vp9rs_gpu::{
    sparse_gpu_to_frame_analysis_with_scratch, AdapterScratch, ChromaUvCoeffs, MeConfig,
    MvCandidate,
};

fn build_chroma_residuals(
    cur: &[u8],
    prev: &[u8],
    uv_w: usize,
    uv_h: usize,
    luma_mi_cols: usize,
    mvs: &[MvCandidate],
    out: &mut Vec<i32>,
) {
    let bx_count = uv_w / 8;
    let by_count = uv_h / 8;
    out.clear();
    out.resize(bx_count * by_count * 64, 0);
    let max_x = uv_w as i32 - 8;
    let max_y = uv_h as i32 - 8;

    for by in 0..by_count {
        let y0 = by * 8;
        for bx in 0..bx_count {
            let x0 = bx * 8;
            let mv = mvs[(by * 2) * luma_mi_cols + (bx * 2)];
            let ry0 = (y0 as i32 + i32::from(mv.dy) / 2).clamp(0, max_y) as usize;
            let rx0 = (x0 as i32 + i32::from(mv.dx) / 2).clamp(0, max_x) as usize;
            let dst_base = (by * bx_count + bx) * 64;
            for r in 0..8 {
                let c_off = (y0 + r) * uv_w + x0;
                let r_off = (ry0 + r) * uv_w + rx0;
                for c in 0..8 {
                    out[dst_base + r * 8 + c] =
                        i32::from(cur[c_off + c]) - i32::from(prev[r_off + c]);
                }
            }
        }
    }
}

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

    // 1. Real moving-sequence GPU sparse ping-pong -> direct adapter -> PackedFrameAnalysis -> WebM
    ctx.push_sparse_ref(&frames[0].y, w, h, w)
        .expect("push ref");
    let mut cpu_backend = CpuAnalysisBackend;
    let kf_view = Yuv420Frame {
        width: w,
        height: h,
        y: &frames[0].y,
        u: &frames[0].u,
        v: &frames[0].v,
    };
    let (kf_analysis, kf_rec) = cpu_backend
        .analyze_frame(&kf_view, None, lossy_cfg)
        .expect("analyze keyframe");
    let kf_packed = PackedFrameAnalysis::from_analysis(&kf_analysis);
    let kf_pkt = encode_from_packed_analysis(&kf_packed).expect("encode keyframe");

    let mut direct_frames: Vec<WebmFrame> = Vec::with_capacity(num_frames as usize);
    direct_frames.push(WebmFrame {
        is_keyframe: true,
        timestamp_ms: 0,
        color: kf_pkt,
        alpha: None,
    });

    let mut total_nz_sum: u64 = 0;
    let mut gpu_luma_secs = 0.0f64;
    let mut gpu_chroma_secs = 0.0f64;
    let mut adapter_enc_secs = 0.0f64;
    let mut scratch = AdapterScratch::new();
    let mut u_res = Vec::<i32>::new();
    let mut v_res = Vec::<i32>::new();
    let uv_w = (w / 2) as usize;
    let uv_h = (h / 2) as usize;
    let luma_mi_cols = (w / 8) as usize;

    for (i, frame) in frames[1..].iter().enumerate() {
        let prev = &frames[i];
        let t0 = Instant::now();
        let res = ctx
            .run_sparse_pipeline_next(&frame.y, w, h, w, me_cfg, q_idx)
            .expect("sparse gpu");
        gpu_luma_secs += t0.elapsed().as_secs_f64();
        total_nz_sum += u64::from(res.total_nz);

        let tc = Instant::now();
        build_chroma_residuals(
            &frame.u,
            &prev.u,
            uv_w,
            uv_h,
            luma_mi_cols,
            &res.mvs,
            &mut u_res,
        );
        build_chroma_residuals(
            &frame.v,
            &prev.v,
            uv_w,
            uv_h,
            luma_mi_cols,
            &res.mvs,
            &mut v_res,
        );
        let u_q = ctx
            .compute_tx8x8_quant(&u_res, q_idx)
            .expect("gpu chroma u tx8x8");
        let v_q = ctx
            .compute_tx8x8_quant(&v_res, q_idx)
            .expect("gpu chroma v tx8x8");
        gpu_chroma_secs += tc.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let analysis = sparse_gpu_to_frame_analysis_with_scratch(
            w,
            h,
            false,
            q_idx,
            &res.as_view(),
            Some(ChromaUvCoeffs {
                u_8: &u_q,
                v_8: &v_q,
            }),
            &mut scratch,
        )
        .expect("sparse_gpu_to_frame_analysis_with_scratch");
        let pkt = encode_from_analysis(&analysis).expect("encode gpu analysis");
        adapter_enc_secs += t1.elapsed().as_secs_f64();

        direct_frames.push(WebmFrame {
            is_keyframe: false,
            timestamp_ms: ((i + 1) as u64) * 1000 / 30,
            color: pkt,
            alpha: None,
        });
    }
    let inter_count = (num_frames - 1) as f64;
    let gpu_ms = gpu_luma_secs * 1000.0 / inter_count;
    let chroma_ms = gpu_chroma_secs * 1000.0 / inter_count;
    let adapt_ms = adapter_enc_secs * 1000.0 / inter_count;
    let avg_nz = total_nz_sum as f64 / inter_count;
    let dense_coeffs = ((w / 8) * (h / 8) * 64) as f64;
    let sparsity_pct = (1.0 - avg_nz / dense_coeffs) * 100.0;

    let direct_webm = mux_webm_vp9(w, h, 30, 1, false, &direct_frames).expect("mux direct webm");
    let direct_path = out_webm.replace(".webm", "_direct_gpu.webm");
    let direct_path = if direct_path == out_webm {
        format!("{out_webm}_direct_gpu.webm")
    } else {
        direct_path
    };
    fs::write(&direct_path, &direct_webm).expect("write direct webm");
    println!(
        "gpu_real_motion_1080p={gpu_ms:.2}ms/frame ({:.1} fps) avg_nz={avg_nz:.0}/{} ({sparsity_pct:.1}% zeros)",
        1000.0 / gpu_ms,
        dense_coeffs as u64
    );
    println!(
        "gpu_chroma_uv_960x540={chroma_ms:.2}ms/frame ({:.1} fps, U+V residual+tx8x8)",
        1000.0 / chroma_ms
    );
    println!(
        "gpu_direct_adapter_1080p={adapt_ms:.2}ms/frame (zero-roundtrip+scratch+entropy) webm={direct_path} bytes={}",
        direct_webm.len()
    );

    // 2. Reference CPU PackedFrameAnalysis (V9CB) -> encode_from_packed_analysis -> WebM mux
    let mut webm_frames: Vec<WebmFrame> = Vec::with_capacity(num_frames as usize);
    let mut prev_rec: Option<Yuv420Buf> = Some(kf_rec);
    webm_frames.push(WebmFrame {
        is_keyframe: true,
        timestamp_ms: 0,
        color: encode_from_packed_analysis(&kf_packed).expect("encode keyframe"),
        alpha: None,
    });
    let mut total_packed_bytes: usize = kf_packed.coeffs.to_le_bytes().len();
    let t_enc = Instant::now();
    for (i, frame) in frames[1..].iter().enumerate() {
        let f_view = Yuv420Frame {
            width: w,
            height: h,
            y: &frame.y,
            u: &frame.u,
            v: &frame.v,
        };
        let p_view = prev_rec.as_ref().map(|b| b.as_frame());
        let (analysis, rec) = cpu_backend
            .analyze_frame(&f_view, p_view.as_ref(), lossy_cfg)
            .expect("analyze_frame");
        let packed = PackedFrameAnalysis::from_analysis(&analysis);
        total_packed_bytes += packed.coeffs.to_le_bytes().len();
        let pkt = encode_from_packed_analysis(&packed).expect("encode_from_packed_analysis");
        prev_rec = Some(rec);
        webm_frames.push(WebmFrame {
            is_keyframe: false,
            timestamp_ms: ((i + 1) as u64) * 1000 / 30,
            color: pkt,
            alpha: None,
        });
    }
    let webm_bytes = mux_webm_vp9(w, h, 30, 1, false, &webm_frames).expect("mux webm");
    fs::write(out_webm, &webm_bytes).expect("write webm");
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0 / inter_count;
    let avg_v9cb_kb = total_packed_bytes as f64 / f64::from(num_frames) / 1024.0;
    println!(
        "packed_v9cb_e2e_webm={out_webm} bytes={} avg_v9cb={avg_v9cb_kb:.1}KB/frame cpu_contract={enc_ms:.2}ms/frame",
        webm_bytes.len()
    );
}

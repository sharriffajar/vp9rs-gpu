//! Real moving 1080p end-to-end test:
//! 1. Runs `WgpuContext::run_sparse_pipeline_next` (VRAM ping-pong ME + residual + FDCT8x8 + sparse readback)
//!    plus VRAM-resident `WgpuContext::run_chroma_sparse_next` (U+V residual + FDCT8x8 + sparse atomic
//!    output reading luma `mv_buf` directly from VRAM, single submit).
//! 2. Feeds GPU `SparseVramFrame` + sparse GPU Chroma UV directly through
//!    `sparse_gpu_to_frame_analysis_with_scratch` -> `encode_from_analysis` -> `mux_webm_vp9`
//!    (zero `CpuAnalysisBackend` on inter frames, zero `V9CB` pack/unpack roundtrip!)
//!    to produce a real full-color `.webm` ready for FFmpeg / `libvpx-vp9` verify.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use vp9rs_core::backend::{
    encode_from_analysis, encode_from_packed_analysis, AnalysisBackend, CpuAnalysisBackend,
    PackedFrameAnalysis,
};
use vp9rs_core::encoder::{LossyConfig, Yuv420Buf, Yuv420Frame};
use vp9rs_core::webm::{mux_webm_vp9_into, WebmFrame};
use vp9rs_gpu::wgpu_backend::WgpuContext;
use vp9rs_gpu::{
    compute_adaptive_splits_from_mvs, sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch,
    AdapterScratch, ChromaUvCoeffs, MeConfig,
};

fn scatter_sparse(entries: &[(u32, i32)], grid: &mut [i32]) {
    for &(idx, qc) in entries {
        let i = idx as usize;
        if i < grid.len() {
            grid[i] = qc;
        }
    }
}

fn clear_sparse(entries: &[(u32, i32)], grid: &mut [i32]) {
    for &(idx, _) in entries {
        let i = idx as usize;
        if i < grid.len() {
            grid[i] = 0;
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
            let box_hit = ((240..760).contains(&sx) && (180..620).contains(&sy))
                || ((1000..1520).contains(&sx) && (320..780).contains(&sy));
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

fn read_one_yuv_frame(file: &mut File, width: u32, height: u32, buf: &mut Yuv420Buf) -> bool {
    if file.read_exact(&mut buf.y).is_err() {
        return false;
    }
    file.read_exact(&mut buf.u).expect("read u plane");
    file.read_exact(&mut buf.v).expect("read v plane");
    buf.width = width;
    buf.height = height;
    true
}

fn load_yuv_frames(path: &str, width: u32, height: u32, max_frames: usize) -> Vec<Yuv420Buf> {
    let y_len = (width * height) as usize;
    let uv_len = ((width / 2) * (height / 2)) as usize;
    let mut file = File::open(path).expect("open input yuv");
    let mut frames = Vec::with_capacity(max_frames);
    for _ in 0..max_frames {
        let mut y = vec![0u8; y_len];
        let mut u = vec![0u8; uv_len];
        let mut v = vec![0u8; uv_len];
        if file.read_exact(&mut y).is_err() {
            break;
        }
        file.read_exact(&mut u).expect("read u plane");
        file.read_exact(&mut v).expect("read v plane");
        frames.push(Yuv420Buf {
            width,
            height,
            y,
            u,
            v,
        });
    }
    frames
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_webm = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/tmp/gpu_e2e_1080p.webm");
    let num_frames: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let input_yuv = args.get(3).map(String::as_str);
    let stream_only = args.iter().any(|s| s == "--stream");
    let fast_entropy = args.iter().any(|s| s == "--fast-entropy");
    let (w, h) = (1920u32, 1080u32);
    let q_idx: u8 = 96;
    let me_cfg = MeConfig { search_range: 8 };
    let lossy_cfg = LossyConfig::new(q_idx);

    let mut ctx = WgpuContext::new().expect("wgpu init");
    if ctx.is_software_adapter && std::env::var_os("VP9RS_GPU_ALLOW_SOFTWARE").is_none() {
        panic!(
            "refusing software adapter '{}' ({}) for GPU e2e benchmark; configure hardware Vulkan ICD (e.g. scripts/colab_setup_vulkan.sh) or set VP9RS_GPU_ALLOW_SOFTWARE=1",
            ctx.adapter_name, ctx.backend
        );
    }
    let uv_w = w / 2;
    let uv_h = h / 2;
    let luma_bx = w / 8;
    let mut cpu_backend = CpuAnalysisBackend;

    if stream_only {
        let path = input_yuv.expect("--stream requires <input.yuv>");
        let mut file = File::open(path).expect("open input yuv");
        let y_len = (w * h) as usize;
        let uv_len = (uv_w * uv_h) as usize;
        let mut frame = Yuv420Buf {
            width: w,
            height: h,
            y: vec![0u8; y_len],
            u: vec![0u8; uv_len],
            v: vec![0u8; uv_len],
        };
        assert!(read_one_yuv_frame(&mut file, w, h, &mut frame), "empty yuv");
        let (kf_analysis, kf_rec) = cpu_backend
            .analyze_frame(&frame.as_frame(), None, lossy_cfg)
            .expect("analyze keyframe");
        let kf_pkt = encode_from_analysis(&kf_analysis).expect("encode keyframe");
        ctx.push_full_vram_ref(&kf_rec.y, w, h, w)
            .expect("push full vram ref");
        ctx.push_chroma_full_ref(&kf_rec.u, &kf_rec.v, uv_w, uv_h, uv_w, luma_bx)
            .expect("push chroma full ref");
        drop(kf_analysis);
        drop(kf_rec);

        let mut direct_frames = vec![WebmFrame {
            is_keyframe: true,
            timestamp_ms: 0,
            color: kf_pkt,
            alpha: None,
        }];
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 8);
        type RawFrameJob = (
            u32,
            vp9rs_gpu::wgpu_backend::SparseVramFrame,
            vp9rs_gpu::wgpu_backend::SparseChromaFrame,
            Vec<bool>,
            Vec<u32>,
        );
        let (work_tx, work_rx) = mpsc::sync_channel::<RawFrameJob>(workers * 2);
        let work_rx = Arc::new(Mutex::new(work_rx));
        let (done_tx, done_rx) = mpsc::channel::<(u32, WebmFrame)>();

        let mut count = 1u32;
        let t_all = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let rx = Arc::clone(&work_rx);
                let tx = done_tx.clone();
                scope.spawn(move || {
                    let mut scratch = AdapterScratch::new();
                    let mut u_q_grid = vec![0i32; ((uv_w / 8) * (uv_h / 8) * 64) as usize];
                    let mut v_q_grid = vec![0i32; ((uv_w / 8) * (uv_h / 8) * 64) as usize];
                    loop {
                        let item = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        let Ok((idx, res, chroma_res, splits, leaf_origins)) = item else {
                            break;
                        };
                        scatter_sparse(&chroma_res.u_entries, &mut u_q_grid);
                        scatter_sparse(&chroma_res.v_entries, &mut v_q_grid);
                        let mut analysis =
                            sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch(
                                w,
                                h,
                                false,
                                q_idx,
                                &res.as_view(),
                                Some(ChromaUvCoeffs {
                                    u_8: &u_q_grid,
                                    v_8: &v_q_grid,
                                }),
                                &splits,
                                &leaf_origins,
                                &mut scratch,
                            )
                            .expect("adapter");
                        if fast_entropy {
                            analysis.cfg.adaptive_probs = false;
                        }
                        clear_sparse(&chroma_res.u_entries, &mut u_q_grid);
                        clear_sparse(&chroma_res.v_entries, &mut v_q_grid);
                        let pkt = encode_from_analysis(&analysis).expect("encode");
                        let _ = tx.send((
                            idx,
                            WebmFrame {
                                is_keyframe: false,
                                timestamp_ms: u64::from(idx) * 1000 / 30,
                                color: pkt,
                                alpha: None,
                            },
                        ));
                    }
                });
            }
            drop(done_tx);

            while count < num_frames && read_one_yuv_frame(&mut file, w, h, &mut frame) {
                let mvs = ctx
                    .run_full_vram_me_and_subpel(&frame.y, w, h, w, me_cfg)
                    .expect("me+subpel");
                let (splits, leaf_origins) =
                    compute_adaptive_splits_from_mvs(w, h, &mvs).expect("splits");
                let (res, chroma_res) = ctx
                    .run_full_vram_luma_and_chroma_adaptive_subpel_after_me(
                        &leaf_origins,
                        &frame.u,
                        &frame.v,
                        w,
                        h,
                        w,
                        uv_w,
                        uv_h,
                        uv_w,
                        q_idx,
                    )
                    .expect("fused luma+chroma adaptive subpel");
                work_tx
                    .send((count, res, chroma_res, splits, leaf_origins))
                    .expect("send work");
                count += 1;
            }
            drop(work_tx);
        });
        let mut encoded: Vec<(u32, WebmFrame)> = done_rx.into_iter().collect();
        encoded.sort_by_key(|(idx, _)| *idx);
        for (_, wf) in encoded {
            direct_frames.push(wf);
        }
        {
            let mut f = BufWriter::new(File::create(out_webm).expect("create webm"));
            mux_webm_vp9_into(w, h, 30, 1, false, &direct_frames, &mut f).expect("mux webm");
        }
        let elapsed_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let bytes = fs::metadata(out_webm).expect("stat").len();
        let ms_per_frame = elapsed_ms / f64::from((count - 1).max(1));
        println!(
            "stream_mode=OK workers={workers} frames={count} elapsed_ms={elapsed_ms:.1} ms_per_frame={ms_per_frame:.2} fps={:.2} bytes={bytes}",
            1000.0 / ms_per_frame
        );
        return;
    }

    let frames: Vec<Yuv420Buf> = match input_yuv {
        Some(path) => load_yuv_frames(path, w, h, num_frames as usize),
        None => (0..num_frames).map(|t| gen_moving_frame(w, h, t)).collect(),
    };
    let num_frames = frames.len() as u32;
    assert!(num_frames >= 2, "need at least 2 frames");
    let src_label = input_yuv.unwrap_or("synthetic");
    println!(
        "adapter={} backend={} src={src_label} frames={num_frames} res={w}x{h} q={q_idx}",
        ctx.adapter_name, ctx.backend
    );

    // 1. Real moving-sequence closed-loop full VRAM pipeline (IDCT8x8 recon + superblock MV)
    //    -> VRAM chroma U+V (superblock MV) -> direct adapter -> FrameAnalysis -> streaming WebM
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

    // Seed GPU reference planes with the EXACT reconstructed keyframe (zero open-loop drift!).
    ctx.push_full_vram_ref(&kf_rec.y, w, h, w)
        .expect("push full vram ref");
    ctx.push_chroma_full_ref(&kf_rec.u, &kf_rec.v, uv_w, uv_h, uv_w, luma_bx)
        .expect("push chroma full ref");

    let mut direct_frames: Vec<WebmFrame> = Vec::with_capacity(num_frames as usize);
    direct_frames.push(WebmFrame {
        is_keyframe: true,
        timestamp_ms: 0,
        color: kf_pkt,
        alpha: None,
    });

    let mut total_nz_sum: u64 = 0;
    let mut chroma_nz_sum: u64 = 0;
    let mut gpu_luma_secs = 0.0f64;
    let gpu_chroma_secs = 0.0f64;
    let mut adapter_enc_secs = 0.0f64;
    let mut scratch = AdapterScratch::new();
    let uv_len = ((uv_w / 8) * (uv_h / 8) * 64) as usize;
    let mut u_q_grid = vec![0i32; uv_len];
    let mut v_q_grid = vec![0i32; uv_len];

    for (i, frame) in frames[1..].iter().enumerate() {
        let t0 = Instant::now();
        let mvs = ctx
            .run_full_vram_me_and_subpel(&frame.y, w, h, w, me_cfg)
            .expect("full vram me+subpel");
        let (splits, leaf_origins) =
            compute_adaptive_splits_from_mvs(w, h, &mvs).expect("compute adaptive splits");
        let (res, chroma_res) = ctx
            .run_full_vram_luma_and_chroma_adaptive_subpel_after_me(
                &leaf_origins,
                &frame.u,
                &frame.v,
                w,
                h,
                w,
                uv_w,
                uv_h,
                uv_w,
                q_idx,
            )
            .expect("fused luma+chroma adaptive subpel gpu");
        gpu_luma_secs += t0.elapsed().as_secs_f64();
        total_nz_sum += u64::from(res.total_nz);
        chroma_nz_sum += u64::from(chroma_res.total_nz);

        let t1 = Instant::now();
        scatter_sparse(&chroma_res.u_entries, &mut u_q_grid);
        scatter_sparse(&chroma_res.v_entries, &mut v_q_grid);
        let analysis = sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch(
            w,
            h,
            false,
            q_idx,
            &res.as_view(),
            Some(ChromaUvCoeffs {
                u_8: &u_q_grid,
                v_8: &v_q_grid,
            }),
            &splits,
            &leaf_origins,
            &mut scratch,
        )
        .expect("sparse_gpu_to_frame_analysis_adaptive_subpel_with_scratch");
        clear_sparse(&chroma_res.u_entries, &mut u_q_grid);
        clear_sparse(&chroma_res.v_entries, &mut v_q_grid);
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
    let avg_c_nz = chroma_nz_sum as f64 / inter_count;
    let dense_coeffs = ((w / 8) * (h / 8) * 64) as f64;
    let dense_c_coeffs = ((uv_w / 8) * (uv_h / 8) * 64 * 2) as f64;
    let sparsity_pct = (1.0 - avg_nz / dense_coeffs) * 100.0;
    let c_sparsity_pct = (1.0 - avg_c_nz / dense_c_coeffs) * 100.0;

    let direct_path = out_webm.replace(".webm", "_direct_gpu.webm");
    let direct_path = if direct_path == out_webm {
        format!("{out_webm}_direct_gpu.webm")
    } else {
        direct_path
    };
    {
        let mut f = BufWriter::new(File::create(&direct_path).expect("create direct webm"));
        mux_webm_vp9_into(w, h, 30, 1, false, &direct_frames, &mut f).expect("mux direct webm");
    }
    let direct_bytes = fs::metadata(&direct_path).expect("stat direct webm").len();
    println!(
        "gpu_real_motion_1080p={gpu_ms:.2}ms/frame ({:.1} fps) avg_nz={avg_nz:.0}/{} ({sparsity_pct:.1}% zeros)",
        1000.0 / gpu_ms,
        dense_coeffs as u64
    );
    println!(
        "gpu_chroma_uv_vram_960x540={chroma_ms:.2}ms/frame ({:.1} fps) avg_nz={avg_c_nz:.0}/{} ({c_sparsity_pct:.1}% zeros)",
        1000.0 / chroma_ms,
        dense_c_coeffs as u64
    );
    println!(
        "gpu_direct_adapter_1080p={adapt_ms:.2}ms/frame (zero-roundtrip+scratch+entropy) webm={direct_path} bytes={direct_bytes}"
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
    {
        let mut f = BufWriter::new(File::create(out_webm).expect("create webm"));
        mux_webm_vp9_into(w, h, 30, 1, false, &webm_frames, &mut f).expect("mux webm");
    }
    let webm_len = fs::metadata(out_webm).expect("stat webm").len();
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0 / inter_count;
    let avg_v9cb_kb = total_packed_bytes as f64 / f64::from(num_frames) / 1024.0;
    println!(
        "packed_v9cb_e2e_webm={out_webm} bytes={webm_len} avg_v9cb={avg_v9cb_kb:.1}KB/frame cpu_contract={enc_ms:.2}ms/frame"
    );
}

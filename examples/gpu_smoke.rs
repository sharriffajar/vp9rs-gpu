//! Bit-exact parity + end-to-end 1080p benchmark for Passes 2, 4, and 5 on a real GPU.

use std::time::Instant;
use vp9rs_gpu::wgpu_backend::WgpuContext;
use vp9rs_gpu::{
    cpu_reference_idct8x8_add, cpu_reference_lf_apply, cpu_reference_lf_apply_vert,
    cpu_reference_lf_mask, cpu_reference_me_grid, cpu_reference_tx8x8_quant, MeConfig,
};

fn main() {
    let mut ctx = WgpuContext::new().expect("failed to initialize wgpu context");
    if ctx.is_software_adapter && std::env::var_os("VP9RS_GPU_ALLOW_SOFTWARE").is_none() {
        panic!(
            "refusing software adapter '{}' ({}) for GPU smoke benchmark; configure hardware Vulkan ICD (e.g. scripts/colab_setup_vulkan.sh) or set VP9RS_GPU_ALLOW_SOFTWARE=1",
            ctx.adapter_name, ctx.backend
        );
    }
    println!("adapter={} backend={}", ctx.adapter_name, ctx.backend);

    // 1. Parity checks at 256x256
    let (pw, ph) = (256u32, 256u32);
    let mut ref_p = vec![0u8; (pw * ph) as usize];
    for y in 0..ph {
        for x in 0..pw {
            ref_p[(y * pw + x) as usize] = ((x * 7 + y * 13) & 0xFF) as u8;
        }
    }
    let mut cur_p = vec![0u8; (pw * ph) as usize];
    for y in 0..ph {
        for x in 0..pw {
            let sy = (y as i32 + 2).clamp(0, ph as i32 - 1) as u32;
            let sx = (x as i32 - 4).clamp(0, pw as i32 - 1) as u32;
            cur_p[(y * pw + x) as usize] = ref_p[(sy * pw + sx) as usize];
        }
    }
    let cfg = MeConfig { search_range: 8 };
    let cpu_mvs = cpu_reference_me_grid(&cur_p, &ref_p, pw, ph, pw, cfg).expect("cpu me");
    let gpu_mvs = ctx
        .compute_me_grid(&cur_p, &ref_p, pw, ph, pw, cfg)
        .expect("gpu me");
    assert_eq!(cpu_mvs, gpu_mvs, "Pass 2 ME parity mismatch!");
    println!("parity_pass2_me=OK blocks={}", gpu_mvs.len());

    let mut res = vec![0i32; 1024 * 64];
    for (i, v) in res.iter_mut().enumerate() {
        *v = ((i as i32 * 37) % 255) - 127;
    }
    let cpu_tx = cpu_reference_tx8x8_quant(&res, 96);
    let gpu_tx = ctx.compute_tx8x8_quant(&res, 96).expect("gpu tx");
    assert_eq!(cpu_tx, gpu_tx, "Pass 4 TX8x8+quant parity mismatch!");
    println!("parity_pass4_tx8x8=OK blocks={}", res.len() / 64);

    let cpu_lf = cpu_reference_lf_mask(&cur_p, pw, ph, pw, 16, 48);
    let gpu_lf = ctx
        .compute_lf_mask(&cur_p, pw, ph, pw, 16, 48)
        .expect("gpu lf");
    assert_eq!(cpu_lf, gpu_lf, "Pass 5 LF mask parity mismatch!");
    println!("parity_pass5_lf_mask=OK edges={}", gpu_lf.len());

    // 2. 1080p end-to-end timings with persistent buffer reuse (upload + compute + readback)
    let (w, h) = (1920u32, 1080u32);
    let mut ref_hd = vec![0u8; (w * h) as usize];
    let mut cur_hd = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            ref_hd[(y * w + x) as usize] = ((x * 5 + y * 11) & 0xFF) as u8;
            let sy = (y as i32 + 4).clamp(0, h as i32 - 1) as u32;
            let sx = (x as i32 - 2).clamp(0, w as i32 - 1) as u32;
            cur_hd[(y * w + x) as usize] = ((sx * 5 + sy * 11) & 0xFF) as u8;
        }
    }
    let total_blocks = ((w / 8) * (h / 8)) as usize;
    let res_hd: Vec<i32> = (0..(total_blocks * 64))
        .map(|i| ((i as i32 * 29) % 255) - 127)
        .collect();

    // Warmup allocates reusable scratch buffers once.
    let _ = ctx
        .compute_me_grid(&cur_hd, &ref_hd, w, h, w, cfg)
        .expect("me warmup");
    let _ = ctx.compute_tx8x8_quant(&res_hd, 96).expect("tx warmup");
    let _ = ctx
        .compute_lf_mask(&cur_hd, w, h, w, 16, 48)
        .expect("lf warmup");

    let iters = 10u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_me_grid(&cur_hd, &ref_hd, w, h, w, cfg)
            .expect("me");
    }
    let me_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = ctx.compute_tx8x8_quant(&res_hd, 96).expect("tx");
    }
    let tx_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = ctx.compute_lf_mask(&cur_hd, w, h, w, 16, 48).expect("lf");
    }
    let lf_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    println!("me_1080p_reused={me_ms:.2}ms ({:.1} fps)", 1000.0 / me_ms);
    println!(
        "tx8x8_1080p_reused={tx_ms:.2}ms ({:.1} fps)",
        1000.0 / tx_ms
    );
    println!(
        "lf_mask_1080p_reused={lf_ms:.2}ms ({:.1} fps)",
        1000.0 / lf_ms
    );

    // 3. Fused VRAM-resident pipeline (Pass 2 ME -> Pass 3+4 residual + FDCT8x8 + quant)
    let fused_p = ctx
        .run_vram_pipeline(&cur_p, &ref_p, pw, ph, pw, cfg, 96)
        .expect("fused parity");
    assert_eq!(fused_p.mvs, gpu_mvs, "fused ME mismatch!");
    assert_eq!(
        fused_p.qcoeffs.len(),
        1024 * 64,
        "fused qcoeff length mismatch"
    );
    // Zero-residual interior blocks (exact shift recovered) must produce all-zero qcoeffs.
    let interior_idx = 32 + 1;
    let interior_nz = fused_p.qcoeffs[interior_idx * 64..(interior_idx + 1) * 64]
        .iter()
        .any(|&v| v != 0);
    assert!(!interior_nz, "interior exact-shift block must be all-zero!");
    println!("parity_fused_vram_256x256=OK");

    let _ = ctx
        .run_vram_pipeline(&cur_hd, &ref_hd, w, h, w, cfg, 96)
        .expect("fused warmup");
    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .run_vram_pipeline(&cur_hd, &ref_hd, w, h, w, cfg, 96)
            .expect("fused bench");
    }
    let fused_ms = t3.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "fused_vram_1080p={fused_ms:.2}ms ({:.1} fps, single submit: ME+residual+FDCT+quant+readback)",
        1000.0 / fused_ms
    );

    // 4. Sparse VRAM ping-pong pipeline (only uploads cur_y, reads back non-zero qcoeffs only)
    ctx.push_sparse_ref(&ref_p, pw, ph, pw)
        .expect("push sparse ref");
    let sp_p = ctx
        .run_sparse_pipeline_next(&cur_p, pw, ph, pw, cfg, 96)
        .expect("sparse parity");
    assert_eq!(sp_p.mvs, gpu_mvs, "sparse ME mismatch!");
    let mut sp_dense = vec![0i32; 1024 * 64];
    for &(idx, qc) in &sp_p.entries {
        sp_dense[idx as usize] = qc;
    }
    assert_eq!(
        sp_dense, fused_p.qcoeffs,
        "sparse qcoeffs diverged from dense!"
    );
    println!(
        "parity_sparse_pingpong_256x256=OK nz={}/{}",
        sp_p.total_nz,
        1024 * 64
    );

    ctx.push_sparse_ref(&ref_hd, w, h, w)
        .expect("push sparse ref hd");
    let _ = ctx
        .run_sparse_pipeline_next(&cur_hd, w, h, w, cfg, 96)
        .expect("sparse warmup");
    let t4 = Instant::now();
    let mut last_nz = 0u32;
    for _ in 0..iters {
        let f = ctx
            .run_sparse_pipeline_next(&cur_hd, w, h, w, cfg, 96)
            .expect("sparse bench");
        last_nz = f.total_nz;
    }
    let sp_ms = t4.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "sparse_pingpong_1080p={sp_ms:.2}ms ({:.1} fps, nz={last_nz}/{})",
        1000.0 / sp_ms,
        total_blocks * 64
    );

    // 5. Pass 4b bit-exact IDCT8x8 + clip add parity + 1080p timing
    let dc_q = i32::from(vp9rs_core::tables::DC_QLOOKUP[96]);
    let ac_q = i32::from(vp9rs_core::tables::AC_QLOOKUP[96]);
    let dq_p: Vec<i32> = cpu_tx
        .iter()
        .enumerate()
        .map(|(i, &q)| q * if i % 64 == 0 { dc_q } else { ac_q })
        .collect();
    let cpu_recon = cpu_reference_idct8x8_add(&dq_p, &ref_p);
    let gpu_recon = ctx.compute_idct8x8_add(&dq_p, &ref_p).expect("gpu idct");
    assert_eq!(cpu_recon, gpu_recon, "Pass 4b IDCT8x8 parity mismatch!");
    println!("parity_pass4b_idct8x8=OK blocks={}", dq_p.len() / 64);

    // Chroma UV 8x8 FDCT+quant reuse (960x540 = 8,100 blocks per plane)
    let uv_blocks = (1920 / 16) * (1080 / 16);
    let uv_res: Vec<i32> = (0..(uv_blocks * 64))
        .map(|i| ((i * 19) % 127) - 63)
        .collect();
    let _ = ctx.compute_tx8x8_quant(&uv_res, 96).expect("uv warmup");
    let t_uv = Instant::now();
    for _ in 0..iters {
        let _ = ctx.compute_tx8x8_quant(&uv_res, 96).expect("uv tx");
    }
    let uv_ms = t_uv.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "chroma_uv_tx8x8_960x540={uv_ms:.2}ms ({:.1} fps, blocks={uv_blocks})",
        1000.0 / uv_ms
    );

    let dq_hd = vec![0i32; total_blocks * 64];
    let _ = ctx
        .compute_idct8x8_add(&dq_hd, &ref_hd)
        .expect("idct warmup");
    let t_idct = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_idct8x8_add(&dq_hd, &ref_hd)
            .expect("idct bench");
    }
    let idct_ms = t_idct.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "idct8x8_1080p_reused={idct_ms:.2}ms ({:.1} fps)",
        1000.0 / idct_ms
    );

    // 6. Full fused VRAM-resident (ME + residual + FDCT8x8 + quant + sparse + IDCT8x8 recon)
    ctx.push_full_vram_ref(&ref_p, pw, ph, pw)
        .expect("push full ref");
    let full_p = ctx
        .run_full_vram_pipeline_next(&cur_p, pw, ph, pw, cfg, 96)
        .expect("full parity");
    assert_eq!(full_p.mvs, gpu_mvs, "full ME mismatch!");
    assert_eq!(full_p.total_nz, sp_p.total_nz, "full nz count mismatch!");
    println!(
        "parity_full_vram_256x256=OK nz={}/{}",
        full_p.total_nz,
        1024 * 64
    );

    ctx.push_full_vram_ref(&ref_hd, w, h, w)
        .expect("push full ref hd");
    let _ = ctx
        .run_full_vram_pipeline_next(&cur_hd, w, h, w, cfg, 96)
        .expect("full warmup");
    let t_full = Instant::now();
    let mut full_nz = 0u32;
    for _ in 0..iters {
        let f = ctx
            .run_full_vram_pipeline_next(&cur_hd, w, h, w, cfg, 96)
            .expect("full bench");
        full_nz = f.total_nz;
    }
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "full_vram_me_tx_idct_1080p={full_ms:.2}ms ({:.1} fps, nz={full_nz}/{})",
        1000.0 / full_ms,
        total_blocks * 64
    );

    // 7. Pass 5b horizontal filter8 deblocking parity + 1080p timing
    let cpu_lf_out = cpu_reference_lf_apply(&cur_p, pw, ph, pw, 16, 48, 1);
    let gpu_lf_out = ctx
        .compute_lf_apply(&cur_p, pw, ph, pw, 16, 48, 1)
        .expect("gpu lf_apply");
    assert_eq!(
        cpu_lf_out, gpu_lf_out,
        "Pass 5b loopfilter_apply parity mismatch!"
    );
    println!("parity_pass5b_lf_apply=OK pixels={}", gpu_lf_out.len());

    let _ = ctx
        .compute_lf_apply(&cur_hd, w, h, w, 16, 48, 1)
        .expect("lf_apply warmup");
    let t_lfa = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_lf_apply(&cur_hd, w, h, w, 16, 48, 1)
            .expect("lf_apply bench");
    }
    let lfa_ms = t_lfa.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "lf_apply_horiz8_1080p={lfa_ms:.2}ms ({:.1} fps)",
        1000.0 / lfa_ms
    );

    // 8. Full 2D filter8 deblocking (vertical -> horizontal) in ONE GPU submit
    let cpu_lf_vert = cpu_reference_lf_apply_vert(&cur_p, pw, ph, pw, 16, 48, 1);
    let cpu_lf_2d = cpu_reference_lf_apply(&cpu_lf_vert, pw, ph, pw, 16, 48, 1);
    let gpu_lf_2d = ctx
        .compute_lf_2d(&cur_p, pw, ph, pw, 16, 48, 1)
        .expect("gpu lf_2d");
    assert_eq!(cpu_lf_2d, gpu_lf_2d, "Pass 5c 2D loopfilter mismatch!");
    println!("parity_pass5c_lf_2d=OK pixels={}", gpu_lf_2d.len());

    let _ = ctx
        .compute_lf_2d(&cur_hd, w, h, w, 16, 48, 1)
        .expect("lf2d warmup");
    let t_lf2d = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_lf_2d(&cur_hd, w, h, w, 16, 48, 1)
            .expect("lf2d bench");
    }
    let lf2d_ms = t_lf2d.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "lf_apply_2d_1080p={lf2d_ms:.2}ms ({:.1} fps, vert+horiz single submit)",
        1000.0 / lf2d_ms
    );

    // 9. Pass 2b 8-tap sub-pixel ME (half-pel -> quarter-pel) parity + 1080p timing
    let cpu_subpel = vp9rs_gpu::cpu_reference_subpel_me_grid(&cur_p, &ref_p, pw, ph, pw, &gpu_mvs)
        .expect("cpu subpel");
    let gpu_subpel = ctx
        .compute_subpel_me_grid(&cur_p, &ref_p, pw, ph, pw, &gpu_mvs)
        .expect("gpu subpel");
    assert_eq!(cpu_subpel, gpu_subpel, "Pass 2b subpel_me parity mismatch!");
    println!("parity_pass2b_subpel_me=OK blocks={}", gpu_subpel.len());

    let int_mvs_hd = ctx
        .compute_me_grid(&cur_hd, &ref_hd, w, h, w, cfg)
        .expect("int mvs hd");
    let _ = ctx
        .compute_subpel_me_grid(&cur_hd, &ref_hd, w, h, w, &int_mvs_hd)
        .expect("subpel warmup");
    let t_sp = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_subpel_me_grid(&cur_hd, &ref_hd, w, h, w, &int_mvs_hd)
            .expect("subpel bench");
    }
    let sp_ms = t_sp.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    println!(
        "subpel_me_1080p={sp_ms:.2}ms ({:.1} fps, 8-tap half->quarter pel)",
        1000.0 / sp_ms
    );
}

//! Smoke + bit-exact parity + timing test for `vp9rs-gpu` on a real GPU (e.g. Colab CLI).
//!
//! Run with: `cargo run --release --features gpu --example gpu_smoke`

use std::time::Instant;
use vp9rs_gpu::wgpu_backend::WgpuContext;
use vp9rs_gpu::{cpu_reference_me_grid, MeConfig};

fn main() {
    let ctx = WgpuContext::new().expect("failed to initialize wgpu context");
    println!("adapter={} backend={}", ctx.adapter_name, ctx.backend);

    let cfg = MeConfig { search_range: 8 };

    // 1. Parity test (256x256 synthetic shifted frame)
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
    let cpu_mvs = cpu_reference_me_grid(&cur_p, &ref_p, pw, ph, pw, cfg).expect("cpu me");
    let gpu_mvs = ctx
        .compute_me_grid(&cur_p, &ref_p, pw, ph, pw, cfg)
        .expect("gpu me");
    assert_eq!(
        cpu_mvs, gpu_mvs,
        "GPU ME output diverged from CPU reference!"
    );
    println!("parity_256x256=OK blocks={}", gpu_mvs.len());

    // 2. 1080p end-to-end upload + compute + readback timing (10 iterations)
    let (w, h) = (1920u32, 1080u32);
    let mut ref_hd = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            ref_hd[(y * w + x) as usize] = ((x * 5 + y * 11) & 0xFF) as u8;
        }
    }
    let mut cur_hd = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let sy = (y as i32 + 4).clamp(0, h as i32 - 1) as u32;
            let sx = (x as i32 - 2).clamp(0, w as i32 - 1) as u32;
            cur_hd[(y * w + x) as usize] = ref_hd[(sy * w + sx) as usize];
        }
    }
    // Warmup
    let _ = ctx
        .compute_me_grid(&cur_hd, &ref_hd, w, h, w, cfg)
        .expect("warmup");
    let iters = 10u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = ctx
            .compute_me_grid(&cur_hd, &ref_hd, w, h, w, cfg)
            .expect("bench");
    }
    let elapsed = t0.elapsed();
    let ms_per_frame = elapsed.as_secs_f64() * 1000.0 / f64::from(iters);
    let fps = 1000.0 / ms_per_frame;
    println!("me_1080p_avg={ms_per_frame:.2}ms ({fps:.1} fps, includes upload+compute+readback)");
}

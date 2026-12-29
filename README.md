# vp9rs-gpu

Status: **Ready to start** (CPU peak baseline locked at [`vp9rs` `v0.2.1`](https://github.com/sharriffajar/vp9rs/releases/tag/v0.2.1)).  
Visibility: **Private** until all target use cases are pushed to their limit, then move to **open-core** (open-source `vp9rs-core` + commercial-licensed `vp9rs-gpu`).

## Goal & Positioning

Cross-platform, royalty-free VP9 encoder backend powered by **`wgpu` compute shaders** (Vulkan, Metal, DX12, WebGPU), built on top of `vp9rs-core` `v0.2.1`.

- Avoids vendor lock-in and headless/driver friction of NVENC/QSV/AMF (and covers GPUs without VP9 HW encode).
- Avoids patent pool risk because VP9 is royalty-free (safe to ship binaries, SDKs, or SaaS).
- **Primary killer feature:** zero-copy pipeline with `wgpu` renderers (such as `rustren`), keeping rendered frames in VRAM and reading back only compact quantized output to avoid PCIe copy bottlenecks.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): hybrid GPU/CPU pipeline, `vp9rs-core v0.2.1` handoff contracts, and compute pass breakdown.
- [docs/BENCHMARK_PLAN.md](docs/BENCHMARK_PLAN.md): locked `vp9rs v0.2.1` CPU peak baseline (`1080p`, 12 CPU & 4 CPU) and real-GPU validation plan using Colab CLI.

## Real-GPU Status (`Tesla T4`, Vulkan, pure WGSL, `#![forbid(unsafe_code)]`)

Verified on Google Colab `Tesla T4` (driver `580.82.07`, `wgpu 24`):

- **9/9 bit-exact parity checks `OK`** against `vp9rs-core v0.2.1` (`me_sad.wgsl`, `tx8x8_quant.wgsl`, `idct8x8_add.wgsl`, `loopfilter_mask.wgsl`, `loopfilter_apply.wgsl`, `loopfilter_apply_vert.wgsl` 2D `vert->horiz`, fused VRAM-resident dense, fused VRAM ping-pong sparse, and full VRAM-resident `ME + res + FDCT + quant + sparse + IDCT recon`).
- **Full fused VRAM-resident `1080p` (`ME + res + FDCT8x8 + quant + sparse + IDCT8x8 recon`):** **`3.79 ms/frame` (`264.2 fps`)**.
- **Pass 5c full 2D `filter8` deblocking (`loopfilter_apply_vert.wgsl` -> `loopfilter_apply.wgsl`, single submit, `1080p`):** **`3.28 ms/frame` (`305.2 fps`)**, **`65,536/65,536`** pixels bit-exact.
- **Pass 5b `loopfilter_apply.wgsl` horizontal `filter8` (`1080p`):** **`3.29 ms/frame` (`303.7 fps`)**, **`65,536/65,536`** pixels bit-exact.
- **Chroma UV `960x540` (`tx8x8_quant.wgsl`):** **`1.94 ms/frame` (`516.2 fps`)**.
- **Real `1080p` footage (`rustren-showreel`, 60f, `q=96`, closed-loop Y+U+V `IDCT8x8` recon + superblock MV + streaming `mux_webm_vp9_into`):**
  - GPU closed-loop luma **`9.85 ms/f` (`101.5 fps`, `98.9%` zeros)** + closed-loop VRAM chroma U+V **`3.06 ms/f` (`326.7 fps`, `99.6%` zeros)** = **`12.91 ms/f` (`77.5 fps`) full closed-loop YUV420 on GPU**.
  - End-to-end (incl. `AdapterScratch` + 1-thr CPU entropy on Colab 2-vCPU): **`39.45 ms/f`** vs **`68.83 ms/f`** CPU ref (**`1.74x` faster**).
  - **Quality (closed-loop Y+U+V + chroma overhang fix):** SSIM **`0.9761`** (`Y 0.9713 / U 0.9864 / V 0.9854`), PSNR **`34.82 dB`** (`Y 33.25 / U 45.83 / V 42.18`, `min 27.03 / max 48.76 dB`) vs CPU ref SSIM **`0.9838`**, PSNR **`35.13 dB`** — **`+13.16 dB` jump** from initial baseline (`21.66 dB` / `0.8847`), just **`0.31 dB`** from full CPU encoder, **`ff_err = 0`, `vpx_err = 0`**.
- **Contract WebM verification (CPU ref incl. chroma UV):** `PackedFrameAnalysis` (`V9CB`, `472.5 KB/frame`) -> `encode_from_packed_analysis` -> WebM (`1,993,244 B`), **`ff_err = 0`, `vpx_err = 0`**.

## Entry Gate (All Green Against `vp9rs v0.2.1`)

1. [x] **P1/P2 core coding tools complete**:
   - `TX_4X4`, `TX_8X8` (default), `TX_16X16`, `TX_32X32`, per-block `TX_MODE_SELECT`
   - Intra modes (`DC`, `V`, `H`, `TM`) + `TX_8X8` ADST/DCT
   - Adaptive `skip_probs`, `coef_probs` (4x4/8x8/16x16/32x32), `inter_mode_probs`, `single_ref_probs`, `mv_probs`
   - Adaptive block partitioning (`64 -> 32 -> 16`, default on)
   - `GOLDEN_FRAME` / `ALTREF_FRAME` single-ref, hidden lookahead `ALTREF` + `show_existing_frame`, and `COMPOUND_REFERENCE` prediction
   - Optional 8-tap sub-pixel ME (`LossyConfig::subpel_me`) and speed-tuned diamond search (`LossyConfig::fast_me`)
2. [x] **Pure safe Rust CPU peak baseline locked** (`v0.2.1`, `#![forbid(unsafe_code)]`, zero deps, `0/0` decode errors vs FFmpeg & `libvpx-vp9`):
   - 12 CPU `1080p --crf 32`: `draft` **`167.8 fps`**, `fast` **`126.7 fps`**, `balanced` **`114.0 fps`**, `quality` **`61.1 fps`** (vs `libvpx-vp9 -cpu-used 8` **`76.8 fps`**).
   - 4 CPU `1080p --crf 32`: `draft` `72.9 fps`, `fast` `54.2 fps`, `balanced` `50.7 fps`, `quality` `28.1 fps` (vs `libvpx-vp9 -cpu-used 8` `81.9 fps`).
   - Compression/fidelity gap vs `libvpx-vp9` (`3.73 MB` / `38.48 dB` vs `5.29-5.57 MB` / `35.30-35.40 dB`) remains the main quality target for GPU-assisted RDO.
3. [x] **Stable analysis-to-entropy boundary** (`vp9rs_core::backend`):
   - `FrameAnalysis`, `BlockDecision` (24-byte WGSL-aligned LE layout), `PackedCoeffBuffer` (`V9CB`), `PackedFrameAnalysis`, `EntropyStateSnapshot` (`V9ES`, 984-byte 4-byte-aligned), `AnalysisBackend`, `CpuAnalysisBackend`, `encode_from_analysis`, `encode_from_packed_analysis`.
4. [x] **Zero-copy input contract defined** (`vp9rs_core::backend`):
   - `GpuPixelFormat`, `PlaneLayout`, `ZeroCopyFrameDesc` (256-byte row alignment for `wgpu`), `ZeroCopyFrameSource`, `read_aligned_rgba_to_yuva420`.

## Commercial / Release Plan

1. Develop and validate **privately** across all target workloads (headless automation, `rustren`, `cef-rs`, WebGPU/cloud rendering) until performance, quality, and API stability are maxed out.
2. Only after maturity, launch **open-core**:
   - Keep `vp9rs-core` open-source and royalty-free to drive ecosystem trust and adoption.
   - License `vp9rs-gpu` commercially (evaluation/personal tier + paid commercial/SDK/SaaS license).

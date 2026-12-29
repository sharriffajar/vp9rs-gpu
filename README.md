# vp9rs-gpu

Status: **Active development (cross-vendor 10/10 bit-exact verified on NVIDIA Turing & AMD RDNA 2 Vulkan)**  
License: **`AGPL-3.0-only OR LicenseRef-Commercial`** (built on [`vp9rs`](https://github.com/sharriffajar/vp9rs/releases/tag/v0.2.2) `v0.2.2`, `MIT OR Apache-2.0`).

## Goal & Positioning

Cross-platform, royalty-free VP9 encoder backend powered by **`wgpu` compute shaders** (Vulkan, Metal, DX12, WebGPU), built on top of `vp9rs-core`.

- Avoids vendor lock-in and headless/driver friction of NVENC/QSV/AMF (and covers GPUs without VP9 HW encode).
- Avoids patent pool risk because VP9 is royalty-free (safe to ship binaries, SDKs, or SaaS).
- **Primary killer feature:** zero-copy pipeline with `wgpu` renderers (such as `rustren`), keeping rendered frames in VRAM and reading back only compact quantized output to avoid PCIe copy bottlenecks.

## Quick Start

`vp9rs-gpu` pulls `vp9rs-core` directly from GitHub (`tag = "v0.2.2"`), so it builds standalone:

```bash
git clone https://github.com/sharriffajar/vp9rs-gpu.git
cd vp9rs-gpu

# 1. Run 10/10 bit-exact shader parity checks & 1080p pass benchmarks
cargo run --release --features gpu --example gpu_smoke

# 2. Run end-to-end 1080p WebM encode (synthetic 30 frames)
cargo run --release --features gpu --example gpu_webm_e2e -- /tmp/gpu_e2e_1080p.webm 30

# 3. Streaming mode on a raw YUV420 file (1920x1080, low host RAM)
cargo run --release --features gpu --example gpu_webm_e2e -- /tmp/out.webm 60 /path/to/input.yuv --stream
```

Windows note: if MSVC `link.exe` is not installed, build with the GNU toolchain:

```powershell
cargo +stable-x86_64-pc-windows-gnu run --release --features gpu --example gpu_smoke
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): hybrid GPU/CPU pipeline, `vp9rs-core v0.2.1` handoff contracts, and compute pass breakdown.
- [docs/BENCHMARK_PLAN.md](docs/BENCHMARK_PLAN.md): locked `vp9rs v0.2.1` CPU peak baseline (`1080p`, 12 CPU & 4 CPU) and real-GPU validation plan using Colab CLI.

## Real-GPU Status (`Tesla T4`, Vulkan, pure WGSL, `#![forbid(unsafe_code)]`)

Verified on Google Colab `Tesla T4` (driver `580.82.07`, `wgpu 24`):

- **10/10 bit-exact parity checks `OK`** against `vp9rs-core v0.2.1` (`me_sad.wgsl`, `subpel_me.wgsl`, `tx8x8_quant.wgsl`, `idct8x8_add.wgsl`, `loopfilter_mask.wgsl`, `loopfilter_apply.wgsl`, `loopfilter_apply_vert.wgsl` 2D `vert->horiz`, fused VRAM-resident dense, fused VRAM ping-pong sparse, and full VRAM-resident `ME + res + FDCT + quant + sparse + IDCT recon`).
- **Pass 2b `subpel_me.wgsl` (8-tap `EIGHTTAP_REGULAR`, half-pel -> quarter-pel, `1080p`):** **`7.83 ms/frame` (`127.7 fps`)**, **`1,024/1,024`** blocks bit-exact vs `vp9rs_core::me::refine_subpel_8tap`.
- **Full fused VRAM-resident `1080p` (`ME + res + FDCT8x8 + quant + sparse + IDCT8x8 recon`):** **`3.58 ms/frame` (`279.3 fps`)**.
- **Pass 5c full 2D `filter8` deblocking (`loopfilter_apply_vert.wgsl` -> `loopfilter_apply.wgsl`, single submit, `1080p`):** **`3.08 ms/frame` (`324.5 fps`)**, **`65,536/65,536`** pixels bit-exact.
- **Pass 5b `loopfilter_apply.wgsl` horizontal `filter8` (`1080p`):** **`3.01 ms/frame` (`332.0 fps`)**, **`65,536/65,536`** pixels bit-exact.
- **Chroma UV `960x540` (`tx8x8_quant.wgsl`):** **`1.94 ms/frame` (`515.0 fps`)**.
- **Real `1080p` footage (`rustren-showreel`, 60f, `q=96`, full closed-loop Y+U+V `IDCT8x8` + GPU `adaptive_split` `64->32->16` + majority-vote `ZERO_MV` + 8-tap sub-pixel ME + streaming `mux_webm_vp9_into`):**
  - GPU luma **`22.31 ms/f` (`44.8 fps`, `99.3%` zeros, `15,264 / 2,073,600`)** + closed-loop 8-tap VRAM chroma U+V **`2.81 ms/f` (`355.4 fps`, `99.6%` zeros)** + `AdapterScratch` & 1-thr CPU entropy **`21.25 ms/f`** (vs **`63.25 ms/f`** CPU ref = **`2.98x` faster** entropy+adapt) -> WebM **`874,154 B`** (down **`-30.7%`** from `1,261,222 B`, just **`+4.3%`** vs CPU ref `837,890 B`).
  - **Quality (virtual CPU parity!):** SSIM **`0.9812`** (`Y 0.9778 / U 0.9884 / V 0.9877`), PSNR **`35.06 dB`** (`Y 33.48 / U 46.44 / V 42.51`, **`min 27.06 / max 48.82 dB`**) vs CPU ref SSIM **`0.9838`**, PSNR **`35.13 dB`** (`Y 33.53 dB`, `min 27.06 dB`) -> **`+13.40 dB` jump** from initial baseline (`21.66 dB`), just **`0.044 dB` on luma Y / `0.071 dB` overall** from full CPU encoder, **`ff_err = 0`, `vpx_err = 0`**.
  - **Streaming Resource Footprint (`--stream`, 60f `1080p`, `q=96`):** **`382.1 MiB` peak host RSS** (`391,220 KB`, **`5.3x` lower** than `ffths-run` GOP-parallel CPU `1.97 GiB`), **`124 MiB` peak VRAM** (`78%` GPU util), **`76%` avg CPU** (< 1 core), `3,973.4 ms` steady-state encode (`67.35 ms/f`), exact same **`874,154 B`** output.
- **Contract WebM verification (CPU ref incl. chroma UV):** `PackedFrameAnalysis` (`V9CB`, `472.5 KB/frame`) -> `encode_from_packed_analysis` -> WebM (`1,993,244 B`), **`ff_err = 0`, `vpx_err = 0`**.

## Cross-Vendor Real-GPU Verification (`AMD Radeon 610M`, RDNA 2, Windows Vulkan)

Verified on `AMD Ryzen 3 7320U` (4c/8t, `7.28 GB` RAM, `AMD Radeon(TM) Graphics`, 2 CU, Driver `32.0.11038.3`, `Vulkan`, `stable-x86_64-pc-windows-gnu`, `ffmpeg 9.0.2`):

- **10/10 bit-exact parity checks `OK`** with **0 errors / 0 warnings** and **0 shader/driver issues**.
- **`gpu_smoke` (`1080p`):** `sparse_pingpong` **`8.09 ms` (`123.6 fps`)**, `lf_apply_horiz8` **`9.20 ms` (`108.7 fps`)**, `lf_apply_2d` **`9.47 ms` (`105.6 fps`)**, `full_vram_me_tx_idct` **`11.72 ms` (`85.3 fps`)**, `me_reused` `28.06 ms`, `tx8x8_reused` `30.13 ms`, `chroma_uv_tx8x8_960x540` `11.03 ms`, `subpel_me` `76.77 ms` (`13.0 fps`).
- **`gpu_webm_e2e` (30f synthetic `1080p`, `q=96`, default mode):** GPU luma `329.10 ms/f` (`3.0 fps`, `98.2%` zeros), GPU chroma `15.55 ms/f` (`64.3 fps`), direct adapter + entropy `59.70 ms/f` (`1,554,775 B`), CPU contract `V9CB` `100.78 ms/f` (`1,993,164 B`), **`ff_err = 0`, `vpx_err = 0`** on both outputs.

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

## Known Limitations

- `--stream` currently emits a single keyframe at frame 0 (periodic GOP keyframes are planned for long footage and fast seeking).
- Encoded VP9 packets are still accumulated in `Vec<WebmFrame>` before final `mux_webm_vp9_into` output (direct per-cluster streaming write is planned for multi-hour videos).
- CPU entropy coding is currently single-threaded and not yet pipelined in parallel with GPU compute passes.

## Commercial / Release Plan

1. Develop and validate **privately** across all target workloads (headless automation, `rustren`, `cef-rs`, WebGPU/cloud rendering) until performance, quality, and API stability are maxed out.
2. Only after maturity, launch **open-core**:
   - Keep `vp9rs-core` open-source (`MIT OR Apache-2.0`) and royalty-free to drive ecosystem trust and adoption.
   - Distribute `vp9rs-gpu` under **`AGPL-3.0-only OR LicenseRef-Commercial`**.

## License

Dual-licensed under your choice of:

- **GNU Affero General Public License v3.0 only** ([LICENSE-AGPL-3.0](LICENSE-AGPL-3.0))
- **Commercial License** ([LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md))

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details and third-party notices.

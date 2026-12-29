# vp9rs-gpu Benchmark & Validation Plan

## Locked CPU Peak Baseline (`vp9rs v0.2.1` + `ffths-run f07eeff`)

Fixture: `rustren-showreel.mp4` (`1920x1080`, 600 frames, 30 fps, `--crf 32`, `GOP 60`).  
Host: `Intel(R) Xeon(R) CPU E5-2630 v4 @ 2.20GHz` (12 cores, AVX2/FMA/BMI2, 16 MiB L3).  
Build: `RUSTFLAGS="-C target-cpu=native"`, `ffths-run` work-stealing GOP queue.  
Verification: `ff_err = 0`, `vpx_err = 0` on every row.

### 12 CPU (full host)

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `draft` (`--fast --no-lf`, `kf_boost=28`) | `3,575 ms` | `167.8 fps` | `5.57 MB` | `0.9797` | `35.30 dB` |
| `fast` (`--fast`, `kf_boost=28`) | `4,735 ms` | `126.7 fps` | `5.46 MB` | `0.9803` | `35.35 dB` |
| `balanced` *(default, `kf_boost=28`)* | `5,263 ms` | `114.0 fps` | `5.38 MB` | `0.9818` | `35.38 dB` |
| `quality` (`tx_select + tx_32x32 + intra_modes + kf_boost=48`) | `9,812 ms` | `61.1 fps` | `5.29 MB` | `0.9817` | `35.40 dB` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 12` | `7,813 ms` | `76.8 fps` | `3.73 MB` | `0.9891` | `38.48 dB` |

### 4 CPU (`taskset -c 0-3`)

Pre-`kf_boost=28` snapshot for `draft`/`fast` reference:

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `draft` (`--fast --no-lf`) | `8,231 ms` | `72.9 fps` | `5.43 MB` | `0.9775` | `35.12 dB` |
| `fast` (`--fast`) | `11,080 ms` | `54.2 fps` | `5.31 MB` | `0.9781` | `35.19 dB` |
| `balanced` *(default, `kf_boost=28`)* | `11,838 ms` | `50.7 fps` | `5.38 MB` | `0.9818` | `35.38 dB` |
| `quality` (`tx_select + tx_32x32 + intra_modes + kf_boost=48`) | `21,336 ms` | `28.1 fps` | `5.29 MB` | `0.9817` | `35.40 dB` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 4` | `7,329 ms` | `81.9 fps` | `3.73 MB` | `0.9891` | `38.48 dB` |

## GPU Validation Strategy (Colab CLI)

Real GPU tests run on **Colab CLI** (Vulkan/WebGPU backend via `wgpu`) to avoid blocking on headless CPU-only hosts:

1. **Parity Gate (Bit-Exact vs `vp9rs-core v0.2.1`):**
   - Each compute shader (`ME`, `FDCT/Quant/IDCT`, `Loopfilter`) is validated first against `CpuAnalysisBackend` on `256x256` and `1920x1080` frames with `0` pixel drift in both FFmpeg native `vp9` and `libvpx-vp9`.
2. **Throughput Gate (End-to-End 1080p):**
   - Measure **upload + compute + readback + CPU entropy + mux** (never kernel-only timings).
   - Compare against both `vp9rs v0.2.1` CPU peak (`114-168 fps` @ 12 CPU, `50-73 fps` @ 4 CPU) and `libvpx-vp9 -cpu-used 8`.
3. **Quality/Compression Gate:**
   - Use GPU parallelism to run richer RDO (`subpel_me`, `TX_MODE_SELECT`, `multi-ref`, tighter quantizer rounding) to close the `35.40 dB / 5.29 MB` -> `38.48 dB / 3.73 MB` gap against `libvpx-vp9` without tanking FPS.
4. **Zero-Copy Gate:**
   - Feed VRAM textures directly via `ZeroCopyFrameDesc` (256-byte row alignment) and measure PCIe readback bytes/frame (`PackedCoeffBuffer` `V9CB`).

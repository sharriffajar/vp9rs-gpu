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

## Verified Real-GPU Results (`Tesla T4`, Vulkan, `vp9rs-core v0.2.1`)

All shaders are pure WGSL (`#![forbid(unsafe_code)]`, zero CUDA/NVENC lock-in) and passed bit-exact parity checks against `vp9rs-core v0.2.1`:

| Pass / Pipeline (`1920x1080`, unless noted) | Parity | Time / frame | FPS | Notes |
| --- | --- | ---: | ---: | --- |
| Pass 2 `me_sad.wgsl` (per-frame alloc) | `1024/1024 OK` | `9.33 ms` | `107.2 fps` | Initial baseline |
| Pass 2 `me_sad.wgsl` (buffer reuse) | `1024/1024 OK` | `7.31 ms` | `136.7 fps` | Persistent scratch buffers |
| Pass 4 `tx8x8_quant.wgsl` (standalone) | `1024/1024 OK` | `12.40 ms` | `80.6 fps` | Uploads/reads 8.3 MB `i32` |
| Pass 4 `tx8x8_quant.wgsl` (Chroma `960x540`) | `OK` | `2.07 ms` | `483.1 fps` | 8,040 blocks per plane |
| Pass 4b `idct8x8_add.wgsl` (standalone) | `1024/1024 OK` | `24.04 ms` | `41.6 fps` | 24.9 MB PCIe roundtrip |
| Pass 5 `loopfilter_mask.wgsl` | `1024/1024 OK` | `3.72 ms` | `269.1 fps` | 8-lane horizontal edge mask |
| Fused `ME + residual + FDCT8x8 + quant` (dense) | `OK` | `11.23 ms` | `89.1 fps` | Single submit, 8.3 MB readback |
| Fused VRAM ping-pong + sparse atomic (synthetic) | `OK (1521/65536 nz)` | `2.90 ms` | `344.6 fps` | `cur_y` upload + `<= 1 MiB` sparse |
| Fused VRAM ping-pong + sparse (real motion, 30f) | `ff_err=0 vpx_err=0` | **`5.87 ms`** | **`170.5 fps`** | **`98.3%` zeros** (`35,071 / 2,073,600`) |
| Direct GPU `SparseVramFrame` -> `V9CB` -> WebM (30f, luma inter) | `ff_err=0 vpx_err=0` | `6.13 + 40.43 ms` | `21.5 fps` (1-thr CPU entropy) | `588,670 B`, `295.7 KB/f` `V9CB` |
| **Direct GPU full-color YUV420 -> `AdapterScratch` -> WebM (30f, CPU UV res)** | `ff_err=0 vpx_err=0` | `5.87 + 6.38 + 35.27 ms` | `21.0 fps` (1-thr CPU entropy) | `1,284,335 B` (vs `106.42 ms` CPU contract) |
| **VRAM-resident `chroma_uv_sparse.wgsl` (`960x540` U+V, single submit)** | **exact byte match** | **`2.55 ms`** | **`392.7 fps`** | **`97.1%` zeros** (`29,507 / 1,029,120`), **`2.50x` faster** than `6.38 ms` |
| **Full VRAM YUV420 GPU (`luma + chroma U+V`) -> WebM (30f synthetic)** | `ff_err=0 vpx_err=0` | `6.43 + 2.55 ms` GPU | `111.4 fps` GPU | `1,284,335 B` (`+ 46.25 ms` 1-thr CPU entropy) |
| **Real `rustren-showreel` 60f (open-loop, mismatched MV)** | `ff_err=0 vpx_err=0` | `5.27 + 1.88 ms` GPU | `139.9 fps` GPU | SSIM `0.8847`, PSNR `21.66 dB` (drift diagnosed) |
| Real `rustren-showreel` 60f (closed-loop Y + SB MV + `kf_rec`) | `ff_err=0 vpx_err=0` | `9.53 + 2.62 ms` GPU | `82.3 fps` GPU | SSIM `0.9729`, PSNR `34.65 dB` (`U 42.95 / V 39.56`) |
| Real `rustren-showreel` 60f (closed-loop Y+U+V + overhang fix) | `ff_err=0 vpx_err=0` | `9.85 + 3.06 ms` GPU | `77.5 fps` GPU | SSIM `0.9761`, PSNR `34.82 dB` (`U 45.83 / V 42.18`), `1,231,324 B` |
| Real `rustren-showreel` 60f (+ GPU `adaptive_split` `64->32->16`) | `ff_err=0 vpx_err=0` | `11.91 + 3.22 ms` GPU | `66.1 fps` GPU | SSIM `0.9778`, PSNR `34.97 dB` (`Y 33.41`), `1,261,222 B` |
| Real `rustren-showreel` 60f (+ majority-vote `ZERO_MV` leaf MV) | `ff_err=0 vpx_err=0` | `21.33 + 4.09 ms` | `+ 22.64 ms` entropy | SSIM `0.9815`, PSNR `35.05 dB`, `915,080 B` (`-27.4%`) |
| **Real `rustren-showreel` 60f (+ 8-tap sub-pixel ME, `quarter-pel`)** | **`ff_err=0 vpx_err=0`** | **`22.31 + 2.81 ms`** | **`+ 21.25 ms` entropy** | **SSIM `0.9812`, PSNR `35.06 dB` (`Y 33.48`, `min 27.06`), `874,154 B` (`+4.3%` vs CPU!)** |
| **Full fused `ME + res + FDCT + quant + sparse + IDCT recon`** | **`OK (1521/65536 nz)`** | **`3.58 ms`** | **`279.3 fps`** | **Latest T4 run (`subpel_me` suite)** |
| **Pass 2b `subpel_me.wgsl` (8-tap half->quarter pel)** | **`1024/1024 OK`** | **`7.83 ms`** | **`127.7 fps`** | **Bit-exact vs `refine_subpel_8tap`** |
| **Pass 5b `loopfilter_apply.wgsl` (`horiz8`)** | **`65536/65536 OK`** | **`3.01 ms`** | **`332.0 fps`** | **Race-free bit-exact `filter8`** |
| **Pass 5c 2D `vert->horiz` `filter8` (single submit)** | **`65536/65536 OK`** | **`3.08 ms`** | **`324.5 fps`** | **Full 2D deblocking in VRAM** |

### Peak Host RAM, CPU & VRAM Footprint (`1920x1080`, `rustren-showreel`)

| Backend / Mode | Workload | Peak Host RSS | Avg CPU | Peak VRAM | GPU Util | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vp9rs` CPU (`ffths-run`, `balanced`, 12-core Xeon) | 600f `1080p` `--crf 32` | `1.97 GiB` (`2,060,632 KB`) | `849%` (~8.5 cores) | N/A | N/A | `5.36 s` (`111.9 fps`) |
| `vp9rs-gpu --stream` (Tesla T4, Vulkan, `q=96`) | 60f `1080p` (`874,154 B`) | **`382.1 MiB`** (`391,220 KB`) | **`76%`** (< 1 core) | **`124 MiB`** (`+124 MiB` delta) | `78%` | `10.30 s` incl. cold `wgpu` init (`3.97 s` encode) |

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

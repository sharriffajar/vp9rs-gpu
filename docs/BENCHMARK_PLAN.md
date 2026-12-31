# vp9rs-gpu Benchmark & Validation Plan

## Public CPU Baseline (`vp9rs-core v0.2.3` + `ffths-run`)

Fixture: [Xiph.org Derf's Test Media `park_joy_1080p50.y4m`](https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m) (`1920x1080`, 500 frames, 50 fps, `--crf 32`, `GOP 60`, `sha256: fff79a02056bf94ef032394895ffb6354df961e6609693bf98ed77ef00a14886`).  
Host: `Intel(R) Xeon(R) CPU E5-2630 v4 @ 2.20GHz` (12 cores, AVX2/FMA/BMI2, 16 MiB L3).  
Build: `RUSTFLAGS="-C target-cpu=native"`, `ffths-run` work-stealing GOP queue.  
Verification: `ff_err = 0`, `vpx_err = 0` on every row.

### 12 CPU (full host)

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `draft` | `10,612 ms` | `47.1 fps` | `151.86 MB` | `0.8762` | `33.12 dB` |
| `fast` | `11,830 ms` | `42.3 fps` | `138.76 MB` | `0.9036` | `33.92 dB` |
| `balanced` *(default)* | `12,606 ms` | `39.7 fps` | `137.06 MB` | `0.9077` | `33.99 dB` |
| `quality` | `15,587 ms` | `32.1 fps` | `137.41 MB` | `0.9057` | `33.94 dB` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 12` | `16,482 ms` | `30.3 fps` | `96.13 MB` | `0.9377` | `35.70 dB` |

### 4 CPU (`taskset -c 0-3`)

| Preset / Config | Time | FPS | Size | SSIM | PSNR avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `draft` | `19,276 ms` | `25.9 fps` | `151.86 MB` | `0.8762` | `33.12 dB` |
| `fast` | `22,515 ms` | `22.2 fps` | `138.76 MB` | `0.9036` | `33.92 dB` |
| `balanced` *(default)* | `21,904 ms` | `22.8 fps` | `137.06 MB` | `0.9077` | `33.99 dB` |
| `quality` | `25,964 ms` | `19.3 fps` | `137.41 MB` | `0.9057` | `33.94 dB` |
| `libvpx-vp9 -crf 32 -cpu-used 8 -threads 4` | `22,930 ms` | `21.8 fps` | `96.13 MB` | `0.9377` | `35.70 dB` |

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
| **Public `park_joy_1080p50` 60f (`MAX_SPARSE=1M`, `q=96`)** | **`ff_err=0 vpx_err=0`** | **`36.13 + 5.80 ms`** | **`+ 164.14 ms` entropy** | **SSIM `0.9127`, PSNR `35.94 dB` (`min 34.10`), `17,626,149 B` (`-17.6%` vs `V9CB`)** |
| **Public `park_joy_1080p50` 60f CPU contract `V9CB`** | **`ff_err=0 vpx_err=0`** | `332.28 ms/f` | `avg_v9cb=2.49 MB/f` | SSIM `0.9436`, PSNR `38.11 dB` (`min 37.11`), `21,389,487 B` |
| **Full fused `ME + res + FDCT + quant + sparse + IDCT recon`** | **`OK (1521/65536 nz)`** | **`3.58 ms`** | **`279.3 fps`** | **Latest T4 run (`subpel_me` suite)** |
| **Pass 2b `subpel_me.wgsl` (8-tap half->quarter pel)** | **`1024/1024 OK`** | **`7.83 ms`** | **`127.7 fps`** | **Bit-exact vs `refine_subpel_8tap`** |
| **Pass 5b `loopfilter_apply.wgsl` (`horiz8`)** | **`65536/65536 OK`** | **`3.01 ms`** | **`332.0 fps`** | **Race-free bit-exact `filter8`** |
| **Pass 5c 2D `vert->horiz` `filter8` (single submit)** | **`65536/65536 OK`** | **`3.08 ms`** | **`324.5 fps`** | **Full 2D deblocking in VRAM** |

### Peak Host RAM, CPU & VRAM Footprint (`park_joy_1080p50`, 60f, Tesla T4 Vulkan)

| Backend / Mode | Workload | Peak Host RSS | Avg CPU | Peak VRAM | GPU Util | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vp9rs-gpu --stream` (Tesla T4, Vulkan, `q=96`) | 60f `park_joy_1080p50` (`17,626,149 B`) | **`427.1 MiB`** (`437,348 KB`) | **`71%`** (< 1 core) | **`132 MiB`** (`+132 MiB` delta) | `87%` | `31.53 s` incl. cold `wgpu` init (`17.80 s` encode) |

## Cross-Vendor Real-GPU Results (`AMD Radeon 610M`, RDNA 2, Windows Vulkan)

Host: `DESKTOP-F14S69T`, `AMD Ryzen 3 7320U` (4 cores / 8 threads, `7.28 GB` RAM).  
GPU: `AMD Radeon(TM) Graphics` (RDNA 2, 2 CU, Driver `32.0.11038.3`, `512 MiB` reported `AdapterRAM`, unified memory).  
Toolchain: `rustc 1.99.1` (`stable-x86_64-pc-windows-gnu`, `gcc.exe` via winlibs; MSVC `link.exe` absent), `wgpu` `Vulkan` backend, `ffmpeg 9.0.2`.  
Commits: `vp9rs` `91f23c7`, `vp9rs-gpu` `0d7f38e`. Build: 0 errors, 0 warnings.

### `gpu_smoke` (`1920x1080` unless noted): Radeon 610M (2 CU) vs Tesla T4 (40 SM)

| Pass / Benchmark | Parity | Radeon 610M | Tesla T4 | Ratio |
| --- | --- | ---: | ---: | ---: |
| `sparse_pingpong_1080p` | `OK` (`nz=1521/65536` @256) | **`8.09 ms`** (`123.6 fps`) | `2.90 ms` (`344.6 fps`) | `2.8x` |
| `lf_apply_horiz8_1080p` | `OK` (`65536/65536`) | **`9.20 ms`** (`108.7 fps`) | `3.01 ms` (`332.0 fps`) | `3.1x` |
| `lf_apply_2d_1080p` | `OK` (`65536/65536`) | **`9.47 ms`** (`105.6 fps`) | `3.08 ms` (`324.5 fps`) | `3.1x` |
| `full_vram_me_tx_idct_1080p` | `OK` (`nz=1521/65536` @256) | **`11.72 ms`** (`85.3 fps`) | `3.58 ms` (`279.3 fps`) | `3.3x` |
| `lf_mask_1080p_reused` | `OK` (`1024/1024`) | `8.58 ms` (`116.6 fps`) | `3.72 ms` (`269.1 fps`) | `2.3x` |
| `me_1080p_reused` | `OK` (`1024/1024`) | `28.06 ms` (`35.6 fps`) | `7.31 ms` (`136.7 fps`) | `3.8x` |
| `tx8x8_1080p_reused` | `OK` (`1024/1024`) | `30.13 ms` (`33.2 fps`) | `12.40 ms` (`80.6 fps`) | `2.4x` |
| `idct8x8_1080p_reused` | `OK` (`1024/1024`) | `43.38 ms` (`23.1 fps`) | `24.04 ms` (`41.6 fps`) | `1.8x` |
| `fused_vram_1080p` | `OK` | `42.22 ms` (`23.7 fps`) | `11.23 ms` (`89.1 fps`) | `3.8x` |
| `chroma_uv_tx8x8_960x540` | `OK` (`8040` blocks) | `11.03 ms` (`90.6 fps`) | `1.94 ms` (`515.0 fps`) | `5.7x` |
| `subpel_me_1080p` (8-tap) | `OK` (`1024/1024`) | `76.77 ms` (`13.0 fps`) | `7.83 ms` (`127.7 fps`) | `9.8x` |

### `gpu_webm_e2e` (30f synthetic `1920x1080`, `q=96`, default mode)

| Stage | Time / frame | FPS | Output / Notes |
| --- | ---: | ---: | --- |
| `gpu_real_motion_1080p` (closed-loop luma) | `329.10 ms` | `3.0 fps` | `avg_nz=36,493 / 2,073,600` (`98.2%` zeros) |
| `gpu_chroma_uv_vram_960x540` | `15.55 ms` | `64.3 fps` | `avg_nz=31,957 / 1,029,120` (`96.9%` zeros) |
| `gpu_direct_adapter_1080p` (adapter + entropy) | `59.70 ms` | `16.8 fps` | `1,554,775 B`, `ff_err=0`, `vpx_err=0` |
| `packed_v9cb_e2e_webm` (CPU contract) | `100.78 ms` | `9.9 fps` | `1,993,164 B`, `avg_v9cb=472.5 KB/f`, `ff_err=0`, `vpx_err=0` |

Process footprint (default non-`--stream` mode, includes 30-frame preload + CPU ref + `V9CB` contract + Vulkan): wall time `136.28 s`, `PeakWorkingSet64 = 1,606.18 MiB`.

## Verified `vp9rs-gpu v0.2.0` + `vp9rs-core v0.3.2` (`Tesla T4`, Vulkan)

| Benchmark / Check | Result |
| --- | --- |
| `gpu_smoke` (`11/11` parity checks) | All `OK` (`sparse_pingpong=0.67 ms / 1492.8 fps`, `full_vram=1.27 ms / 787.8 fps`, `lf_apply_horiz8=1.04 ms / 959.1 fps`, `lf_apply_2d=1.12 ms / 891.0 fps`, `subpel_me=4.95 ms / 202.1 fps`) |
| `gpu_webm_e2e` (20f `1920x1080`, `q=96`, full-color) | `direct_gpu=1,077,078 B`, `packed_v9cb=1,004,510 B` (`-6.2%` vs `0.3.0`), `ff_err=0 vpx_err=0` |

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

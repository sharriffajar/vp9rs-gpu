# vp9rs-gpu Architecture

Hybrid GPU + CPU VP9 Profile 0 encoder built on `wgpu` compute shaders and `vp9rs-core` (`v0.2.1`, pure safe Rust, zero external dependencies).

## Dataflow Overview

```text
[wgpu Texture / Buffer]  (RGBA8 or NV12/I420, 256-byte aligned rows)
        |
        v  (zero-copy ZeroCopyFrameDesc, stays in VRAM)
[1. Color Convert & Pad]      -> Y/U/V planes (+ optional A plane for WebM+Alpha)
        |
        v
[2. Motion Estimation Pass]   -> hierarchical integer + sub-pel SAD/SATD (per-block MVs)
        |
        v
[3. Intra + Partition + TX]   -> DC/V/H/TM, 64->32->16 split, TX_MODE_SELECT
        |                        (guided by EntropyStateSnapshot V9ES, 984 B)
        v
[4. Transform + Quant Pass]   -> FDCT/FADST, quantize, IDCT/IADST recon
        |
        v
[5. In-Loop Deblocking Pass]  -> superblock wavefront filter8/filter16 (zero-drift)
        |
        v  (compact PCIe readback: BlockDecision[] + PackedCoeffBuffer V9CB)
[6. CPU Entropy Coder]        -> vp9rs_core::backend::encode_from_packed_analysis
        |                        (bool coder, adaptive probs, WebM/IVF mux)
        v
[WebM / IVF Bitstream]        -> optional Alpha side-stream (AlphaMode = 1)
```

## Contract Boundary (`vp9rs-core v0.2.1`)

All binary layouts are locked in `vp9rs_core::backend` and tested for byte-identical roundtrips:

| Type | Size / Magic | Role |
| --- | --- | --- |
| `ZeroCopyFrameDesc` | 256-byte row alignment | Describes VRAM frame source (`RGBA`, `NV12`, `I420`) |
| `EntropyStateSnapshot` | `984 B` (`V9ES`, 4-byte aligned) | Uploads prior-frame probs to GPU for RDO bit-cost estimation |
| `BlockDecision` | `24 B` LE (WGSL-aligned) | Per-block mode, ref, MV, split, `tx_size` (incl. `tx_32` bit 4) |
| `PackedCoeffBuffer` | Sparse `u32` (`V9CB`) | Compact quantized residual readback with lossless `i32` overflow fallback |
| `PackedFrameAnalysis` | `BlockDecision[]` + `PackedCoeffBuffer` | Full handoff consumed by `encode_from_packed_analysis` |

## Why These Three GPU Passes First

From the 4-CPU `perf` autopsy on `vp9rs v0.2.1` (`1920x1080@30fps`, 600 frames, `--crf 32`, `91.69B` total cycles vs `48.75B` in `libvpx-vp9 -cpu-used 8`):

| `vp9rs-core` Stage | Share | Cycles (4 CPU) | GPU Target |
| --- | ---: | ---: | --- |
| `compute_sb_lossy_coeffs_8x8_mode` (diff + DCT + quant + IDCT) | `28.68%` | `26.30B` | Compute Pass 4 |
| `loopfilter` (Y/U/V deblocking) | `24.77%` | `22.71B` | Compute Pass 5 |
| `pick_mv_for_ref` (diamond search + SAD) | `15.80%` | `14.49B` | Compute Pass 2 |
| CPU entropy coder + partition | `14.60%` | `13.39B` | Stays on CPU |
| Memory copies + I/O | `~8.3%` | `~7.6B` | Eliminated by zero-copy VRAM |

Offloading Passes 2, 4, and 5 targets **`69.25%` (`63.50B` cycles)** of CPU compute while keeping the strictly serial boolean arithmetic coder on CPU.

## Scope Rules

- **Zero drift:** GPU reconstruction (transform, quant, deblocking) must match `vp9rs-core` bit-for-bit so FFmpeg native `vp9` and `libvpx-vp9` decode with `0` errors.
- **Lossy only:** `q_idx == 0` (lossless) stays on the CPU fallback path.
- **Alpha support:** Color and Alpha planes share the same compute passes cleanly, muxed via `vp9rs_core::webm::WebmAlphaEncoder`.
- **Portability:** Pure WGSL compute shaders via `wgpu` (no CUDA/NVENC lock-in).

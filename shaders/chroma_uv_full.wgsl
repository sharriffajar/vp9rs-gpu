// Closed-loop VRAM-resident Chroma UV:
// Reads cur_plane, ref_plane, and GPU luma mv_buf from VRAM (snapped to 64x64 SB top-left MV);
// computes residual = cur - ref(mv); runs bit-exact VP9 fdct8x8 + quantize; emits ONLY non-zero
// (plane_flag | (blk * 64 + k), bitcast<u32>(qc)) pairs via atomicAdd; runs bit-exact idct8x8_add
// and writes packed u8 LE recon_plane straight to VRAM (zero races, exclusive 8x8 block per thread).

struct ChromaParams {
    uv_width: u32,
    uv_height: u32,
    uv_stride: u32,
    uv_blocks_x: u32,
    uv_blocks_y: u32,
    luma_blocks_x: u32,
    dc_q: i32,
    ac_q: i32,
    dc_bias: i32,
    ac_bias: i32,
    max_sparse: u32,
    plane_flag: u32,
}

const COSPI_4_64: i32 = 16069;
const COSPI_8_64: i32 = 15137;
const COSPI_12_64: i32 = 13623;
const COSPI_16_64: i32 = 11585;
const COSPI_20_64: i32 = 9102;
const COSPI_24_64: i32 = 6270;
const COSPI_28_64: i32 = 3196;

@group(0) @binding(0) var<uniform> params: ChromaParams;
@group(0) @binding(1) var<storage, read> cur_plane: array<u32>;
@group(0) @binding(2) var<storage, read> ref_plane: array<u32>;
@group(0) @binding(3) var<storage, read> luma_mv_buf: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> sparse_count: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> sparse_out: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> recon_plane: array<u32>;
@group(0) @binding(7) var<storage, read> leaf_origins: array<u32>;

fn dct_round_shift(x: i32) -> i32 {
    return (x + 8192) >> 14u;
}

fn wraplow(x: i32) -> i32 {
    return (x << 16u) >> 16u;
}

fn load_u8(buf_sel: u32, x: u32, y: u32) -> i32 {
    let idx = y * params.uv_stride + x;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_plane[word_idx];
    } else {
        word = ref_plane[word_idx];
    }
    return i32((word >> shift) & 0xFFu);
}

fn load_u8_clamped(buf_sel: u32, x: i32, y: i32) -> i32 {
    let cx = u32(clamp(x, 0, i32(params.uv_width) - 1));
    let cy = u32(clamp(y, 0, i32(params.uv_height) - 1));
    let idx = cy * params.uv_stride + cx;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_plane[word_idx];
    } else {
        word = ref_plane[word_idx];
    }
    return i32((word >> shift) & 0xFFu);
}

fn get_tap_uv(phase: i32, t: i32) -> i32 {
    let tbl = array<i32, 128>(
         0, 0,   0, 128,   0,   0, 0,  0,
         0, 1,  -5, 126,   8,  -3, 1,  0,
        -1, 3, -10, 122,  18,  -6, 2,  0,
        -1, 4, -13, 118,  27,  -9, 3, -1,
        -1, 4, -16, 112,  37, -11, 4, -1,
        -1, 5, -18, 105,  48, -14, 4, -1,
        -1, 5, -19,  97,  58, -16, 5, -1,
        -1, 6, -19,  88,  68, -18, 5, -1,
        -1, 6, -19,  78,  78, -19, 6, -1,
        -1, 5, -18,  68,  88, -19, 6, -1,
        -1, 5, -16,  58,  97, -19, 5, -1,
        -1, 4, -14,  48, 105, -18, 5, -1,
        -1, 4, -11,  37, 112, -16, 4, -1,
        -1, 3,  -9,  27, 118, -13, 4, -1,
         0, 2,  -6,  18, 122, -10, 3, -1,
         0, 1,  -3,   8, 126,  -5, 1,  0,
    );
    return tbl[phase * 8 + t];
}

fn unpack_i16(v: u32) -> i32 {
    return (i32(v) << 16u) >> 16u;
}

fn idct8_1d(in_v: array<i32, 8>) -> array<i32, 8> {
    let i0 = wraplow(in_v[0]);
    let i1 = wraplow(in_v[1]);
    let i2 = wraplow(in_v[2]);
    let i3 = wraplow(in_v[3]);
    let i4 = wraplow(in_v[4]);
    let i5 = wraplow(in_v[5]);
    let i6 = wraplow(in_v[6]);
    let i7 = wraplow(in_v[7]);

    var s1: array<i32, 8>;
    s1[0] = i0;
    s1[2] = i4;
    s1[1] = i2;
    s1[3] = i6;
    s1[4] = wraplow(dct_round_shift(i1 * COSPI_28_64 - i7 * COSPI_4_64));
    s1[7] = wraplow(dct_round_shift(i1 * COSPI_4_64 + i7 * COSPI_28_64));
    s1[5] = wraplow(dct_round_shift(i5 * COSPI_12_64 - i3 * COSPI_20_64));
    s1[6] = wraplow(dct_round_shift(i5 * COSPI_20_64 + i3 * COSPI_12_64));

    var s2: array<i32, 8>;
    s2[0] = wraplow(dct_round_shift((s1[0] + s1[2]) * COSPI_16_64));
    s2[1] = wraplow(dct_round_shift((s1[0] - s1[2]) * COSPI_16_64));
    s2[2] = wraplow(dct_round_shift(s1[1] * COSPI_24_64 - s1[3] * COSPI_8_64));
    s2[3] = wraplow(dct_round_shift(s1[1] * COSPI_8_64 + s1[3] * COSPI_24_64));
    s2[4] = wraplow(s1[4] + s1[5]);
    s2[5] = wraplow(s1[4] - s1[5]);
    s2[6] = wraplow(-s1[6] + s1[7]);
    s2[7] = wraplow(s1[6] + s1[7]);

    s1[0] = wraplow(s2[0] + s2[3]);
    s1[1] = wraplow(s2[1] + s2[2]);
    s1[2] = wraplow(s2[1] - s2[2]);
    s1[3] = wraplow(s2[0] - s2[3]);
    s1[4] = s2[4];
    s1[5] = wraplow(dct_round_shift((s2[6] - s2[5]) * COSPI_16_64));
    s1[6] = wraplow(dct_round_shift((s2[5] + s2[6]) * COSPI_16_64));
    s1[7] = s2[7];

    var out_v: array<i32, 8>;
    out_v[0] = wraplow(s1[0] + s1[7]);
    out_v[1] = wraplow(s1[1] + s1[6]);
    out_v[2] = wraplow(s1[2] + s1[5]);
    out_v[3] = wraplow(s1[3] + s1[4]);
    out_v[4] = wraplow(s1[3] - s1[4]);
    out_v[5] = wraplow(s1[2] - s1[5]);
    out_v[6] = wraplow(s1[1] - s1[6]);
    out_v[7] = wraplow(s1[0] - s1[7]);
    return out_v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk = gid.x;
    let total_blocks = params.uv_blocks_x * params.uv_blocks_y;
    if (blk >= total_blocks) {
        return;
    }

    let bx = blk % params.uv_blocks_x;
    let by = blk / params.uv_blocks_x;
    let x0 = bx * 8u;
    let y0 = by * 8u;
    let stride_words = params.uv_stride >> 2u;
    let x0_word = x0 >> 2u;

    // Preserve bottom, right, and bottom-right overhang words so the next
    // ping-pong subpel frame never reads uninitialized/stale pixels.
    let right_overhang = (bx + 1u == params.uv_blocks_x) && (x0 + 8u < params.uv_width);
    let bottom_overhang = (by + 1u == params.uv_blocks_y) && (y0 + 8u < params.uv_height);
    let extra_words = (params.uv_width - (x0 + 8u) + 3u) >> 2u;
    if (bottom_overhang) {
        for (var ry: u32 = y0 + 8u; ry < params.uv_height; ry = ry + 1u) {
            let rw = ry * stride_words + x0_word;
            recon_plane[rw] = cur_plane[rw];
            recon_plane[rw + 1u] = cur_plane[rw + 1u];
            if (right_overhang) {
                for (var ew: u32 = 0u; ew < extra_words; ew = ew + 1u) {
                    let cw = rw + 2u + ew;
                    recon_plane[cw] = cur_plane[cw];
                }
            }
        }
    }
    if (right_overhang) {
        for (var ry: u32 = y0; ry < y0 + 8u; ry = ry + 1u) {
            let rw = ry * stride_words + x0_word;
            for (var ew: u32 = 0u; ew < extra_words; ew = ew + 1u) {
                let cw = rw + 2u + ew;
                recon_plane[cw] = cur_plane[cw];
            }
        }
    }

    let use_leaf = (params.plane_flag & 0x40000000u) != 0u;
    var luma_blk: u32 = 0u;
    if (use_leaf) {
        let origin = leaf_origins[(by * 2u) * params.luma_blocks_x + (bx * 2u)];
        let lbx = origin & 0xFFFFu;
        let lby = origin >> 16u;
        luma_blk = lby * params.luma_blocks_x + lbx;
    } else {
        let sb_x = (bx / 4u) * 4u;
        let sb_y = (by / 4u) * 4u;
        luma_blk = (sb_y * 2u) * params.luma_blocks_x + (sb_x * 2u);
    }
    let mv_word = luma_mv_buf[luma_blk].x;
    let use_subpel = (params.plane_flag & 0x20000000u) != 0u;
    let raw_dy = unpack_i16(mv_word & 0xFFFFu);
    let raw_dx = unpack_i16((mv_word >> 16u) & 0xFFFFu);
    let dy = raw_dy / 2;
    let dx = raw_dx / 2;
    let rx0 = u32(clamp(i32(x0) + dx, 0, i32(params.uv_width) - 8));
    let ry0 = u32(clamp(i32(y0) + dy, 0, i32(params.uv_height) - 8));

    var pred: array<i32, 64>;
    var res: array<i32, 64>;
    var nz_res: i32 = 0;
    if (use_subpel) {
        // 4:2:0 subsampling: luma 1/8-pel (raw_dy, raw_dx) == chroma 1/16-pel (Q4).
        let iy_base = raw_dy >> 4u;
        let ix_base = raw_dx >> 4u;
        let py = raw_dy - iy_base * 16;
        let px = raw_dx - ix_base * 16;
        if (py == 0 && px == 0) {
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                for (var c: u32 = 0u; c < 8u; c = c + 1u) {
                    let pv = load_u8_clamped(1u, i32(x0 + c) + ix_base, i32(y0 + r) + iy_base);
                    let d = load_u8(0u, x0 + c, y0 + r) - pv;
                    pred[r * 8u + c] = pv;
                    res[r * 8u + c] = d;
                    nz_res = nz_res | d;
                }
            }
        } else {
            var htmp: array<i32, 120>;
            for (var r: i32 = 0; r < 15; r = r + 1) {
                let ry = i32(y0) + iy_base + r - 3;
                for (var c: i32 = 0; c < 8; c = c + 1) {
                    let rx = i32(x0) + ix_base + c;
                    var sum: i32 = 0;
                    if (px == 0) {
                        sum = load_u8_clamped(1u, rx, ry);
                    } else {
                        for (var t: i32 = 0; t < 8; t = t + 1) {
                            sum = sum + load_u8_clamped(1u, rx + t - 3, ry) * get_tap_uv(px, t);
                        }
                        sum = clamp((sum + 64) >> 7u, 0, 255);
                    }
                    htmp[r * 8 + c] = sum;
                }
            }
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                for (var c: u32 = 0u; c < 8u; c = c + 1u) {
                    var pv: i32 = 0;
                    if (py == 0) {
                        pv = htmp[(i32(r) + 3) * 8 + i32(c)];
                    } else {
                        var sum: i32 = 0;
                        for (var t: i32 = 0; t < 8; t = t + 1) {
                            sum = sum + htmp[(i32(r) + t) * 8 + i32(c)] * get_tap_uv(py, t);
                        }
                        pv = clamp((sum + 64) >> 7u, 0, 255);
                    }
                    let d = load_u8(0u, x0 + c, y0 + r) - pv;
                    pred[r * 8u + c] = pv;
                    res[r * 8u + c] = d;
                    nz_res = nz_res | d;
                }
            }
        }
    } else {
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            for (var c: u32 = 0u; c < 8u; c = c + 1u) {
                let pv = load_u8(1u, rx0 + c, ry0 + r);
                let d = load_u8(0u, x0 + c, y0 + r) - pv;
                pred[r * 8u + c] = pv;
                res[r * 8u + c] = d;
                nz_res = nz_res | d;
            }
        }
    }

    if (nz_res == 0) {
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let rb = r * 8u;
            let row_w = (y0 + r) * stride_words + x0_word;
            let w0 = u32(pred[rb]) | (u32(pred[rb + 1u]) << 8u)
                | (u32(pred[rb + 2u]) << 16u) | (u32(pred[rb + 3u]) << 24u);
            let w1 = u32(pred[rb + 4u]) | (u32(pred[rb + 5u]) << 8u)
                | (u32(pred[rb + 6u]) << 16u) | (u32(pred[rb + 7u]) << 24u);
            recon_plane[row_w] = w0;
            recon_plane[row_w + 1u] = w1;
        }
        return;
    }

    var inter: array<i32, 64>;
    var out_c: array<i32, 64>;

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let a0 = res[i];
        let a1 = res[8u + i];
        let a2 = res[16u + i];
        let a3 = res[24u + i];
        let a4 = res[32u + i];
        let a5 = res[40u + i];
        let a6 = res[48u + i];
        let a7 = res[56u + i];

        let s0 = (a0 + a7) * 4;
        let s1 = (a1 + a6) * 4;
        let s2 = (a2 + a5) * 4;
        let s3 = (a3 + a4) * 4;
        let s4 = (a3 - a4) * 4;
        let s5 = (a2 - a5) * 4;
        let s6 = (a1 - a6) * 4;
        let s7 = (a0 - a7) * 4;

        let x0v = s0 + s3;
        let x1v = s1 + s2;
        let x2v = s1 - s2;
        let x3v = s0 - s3;
        let dst_base = i * 8u;
        inter[dst_base] = dct_round_shift((x0v + x1v) * COSPI_16_64);
        inter[dst_base + 2u] = dct_round_shift(x2v * COSPI_24_64 + x3v * COSPI_8_64);
        inter[dst_base + 4u] = dct_round_shift((x0v - x1v) * COSPI_16_64);
        inter[dst_base + 6u] = dct_round_shift(-x2v * COSPI_8_64 + x3v * COSPI_24_64);

        let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
        let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
        let y0v = s4 + t2;
        let y1v = s4 - t2;
        let y2v = s7 - t3;
        let y3v = s7 + t3;
        inter[dst_base + 1u] = dct_round_shift(y0v * COSPI_28_64 + y3v * COSPI_4_64);
        inter[dst_base + 3u] = dct_round_shift(y2v * COSPI_12_64 - y1v * COSPI_20_64);
        inter[dst_base + 5u] = dct_round_shift(y1v * COSPI_12_64 + y2v * COSPI_20_64);
        inter[dst_base + 7u] = dct_round_shift(y3v * COSPI_28_64 - y0v * COSPI_4_64);
    }

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let s0 = inter[i] + inter[56u + i];
        let s1 = inter[8u + i] + inter[48u + i];
        let s2 = inter[16u + i] + inter[40u + i];
        let s3 = inter[24u + i] + inter[32u + i];
        let s4 = inter[24u + i] - inter[32u + i];
        let s5 = inter[16u + i] - inter[40u + i];
        let s6 = inter[8u + i] - inter[48u + i];
        let s7 = inter[i] - inter[56u + i];

        let x0v = s0 + s3;
        let x1v = s1 + s2;
        let x2v = s1 - s2;
        let x3v = s0 - s3;
        let dst_base = i * 8u;
        out_c[dst_base] = dct_round_shift((x0v + x1v) * COSPI_16_64);
        out_c[dst_base + 2u] = dct_round_shift(x2v * COSPI_24_64 + x3v * COSPI_8_64);
        out_c[dst_base + 4u] = dct_round_shift((x0v - x1v) * COSPI_16_64);
        out_c[dst_base + 6u] = dct_round_shift(-x2v * COSPI_8_64 + x3v * COSPI_24_64);

        let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
        let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
        let y0v = s4 + t2;
        let y1v = s4 - t2;
        let y2v = s7 - t3;
        let y3v = s7 + t3;
        out_c[dst_base + 1u] = dct_round_shift(y0v * COSPI_28_64 + y3v * COSPI_4_64);
        out_c[dst_base + 3u] = dct_round_shift(y2v * COSPI_12_64 - y1v * COSPI_20_64);
        out_c[dst_base + 5u] = dct_round_shift(y1v * COSPI_12_64 + y2v * COSPI_20_64);
        out_c[dst_base + 7u] = dct_round_shift(y3v * COSPI_28_64 - y0v * COSPI_4_64);
    }

    var dequant: array<i32, 64>;
    var any_nz: bool = false;
    let base = (params.plane_flag & 0x80000000u) | (blk * 64u);
    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        let c = out_c[k] / 2;
        var q: i32 = params.ac_q;
        var bias: i32 = params.ac_bias;
        if (k == 0u) {
            q = params.dc_q;
            bias = params.dc_bias;
        }
        let mag = (abs(c) + bias) / q;
        if (mag != 0) {
            any_nz = true;
            var qc = mag;
            if (c < 0) {
                qc = -mag;
            }
            dequant[k] = qc * q;
            let slot = atomicAdd(&sparse_count, 1u);
            if (slot < params.max_sparse) {
                sparse_out[slot] = vec2<u32>(base + k, bitcast<u32>(qc));
            }
        } else {
            dequant[k] = 0;
        }
    }

    if (!any_nz) {
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let rb = r * 8u;
            let row_w = (y0 + r) * stride_words + x0_word;
            let w0 = u32(pred[rb]) | (u32(pred[rb + 1u]) << 8u)
                | (u32(pred[rb + 2u]) << 16u) | (u32(pred[rb + 3u]) << 24u);
            let w1 = u32(pred[rb + 4u]) | (u32(pred[rb + 5u]) << 8u)
                | (u32(pred[rb + 6u]) << 16u) | (u32(pred[rb + 7u]) << 24u);
            recon_plane[row_w] = w0;
            recon_plane[row_w + 1u] = w1;
        }
        return;
    }

    var tmp: array<i32, 64>;
    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        var row_in: array<i32, 8>;
        let rb = r * 8u;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_in[c] = dequant[rb + c];
        }
        let row_out = idct8_1d(row_in);
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            tmp[rb + c] = row_out[c];
        }
    }
    var rec: array<i32, 64>;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        var col_in: array<i32, 8>;
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            col_in[r] = tmp[r * 8u + c];
        }
        let col_out = idct8_1d(col_in);
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let delta = (col_out[r] + 16) >> 5u;
            rec[r * 8u + c] = clamp(pred[r * 8u + c] + delta, 0, 255);
        }
    }

    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        let rb = r * 8u;
        let row_w = (y0 + r) * stride_words + x0_word;
        let w0 = u32(rec[rb]) | (u32(rec[rb + 1u]) << 8u)
            | (u32(rec[rb + 2u]) << 16u) | (u32(rec[rb + 3u]) << 24u);
        let w1 = u32(rec[rb + 4u]) | (u32(rec[rb + 5u]) << 8u)
            | (u32(rec[rb + 6u]) << 16u) | (u32(rec[rb + 7u]) << 24u);
        recon_plane[row_w] = w0;
        recon_plane[row_w + 1u] = w1;
    }
}

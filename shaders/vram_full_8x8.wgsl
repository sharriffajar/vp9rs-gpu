// Fused Pass 3+4+4b (100% VRAM-resident, zero-drift reconstruction):
// Reads cur_y, ref_y, and mv_buf from VRAM; computes residual = cur - ref(mv);
// runs bit-exact VP9 fdct8x8 + quantize; emits ONLY non-zero quantized coeffs to
// sparse_out; runs bit-exact idct8x8_add and writes packed u8 LE recon_y straight
// to VRAM (each thread owns an exclusive 8x8 block => zero races on u32 words!).

struct FusedParams {
    width: u32,
    height: u32,
    stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    dc_q: i32,
    ac_q: i32,
    dc_bias: i32,
    ac_bias: i32,
    max_sparse: u32,
    pad1: u32,
    pad2: u32,
}

const COSPI_4_64: i32 = 16069;
const COSPI_8_64: i32 = 15137;
const COSPI_12_64: i32 = 13623;
const COSPI_16_64: i32 = 11585;
const COSPI_20_64: i32 = 9102;
const COSPI_24_64: i32 = 6270;
const COSPI_28_64: i32 = 3196;

@group(0) @binding(0) var<uniform> params: FusedParams;
@group(0) @binding(1) var<storage, read> cur_y: array<u32>;
@group(0) @binding(2) var<storage, read> ref_y: array<u32>;
@group(0) @binding(3) var<storage, read> mv_buf: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> sparse_count: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> sparse_out: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> recon_y: array<u32>;
@group(0) @binding(7) var<storage, read> leaf_origins: array<u32>;

fn dct_round_shift(x: i32) -> i32 {
    return (x + 8192) >> 14u;
}

fn wraplow(x: i32) -> i32 {
    return (x << 16u) >> 16u;
}

fn load_u8(buf_sel: u32, x: u32, y: u32) -> i32 {
    let idx = y * params.stride + x;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_y[word_idx];
    } else {
        word = ref_y[word_idx];
    }
    return i32((word >> shift) & 0xFFu);
}

fn load_u8_clamped(buf_sel: u32, x: i32, y: i32) -> i32 {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(y, 0, i32(params.height) - 1));
    let idx = cy * params.stride + cx;
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) << 3u;
    var word: u32 = 0u;
    if (buf_sel == 0u) {
        word = cur_y[word_idx];
    } else {
        word = ref_y[word_idx];
    }
    return i32((word >> shift) & 0xFFu);
}

fn get_tap_q4(phase: i32, t: i32) -> i32 {
    if (phase == 0) { if (t == 3) { return 128; } return 0; }
    if (phase == 4) {
        if (t == 0 || t == 7) { return -1; }
        if (t == 1 || t == 6) { return 4; }
        if (t == 2) { return -16; }
        if (t == 3) { return 112; }
        if (t == 4) { return 37; }
        return -11;
    }
    if (phase == 8) {
        if (t == 0 || t == 7) { return -1; }
        if (t == 1 || t == 6) { return 6; }
        if (t == 2 || t == 5) { return -19; }
        return 78;
    }
    if (t == 0 || t == 7) { return -1; }
    if (t == 1 || t == 6) { return 4; }
    if (t == 2) { return -11; }
    if (t == 3) { return 37; }
    if (t == 4) { return 112; }
    return -16;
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
    let total_blocks = params.blocks_x * params.blocks_y;
    if (blk >= total_blocks) {
        return;
    }

    let bx = blk % params.blocks_x;
    let by = blk / params.blocks_x;
    let x0 = bx * 8u;
    let y0 = by * 8u;
    let stride_words = params.stride >> 2u;
    let x0_word = x0 >> 2u;

    var mv_blk = blk;
    if (params.pad1 == 1u) {
        let sb_x = (bx / 8u) * 8u;
        let sb_y = (by / 8u) * 8u;
        mv_blk = sb_y * params.blocks_x + sb_x;
    } else if (params.pad1 == 2u) {
        let origin = leaf_origins[blk];
        let lbx = origin & 0xFFFFu;
        let lby = origin >> 16u;
        mv_blk = lby * params.blocks_x + lbx;
    }
    let mv_word = mv_buf[mv_blk].x;
    let dy = unpack_i16(mv_word & 0xFFFFu);
    let dx = unpack_i16((mv_word >> 16u) & 0xFFFFu);
    let rx0 = u32(clamp(i32(x0) + dx, 0, i32(params.width) - 8));
    let ry0 = u32(clamp(i32(y0) + dy, 0, i32(params.height) - 8));

    var pred: array<i32, 64>;
    var res: array<i32, 64>;
    var nz_res: i32 = 0;
    if (params.pad2 != 0u) {
        // Sub-pixel mode: mv_buf holds 1/8-pel (my8, mx8), so my_q4 = my8 * 2, mx_q4 = mx8 * 2.
        let my_q4 = dy * 2;
        let mx_q4 = dx * 2;
        let iy_base = my_q4 >> 4u;
        let ix_base = mx_q4 >> 4u;
        let py = my_q4 - iy_base * 16;
        let px = mx_q4 - ix_base * 16;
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
                            sum = sum + load_u8_clamped(1u, rx + t - 3, ry) * get_tap_q4(px, t);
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
                            sum = sum + htmp[(i32(r) + t) * 8 + i32(c)] * get_tap_q4(py, t);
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
            recon_y[row_w] = w0;
            recon_y[row_w + 1u] = w1;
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

    let base = blk * 64u;
    var dq: array<i32, 64>;
    var nz_q: i32 = 0;
    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        let c = out_c[k] / 2;
        var q: i32 = params.ac_q;
        var bias: i32 = params.ac_bias;
        if (k == 0u) {
            q = params.dc_q;
            bias = params.dc_bias;
        }
        let mag = (abs(c) + bias) / q;
        var qc: i32 = 0;
        if (mag != 0) {
            qc = mag;
            if (c < 0) {
                qc = -mag;
            }
            let slot = atomicAdd(&sparse_count, 1u);
            if (slot < params.max_sparse) {
                sparse_out[slot] = vec2<u32>(base + k, bitcast<u32>(qc));
            }
        }
        dq[k] = qc * q;
        nz_q = nz_q | qc;
    }

    if (nz_q == 0) {
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let rb = r * 8u;
            let row_w = (y0 + r) * stride_words + x0_word;
            let w0 = u32(pred[rb]) | (u32(pred[rb + 1u]) << 8u)
                | (u32(pred[rb + 2u]) << 16u) | (u32(pred[rb + 3u]) << 24u);
            let w1 = u32(pred[rb + 4u]) | (u32(pred[rb + 5u]) << 8u)
                | (u32(pred[rb + 6u]) << 16u) | (u32(pred[rb + 7u]) << 24u);
            recon_y[row_w] = w0;
            recon_y[row_w + 1u] = w1;
        }
        return;
    }

    // Bit-exact IDCT8x8 + clip add directly into VRAM recon_y.
    var row_out: array<i32, 64>;
    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        let rb = r * 8u;
        var row_in: array<i32, 8>;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_in[c] = dq[rb + c];
        }
        let o = idct8_1d(row_in);
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_out[rb + c] = o[c];
        }
    }

    var recon: array<u32, 64>;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        var col_in: array<i32, 8>;
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            col_in[r] = row_out[r * 8u + c];
        }
        let o = idct8_1d(col_in);
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let v = pred[r * 8u + c] + ((o[r] + 16) >> 5u);
            recon[r * 8u + c] = u32(clamp(v, 0, 255));
        }
    }

    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        let rb = r * 8u;
        let row_w = (y0 + r) * stride_words + x0_word;
        let w0 = recon[rb] | (recon[rb + 1u] << 8u)
            | (recon[rb + 2u] << 16u) | (recon[rb + 3u] << 24u);
        let w1 = recon[rb + 4u] | (recon[rb + 5u] << 8u)
            | (recon[rb + 6u] << 16u) | (recon[rb + 7u] << 24u);
        recon_y[row_w] = w0;
        recon_y[row_w + 1u] = w1;
    }
}

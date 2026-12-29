// Pass 4: Bit-exact VP9 8x8 forward integer DCT + quantize matching vp9rs-core encoder.rs.
// Each thread processes one 8x8 block: reads 64 i16 residuals packed in 32 u32 words,
// writes 64 quantized i32 coefficients.

struct TxParams {
    total_blocks: u32,
    dc_q: i32,
    ac_q: i32,
    dc_bias: i32,
    ac_bias: i32,
    pad0: u32,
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

@group(0) @binding(0) var<uniform> params: TxParams;
@group(0) @binding(1) var<storage, read> residuals: array<i32>;
@group(0) @binding(2) var<storage, read_write> qcoeffs: array<i32>;

fn dct_round_shift(x: i32) -> i32 {
    return (x + 8192) >> 14u;
}

fn load_res(base: u32, idx: u32) -> i32 {
    return residuals[base + idx];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk = gid.x;
    if (blk >= params.total_blocks) {
        return;
    }
    let base = blk * 64u;
    var inter: array<i32, 64>;
    var out_c: array<i32, 64>;

    // Pass 0: columns (scaled by 4).
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let a0 = load_res(base, i);
        let a1 = load_res(base, 8u + i);
        let a2 = load_res(base, 16u + i);
        let a3 = load_res(base, 24u + i);
        let a4 = load_res(base, 32u + i);
        let a5 = load_res(base, 40u + i);
        let a6 = load_res(base, 48u + i);
        let a7 = load_res(base, 56u + i);

        let s0 = (a0 + a7) * 4;
        let s1 = (a1 + a6) * 4;
        let s2 = (a2 + a5) * 4;
        let s3 = (a3 + a4) * 4;
        let s4 = (a3 - a4) * 4;
        let s5 = (a2 - a5) * 4;
        let s6 = (a1 - a6) * 4;
        let s7 = (a0 - a7) * 4;

        let x0 = s0 + s3;
        let x1 = s1 + s2;
        let x2 = s1 - s2;
        let x3 = s0 - s3;
        let dst_base = i * 8u;
        inter[dst_base] = dct_round_shift((x0 + x1) * COSPI_16_64);
        inter[dst_base + 2u] = dct_round_shift(x2 * COSPI_24_64 + x3 * COSPI_8_64);
        inter[dst_base + 4u] = dct_round_shift((x0 - x1) * COSPI_16_64);
        inter[dst_base + 6u] = dct_round_shift(-x2 * COSPI_8_64 + x3 * COSPI_24_64);

        let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
        let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
        let y0 = s4 + t2;
        let y1 = s4 - t2;
        let y2 = s7 - t3;
        let y3 = s7 + t3;
        inter[dst_base + 1u] = dct_round_shift(y0 * COSPI_28_64 + y3 * COSPI_4_64);
        inter[dst_base + 3u] = dct_round_shift(y2 * COSPI_12_64 - y1 * COSPI_20_64);
        inter[dst_base + 5u] = dct_round_shift(y1 * COSPI_12_64 + y2 * COSPI_20_64);
        inter[dst_base + 7u] = dct_round_shift(y3 * COSPI_28_64 - y0 * COSPI_4_64);
    }

    // Pass 1: transposed pass.
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let s0 = inter[i] + inter[56u + i];
        let s1 = inter[8u + i] + inter[48u + i];
        let s2 = inter[16u + i] + inter[40u + i];
        let s3 = inter[24u + i] + inter[32u + i];
        let s4 = inter[24u + i] - inter[32u + i];
        let s5 = inter[16u + i] - inter[40u + i];
        let s6 = inter[8u + i] - inter[48u + i];
        let s7 = inter[i] - inter[56u + i];

        let x0 = s0 + s3;
        let x1 = s1 + s2;
        let x2 = s1 - s2;
        let x3 = s0 - s3;
        let dst_base = i * 8u;
        out_c[dst_base] = dct_round_shift((x0 + x1) * COSPI_16_64);
        out_c[dst_base + 2u] = dct_round_shift(x2 * COSPI_24_64 + x3 * COSPI_8_64);
        out_c[dst_base + 4u] = dct_round_shift((x0 - x1) * COSPI_16_64);
        out_c[dst_base + 6u] = dct_round_shift(-x2 * COSPI_8_64 + x3 * COSPI_24_64);

        let t2 = dct_round_shift((s6 - s5) * COSPI_16_64);
        let t3 = dct_round_shift((s6 + s5) * COSPI_16_64);
        let y0 = s4 + t2;
        let y1 = s4 - t2;
        let y2 = s7 - t3;
        let y3 = s7 + t3;
        out_c[dst_base + 1u] = dct_round_shift(y0 * COSPI_28_64 + y3 * COSPI_4_64);
        out_c[dst_base + 3u] = dct_round_shift(y2 * COSPI_12_64 - y1 * COSPI_20_64);
        out_c[dst_base + 5u] = dct_round_shift(y1 * COSPI_12_64 + y2 * COSPI_20_64);
        out_c[dst_base + 7u] = dct_round_shift(y3 * COSPI_28_64 - y0 * COSPI_4_64);
    }

    // Divide by 2 (truncated toward zero, matching Rust i32 / 2) and quantize.
    for (var k: u32 = 0u; k < 64u; k = k + 1u) {
        let c = out_c[k] / 2;
        var q: i32 = params.ac_q;
        var bias: i32 = params.ac_bias;
        if (k == 0u) {
            q = params.dc_q;
            bias = params.dc_bias;
        }
        let mag = (abs(c) + bias) / q;
        var qc = mag;
        if (c < 0) {
            qc = -mag;
        }
        qcoeffs[base + k] = qc;
    }
}

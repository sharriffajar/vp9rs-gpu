// Pass 4b: Bit-exact VP9 8x8 inverse integer DCT + clip add matching vp9rs-core idct8x8_add.
// Each thread processes one 8x8 block: reads 64 dequantized i32 coeffs and 64 u8 pred pixels
// (stored as u32 0..255), writes 64 reconstructed u8 pixels (stored as u32 0..255).

struct IdctParams {
    total_blocks: u32,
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

@group(0) @binding(0) var<uniform> params: IdctParams;
@group(0) @binding(1) var<storage, read> dequant: array<i32>;
@group(0) @binding(2) var<storage, read> pred_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> recon_out: array<u32>;

fn dct_round_shift(x: i32) -> i32 {
    return (x + 8192) >> 14u;
}

fn wraplow(x: i32) -> i32 {
    return (x << 16u) >> 16u;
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
    if (blk >= params.total_blocks) {
        return;
    }
    let base = blk * 64u;
    var row_out: array<i32, 64>;

    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
        let rb = r * 8u;
        var row_in: array<i32, 8>;
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_in[c] = dequant[base + rb + c];
        }
        let o = idct8_1d(row_in);
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            row_out[rb + c] = o[c];
        }
    }

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        var col_in: array<i32, 8>;
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            col_in[r] = row_out[r * 8u + c];
        }
        let o = idct8_1d(col_in);
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let idx = base + r * 8u + c;
            let p = i32(pred_in[idx] & 0xFFu);
            let v = p + ((o[r] + 16) >> 5u);
            recon_out[idx] = u32(clamp(v, 0, 255));
        }
    }
}
